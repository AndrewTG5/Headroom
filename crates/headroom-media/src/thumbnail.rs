use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, bail};
use ffmpeg_next as ffmpeg;
use headroom_core::{
    MAT3_IDENTITY, ResolvedColorProfile, bt709_to_bt2020_matrix, cinema_gamut_to_bt2020_matrix,
    clog3_to_linear, mat3_mul_vec, pq_to_nits, tonemap_bt2020_nits_to_srgb8,
};

use crate::{Waker, ensure_ffmpeg_init};

#[derive(Debug, Clone)]
pub struct ThumbnailRequest {
    pub path: PathBuf,
    pub duration_sec: f64,
    pub detected_profile: ResolvedColorProfile,
    pub full_range: bool,
}

#[derive(Debug, Clone)]
pub struct ThumbnailImage {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Unmultiplied sRGB `RGBA8` bytes (`width * height * 4`).
    pub rgba8: Vec<u8>,
}

struct QueuedThumb {
    generation: u64,
    req: ThumbnailRequest,
}

/// Asynchronous multi-worker thumbnail generator that decodes a representative keyframe (~10% duration)
/// per clip and tone-maps HDR PQ / C-Log 3 cleanly into sRGB `RGBA8`.
pub struct ThumbnailGenerator {
    queue: Arc<(Mutex<VecDeque<QueuedThumb>>, Condvar)>,
    generation: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    rx: Receiver<ThumbnailImage>,
    workers: Vec<JoinHandle<()>>,
}

impl ThumbnailGenerator {
    pub fn new(num_workers: usize) -> Self {
        Self::with_waker(num_workers, None)
    }

    pub fn with_waker(num_workers: usize, waker: Option<Waker>) -> Self {
        let queue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let generation = Arc::new(AtomicU64::new(1));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let worker_count = num_workers.clamp(1, 4);
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let q = Arc::clone(&queue);
            let gen_ref = Arc::clone(&generation);
            let stop = Arc::clone(&shutdown);
            let out_tx: Sender<ThumbnailImage> = tx.clone();
            let wake_ref = waker.clone();

            let h = thread::Builder::new()
                .name(format!("headroom-thumb-{idx}"))
                .spawn(move || thumb_worker_loop(q, gen_ref, stop, out_tx, wake_ref))
                .expect("spawn thumbnail worker");
            workers.push(h);
        }

        Self {
            queue,
            generation,
            shutdown,
            rx,
            workers,
        }
    }

    /// Cancels any pending thumbnails from a previous folder and queues `requests`.
    pub fn request_batch(&self, requests: Vec<ThumbnailRequest>) {
        let new_gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let (lock, cvar) = &*self.queue;
        if let Ok(mut q) = lock.lock() {
            q.clear();
            for req in requests {
                q.push_back(QueuedThumb {
                    generation: new_gen,
                    req,
                });
            }
            cvar.notify_all();
        }
    }

    pub fn drain_ready(&self) -> Vec<ThumbnailImage> {
        let mut out = Vec::new();
        while let Ok(img) = self.rx.try_recv() {
            out.push(img);
        }
        out
    }
}

impl Drop for ThumbnailGenerator {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let (_, cvar) = &*self.queue;
        cvar.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn thumb_worker_loop(
    queue: Arc<(Mutex<VecDeque<QueuedThumb>>, Condvar)>,
    generation: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    out_tx: Sender<ThumbnailImage>,
    waker: Option<Waker>,
) {
    let (lock, cvar) = &*queue;
    loop {
        let item = {
            let Ok(mut q) = lock.lock() else {
                return;
            };
            while q.is_empty() && !shutdown.load(Ordering::SeqCst) {
                q = match cvar.wait(q) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            if shutdown.load(Ordering::SeqCst) {
                return;
            }
            q.pop_front()
        };

        let Some(job) = item else {
            continue;
        };
        if job.generation != generation.load(Ordering::SeqCst) {
            continue;
        }

        if let Ok(img) = decode_single_thumbnail(&job.req)
            && job.generation == generation.load(Ordering::SeqCst)
            && out_tx.send(img).is_ok()
            && let Some(wake) = &waker
        {
            wake();
        }
    }
}

/// Decodes one representative keyframe (~10% into clip, capped at 2.5s) and tone-maps to sRGB `RGBA8`.
pub fn decode_single_thumbnail(req: &ThumbnailRequest) -> anyhow::Result<ThumbnailImage> {
    ensure_ffmpeg_init();

    let mut ictx = ffmpeg::format::input(&req.path)
        .with_context(|| format!("Failed to open {} for thumbnail", req.path.display()))?;

    let vstream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .context("No video stream")?;
    let video_idx = vstream.index();

    let mut vctx = ffmpeg::codec::context::Context::from_parameters(vstream.parameters())?;
    unsafe {
        (*vctx.as_mut_ptr()).thread_count = 2;
        // Skip non-keyframe packets in the decoder so keyframe extraction is instantaneous
        (*vctx.as_mut_ptr()).skip_frame = ffmpeg::ffi::AVDiscard::AVDISCARD_NONKEY;
    }
    let mut dec = vctx.decoder().video()?;

    let src_w = dec.width();
    let src_h = dec.height();
    if src_w == 0 || src_h == 0 {
        bail!("Zero dimensions");
    }

    // Target ~10% into clip (capped to 2.5s) so fade-from-black intros don't yield black thumbnails
    let seek_sec = if req.duration_sec > 0.5 {
        (req.duration_sec * 0.10).clamp(0.15, 2.5)
    } else {
        0.0
    };
    if seek_sec > 0.05 {
        let ts_av = (seek_sec * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        let _ = ictx.seek(ts_av, ..ts_av.saturating_add(1));
        dec.flush();
    }

    let mut raw_frame = ffmpeg::util::frame::Video::empty();
    let mut got_frame = false;

    for (stream, packet) in ictx.packets() {
        if stream.index() == video_idx
            && dec.send_packet(&packet).is_ok()
            && dec.receive_frame(&mut raw_frame).is_ok()
        {
            got_frame = true;
            break;
        }
    }
    if !got_frame {
        let _ = dec.send_eof();
        got_frame = dec.receive_frame(&mut raw_frame).is_ok();
    }
    // If seeking landed near EOF with no keyframe, rewind to 0 and grab frame 0
    if !got_frame && seek_sec > 0.0 {
        let _ = ictx.seek(0, ..1);
        dec.flush();
        for (stream, packet) in ictx.packets() {
            if stream.index() == video_idx
                && dec.send_packet(&packet).is_ok()
                && dec.receive_frame(&mut raw_frame).is_ok()
            {
                got_frame = true;
                break;
            }
        }
        if !got_frame {
            let _ = dec.send_eof();
            got_frame = dec.receive_frame(&mut raw_frame).is_ok();
        }
    }
    if !got_frame {
        bail!("Could not decode any keyframe from {}", req.path.display());
    }

    // Fit within 160x90 preserving aspect ratio (even dimensions)
    let max_w = 160_u32;
    let max_h = 90_u32;
    let aspect = src_w as f32 / src_h as f32;
    let (mut dst_w, mut dst_h) = if aspect >= (max_w as f32 / max_h as f32) {
        (max_w, ((max_w as f32 / aspect).round() as u32).max(2))
    } else {
        (((max_h as f32 * aspect).round() as u32).max(2), max_h)
    };
    dst_w = (dst_w & !1).max(2);
    dst_h = (dst_h & !1).max(2);

    // Downscale directly to planar 10-bit 4:4:4 (`YUV444P10LE`) and tone-map HDR -> sRGB in Rust
    let mut scaler = ffmpeg::software::scaling::Context::get(
        raw_frame.format(),
        src_w,
        src_h,
        ffmpeg::format::Pixel::YUV444P10LE,
        dst_w,
        dst_h,
        ffmpeg::software::scaling::Flags::FAST_BILINEAR,
    )
    .context("Failed to create thumbnail swscale context")?;

    let mut scaled = ffmpeg::util::frame::Video::empty();
    scaler.run(&raw_frame, &mut scaled)?;

    let rgba8 = tonemap_yuv444p10_to_rgba8(
        &scaled,
        dst_w,
        dst_h,
        req.detected_profile,
        req.full_range
            || matches!(raw_frame.color_range(), ffmpeg::util::color::Range::JPEG),
    );

    Ok(ThumbnailImage {
        path: req.path.clone(),
        width: dst_w,
        height: dst_h,
        rgba8,
    })
}

fn tonemap_yuv444p10_to_rgba8(
    frame: &ffmpeg::util::frame::Video,
    width: u32,
    height: u32,
    profile: ResolvedColorProfile,
    full_range: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut rgba = Vec::with_capacity(w * h * 4);

    let y_stride = frame.stride(0);
    let u_stride = frame.stride(1);
    let v_stride = frame.stride(2);
    let y_data = frame.data(0);
    let u_data = frame.data(1);
    let v_data = frame.data(2);

    let cam_to_bt2020 = match profile {
        ResolvedColorProfile::HdrPqBt2020 | ResolvedColorProfile::CLog3Bt2020 => MAT3_IDENTITY,
        ResolvedColorProfile::CLog3CinemaGamut => cinema_gamut_to_bt2020_matrix(),
        ResolvedColorProfile::CLog3Bt709 => bt709_to_bt2020_matrix(),
    };

    for row in 0..h {
        let y_row: &[u16] = bytemuck::cast_slice(&y_data[row * y_stride..row * y_stride + w * 2]);
        let u_row: &[u16] = bytemuck::cast_slice(&u_data[row * u_stride..row * u_stride + w * 2]);
        let v_row: &[u16] = bytemuck::cast_slice(&v_data[row * v_stride..row * v_stride + w * 2]);

        for col in 0..w {
            let y10 = f32::from(y_row[col]);
            let cb10 = f32::from(u_row[col]);
            let cr10 = f32::from(v_row[col]);

            let (yn, cbn, crn) = if full_range {
                (y10 / 1023.0, (cb10 - 512.0) / 1023.0, (cr10 - 512.0) / 1023.0)
            } else {
                (
                    (y10 - 64.0) / 876.0,
                    (cb10 - 512.0) / 896.0,
                    (cr10 - 512.0) / 896.0,
                )
            };

            let cam_rgb = if profile == ResolvedColorProfile::CLog3Bt709 {
                [
                    yn + 1.5748 * crn,
                    yn - 0.187324 * cbn - 0.468124 * crn,
                    yn + 1.8556 * cbn,
                ]
            } else {
                [
                    yn + 1.4746 * crn,
                    yn - 0.164553 * cbn - 0.571353 * crn,
                    yn + 1.8814 * cbn,
                ]
            };

            let bt2020_nits = if profile.is_clog3() {
                // Map C-Log 3 scene-linear 18% grey (0.18) -> 36.5 nits so thumbnail previews have natural contrast
                let lin = [
                    clog3_to_linear(cam_rgb[0]).max(0.0) * 203.0,
                    clog3_to_linear(cam_rgb[1]).max(0.0) * 203.0,
                    clog3_to_linear(cam_rgb[2]).max(0.0) * 203.0,
                ];
                mat3_mul_vec(cam_to_bt2020, lin)
            } else {
                [
                    pq_to_nits(cam_rgb[0]),
                    pq_to_nits(cam_rgb[1]),
                    pq_to_nits(cam_rgb[2]),
                ]
            };

            let [sr, sg, sb] = tonemap_bt2020_nits_to_srgb8(bt2020_nits);
            rgba.extend_from_slice(&[sr, sg, sb, 255]);
        }
    }

    rgba
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    #[test]
    fn generates_hdr_pq_thumbnail_rgba8() {
        let tmp_mp4 = std::env::temp_dir().join(format!(
            "headroom_thumb_test_{}.mp4",
            std::process::id()
        ));

        let out = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x180:rate=24:duration=1.0",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "mpeg4",
                tmp_mp4.to_str().unwrap(),
            ])
            .output()
            .expect("synthesize test clip");
        assert!(out.status.success());

        let thumb = decode_single_thumbnail(&ThumbnailRequest {
            path: tmp_mp4.clone(),
            duration_sec: 1.0,
            detected_profile: ResolvedColorProfile::HdrPqBt2020,
            full_range: false,
        })
        .expect("decode thumbnail");

        assert_eq!(thumb.width, 160);
        assert_eq!(thumb.height, 90);
        assert_eq!(thumb.rgba8.len(), 160 * 90 * 4);
        assert!(
            thumb
                .rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 20 || px[1] > 20 || px[2] > 20),
            "Thumbnail must contain visible non-black imagery"
        );

        let _ = std::fs::remove_file(&tmp_mp4);
    }
}
