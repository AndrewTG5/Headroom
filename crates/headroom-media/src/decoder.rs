use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Context;
use ffmpeg_next as ffmpeg;
use headroom_gpu::{DecodedYuvFrame, YuvPixelFormat};

use crate::audio::AudioPlaybackEngine;
use crate::ensure_ffmpeg_init;

/// Commands sent from the UI to the background media playback / scrubbing worker.
pub enum PlayerCommand {
    Open {
        path: PathBuf,
        trim_in_sec: Option<f64>,
        trim_out_sec: Option<f64>,
    },
    Seek(f64),
    SetPlaying(bool),
    StepFrame(i32),
    SetTrim {
        trim_in_sec: Option<f64>,
        trim_out_sec: Option<f64>,
    },
    Shutdown,
}

/// Events emitted by the media playback worker back to the UI.
pub enum PlayerEvent {
    Frame(DecodedYuvFrame),
    PlaybackEnded(f64),
    Error(String),
}

/// Interactive background video decoder & scrubber paired with an independent `AudioPlaybackEngine`.
pub struct InteractivePlayer {
    cmd_tx: Sender<PlayerCommand>,
    evt_rx: Receiver<PlayerEvent>,
    worker: Option<JoinHandle<()>>,
}

impl InteractivePlayer {
    pub fn new() -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (evt_tx, evt_rx) = mpsc::sync_channel(2);

        let worker = thread::Builder::new()
            .name("headroom-media-player".into())
            .spawn(move || player_worker_loop(cmd_rx, evt_tx))
            .expect("spawn media player thread");

        Self {
            cmd_tx,
            evt_rx,
            worker: Some(worker),
        }
    }

    pub fn send(&self, cmd: PlayerCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    /// Drains pending events and returns the freshest decoded frame (if any) plus status updates.
    pub fn poll_latest(&self) -> (Option<DecodedYuvFrame>, Option<f64>, Option<String>) {
        let mut latest_frame = None;
        let mut ended_at = None;
        let mut err_msg = None;

        while let Ok(evt) = self.evt_rx.try_recv() {
            match evt {
                PlayerEvent::Frame(f) => latest_frame = Some(f),
                PlayerEvent::PlaybackEnded(pts) => ended_at = Some(pts),
                PlayerEvent::Error(e) => err_msg = Some(e),
            }
        }
        (latest_frame, ended_at, err_msg)
    }
}

impl Drop for InteractivePlayer {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(PlayerCommand::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Low-level hardware-accelerated sequential / seekable video frame decoder reusable for both
/// live interactive playback and headless export / MaxCLL scans.
pub struct HardwareVideoDecoder {
    ictx: ffmpeg::format::context::Input,
    video_stream_idx: usize,
    video_tb_sec: f64,
    video_dec: ffmpeg::decoder::Video,
    hw_device_ctx: *mut ffmpeg::ffi::AVBufferRef,
    full_range: bool,
    fps: f64,
    duration_sec: f64,
    at_eof: bool,
}

unsafe impl Send for HardwareVideoDecoder {}

impl HardwareVideoDecoder {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        ensure_ffmpeg_init();

        let ictx = ffmpeg::format::input(path)
            .with_context(|| format!("Failed to open {}", path.display()))?;

        let vstream = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .context("No video stream in file")?;
        let video_stream_idx = vstream.index();
        let vtb = vstream.time_base();
        let video_tb_sec = if vtb.denominator() > 0 {
            f64::from(vtb.numerator()) / f64::from(vtb.denominator())
        } else {
            1.0 / 60.0
        };
        let rate = vstream.avg_frame_rate();
        let fps = if rate.numerator() > 0 && rate.denominator() > 0 {
            f64::from(rate.numerator()) / f64::from(rate.denominator())
        } else {
            30.0
        };
        let duration_sec = if ictx.duration() > 0 {
            ictx.duration() as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE)
        } else if vstream.duration() > 0 {
            vstream.duration() as f64 * video_tb_sec
        } else {
            0.0
        };

        let mut vctx = ffmpeg::codec::context::Context::from_parameters(vstream.parameters())?;
        unsafe {
            (*vctx.as_mut_ptr()).thread_count = 0;
        }
        let hw_device_ctx = try_attach_hardware_device(&mut vctx);
        let video_dec = vctx
            .decoder()
            .video()
            .context("Failed to open video decoder")?;

        let full_range = matches!(video_dec.color_range(), ffmpeg::util::color::Range::JPEG)
            || matches!(
                video_dec.format(),
                ffmpeg::format::Pixel::YUVJ420P
                    | ffmpeg::format::Pixel::YUVJ422P
                    | ffmpeg::format::Pixel::YUVJ444P
            );

        Ok(Self {
            ictx,
            video_stream_idx,
            video_tb_sec,
            video_dec,
            hw_device_ctx,
            full_range,
            fps,
            duration_sec,
            at_eof: false,
        })
    }

    pub fn fps(&self) -> f64 {
        self.fps
    }

    pub fn duration_sec(&self) -> f64 {
        self.duration_sec
    }

    pub fn is_at_eof(&self) -> bool {
        self.at_eof
    }

    pub fn full_range(&self) -> bool {
        self.full_range
    }

    /// Seeks to `target_sec` accurately (lands on preceding keyframe and decodes forward to `target_sec`).
    pub fn seek_exact(&mut self, target_sec: f64) -> anyhow::Result<Option<DecodedYuvFrame>> {
        let clamped = target_sec.max(0.0);
        let ts_av = (clamped * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        let _ = self.ictx.seek(ts_av, ..ts_av.saturating_add(1));
        self.video_dec.flush();
        self.at_eof = false;

        let tolerance = (0.5 / self.fps.max(1.0)).max(0.002);
        let mut last_frame = None;
        while let Some(frame) = self.decode_next_video_frame()? {
            let pts = frame.pts_sec;
            last_frame = Some(frame);
            if pts + tolerance >= clamped {
                break;
            }
        }
        Ok(last_frame)
    }

    /// Seeks to the nearest keyframe at or before `target_sec` without forward-decoding intermediate frames.
    pub fn seek_keyframe_before(&mut self, target_sec: f64) {
        let clamped = target_sec.max(0.0);
        let ts_av = (clamped * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        let _ = self.ictx.seek(ts_av, ..ts_av.saturating_add(1));
        self.video_dec.flush();
        self.at_eof = false;
    }

    /// Decodes the next video frame in presentation order.
    pub fn decode_next_video_frame(&mut self) -> anyhow::Result<Option<DecodedYuvFrame>> {
        let mut raw_vframe = ffmpeg::util::frame::Video::empty();
        let mut sw_vframe = ffmpeg::util::frame::Video::empty();

        if self.video_dec.receive_frame(&mut raw_vframe).is_ok() {
            return convert_av_frame_to_yuv(
                &raw_vframe,
                &mut sw_vframe,
                self.video_tb_sec,
                self.full_range,
            )
            .map(Some);
        }

        for (stream, packet) in self.ictx.packets() {
            if stream.index() == self.video_stream_idx
                && self.video_dec.send_packet(&packet).is_ok()
                && self.video_dec.receive_frame(&mut raw_vframe).is_ok()
            {
                return convert_av_frame_to_yuv(
                    &raw_vframe,
                    &mut sw_vframe,
                    self.video_tb_sec,
                    self.full_range,
                )
                .map(Some);
            }
        }

        let _ = self.video_dec.send_eof();
        if self.video_dec.receive_frame(&mut raw_vframe).is_ok() {
            return convert_av_frame_to_yuv(
                &raw_vframe,
                &mut sw_vframe,
                self.video_tb_sec,
                self.full_range,
            )
            .map(Some);
        }

        self.at_eof = true;
        Ok(None)
    }
}

impl Drop for HardwareVideoDecoder {
    fn drop(&mut self) {
        if !self.hw_device_ctx.is_null() {
            unsafe {
                ffmpeg::ffi::av_buffer_unref(&mut self.hw_device_ctx);
            }
        }
    }
}

fn try_attach_hardware_device(
    vctx: &mut ffmpeg::codec::context::Context,
) -> *mut ffmpeg::ffi::AVBufferRef {
    let candidates = [
        ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
        ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA,
    ];

    for dev_type in candidates {
        let mut hw_ctx: *mut ffmpeg::ffi::AVBufferRef = ptr::null_mut();
        let ret = unsafe {
            ffmpeg::ffi::av_hwdevice_ctx_create(&mut hw_ctx, dev_type, ptr::null(), ptr::null_mut(), 0)
        };
        if ret >= 0 && !hw_ctx.is_null() {
            unsafe {
                (*vctx.as_mut_ptr()).hw_device_ctx = ffmpeg::ffi::av_buffer_ref(hw_ctx);
            }
            tracing::info!("Initialized FFmpeg hardware decoder: {dev_type:?}");
            return hw_ctx;
        }
    }

    ptr::null_mut()
}

fn convert_av_frame_to_yuv(
    raw: &ffmpeg::util::frame::Video,
    sw_scratch: &mut ffmpeg::util::frame::Video,
    tb_sec: f64,
    default_full_range: bool,
) -> anyhow::Result<DecodedYuvFrame> {
    let is_hw_frame = unsafe { !(*raw.as_ptr()).hw_frames_ctx.is_null() };
    let src_frame: &ffmpeg::util::frame::Video = if is_hw_frame {
        unsafe {
            ffmpeg::ffi::av_frame_unref(sw_scratch.as_mut_ptr());
            let err = ffmpeg::ffi::av_hwframe_transfer_data(
                sw_scratch.as_mut_ptr(),
                raw.as_ptr(),
                0,
            );
            if err < 0 {
                anyhow::bail!("av_hwframe_transfer_data failed with error {err}");
            }
        }
        sw_scratch
    } else {
        raw
    };

    let raw_pts = unsafe {
        let best = (*raw.as_ptr()).best_effort_timestamp;
        if best != ffmpeg::ffi::AV_NOPTS_VALUE {
            best
        } else {
            raw.pts().unwrap_or(0)
        }
    };
    let pts_sec = (raw_pts as f64 * tb_sec).max(0.0);
    let width = src_frame.width();
    let height = src_frame.height();
    let full_range = default_full_range
        || matches!(src_frame.color_range(), ffmpeg::util::color::Range::JPEG);

    let fmt = src_frame.format();
    match fmt {
        ffmpeg::format::Pixel::YUV422P10LE => Ok(DecodedYuvFrame {
            width,
            height,
            pts_sec,
            format: YuvPixelFormat::Yuv422P10Le,
            full_range,
            y_plane: pack_plane_tight(src_frame, 0, (width * 2) as usize, height as usize),
            u_plane: pack_plane_tight(src_frame, 1, ((width / 2) * 2) as usize, height as usize),
            v_plane: pack_plane_tight(src_frame, 2, ((width / 2) * 2) as usize, height as usize),
        }),
        ffmpeg::format::Pixel::YUV420P10LE => Ok(DecodedYuvFrame {
            width,
            height,
            pts_sec,
            format: YuvPixelFormat::Yuv420P10Le,
            full_range,
            y_plane: pack_plane_tight(src_frame, 0, (width * 2) as usize, height as usize),
            u_plane: pack_plane_tight(
                src_frame,
                1,
                ((width / 2) * 2) as usize,
                (height / 2) as usize,
            ),
            v_plane: pack_plane_tight(
                src_frame,
                2,
                ((width / 2) * 2) as usize,
                (height / 2) as usize,
            ),
        }),
        ffmpeg::format::Pixel::P210LE => Ok(DecodedYuvFrame {
            width,
            height,
            pts_sec,
            format: YuvPixelFormat::P210Le,
            full_range,
            y_plane: pack_plane_tight(src_frame, 0, (width * 2) as usize, height as usize),
            u_plane: pack_plane_tight(src_frame, 1, ((width / 2) * 4) as usize, height as usize),
            v_plane: Vec::new(),
        }),
        ffmpeg::format::Pixel::P010LE => Ok(DecodedYuvFrame {
            width,
            height,
            pts_sec,
            format: YuvPixelFormat::P010Le,
            full_range,
            y_plane: pack_plane_tight(src_frame, 0, (width * 2) as usize, height as usize),
            u_plane: pack_plane_tight(
                src_frame,
                1,
                ((width / 2) * 4) as usize,
                (height / 2) as usize,
            ),
            v_plane: Vec::new(),
        }),
        ffmpeg::format::Pixel::NV12 => {
            let y8 = pack_plane_tight(src_frame, 0, width as usize, height as usize);
            let uv8 = pack_plane_tight(
                src_frame,
                1,
                ((width / 2) * 2) as usize,
                (height / 2) as usize,
            );
            let y16: Vec<u16> = y8.into_iter().map(|b| (u16::from(b)) << 8).collect();
            let uv16: Vec<u16> = uv8.into_iter().map(|b| (u16::from(b)) << 8).collect();
            Ok(DecodedYuvFrame {
                width,
                height,
                pts_sec,
                format: YuvPixelFormat::P010Le,
                full_range,
                y_plane: bytemuck::cast_slice(&y16).to_vec(),
                u_plane: bytemuck::cast_slice(&uv16).to_vec(),
                v_plane: Vec::new(),
            })
        }
        ffmpeg::format::Pixel::YUV420P | ffmpeg::format::Pixel::YUVJ420P => {
            let y8 = pack_plane_tight(src_frame, 0, width as usize, height as usize);
            let u8p = pack_plane_tight(src_frame, 1, (width / 2) as usize, (height / 2) as usize);
            let v8p = pack_plane_tight(src_frame, 2, (width / 2) as usize, (height / 2) as usize);
            let y16: Vec<u16> = y8.into_iter().map(u16::from).collect();
            let u16p: Vec<u16> = u8p.into_iter().map(u16::from).collect();
            let v16p: Vec<u16> = v8p.into_iter().map(u16::from).collect();
            Ok(DecodedYuvFrame {
                width,
                height,
                pts_sec,
                format: YuvPixelFormat::Yuv420P8,
                full_range,
                y_plane: bytemuck::cast_slice(&y16).to_vec(),
                u_plane: bytemuck::cast_slice(&u16p).to_vec(),
                v_plane: bytemuck::cast_slice(&v16p).to_vec(),
            })
        }
        other => {
            let mut scaler = ffmpeg::software::scaling::Context::get(
                other,
                width,
                height,
                ffmpeg::format::Pixel::YUV422P10LE,
                width,
                height,
                ffmpeg::software::scaling::Flags::BILINEAR,
            )
            .with_context(|| format!("Unsupported pixel format {other:?}"))?;
            let mut converted = ffmpeg::util::frame::Video::empty();
            scaler.run(src_frame, &mut converted)?;
            Ok(DecodedYuvFrame {
                width,
                height,
                pts_sec,
                format: YuvPixelFormat::Yuv422P10Le,
                full_range,
                y_plane: pack_plane_tight(&converted, 0, (width * 2) as usize, height as usize),
                u_plane: pack_plane_tight(
                    &converted,
                    1,
                    ((width / 2) * 2) as usize,
                    height as usize,
                ),
                v_plane: pack_plane_tight(
                    &converted,
                    2,
                    ((width / 2) * 2) as usize,
                    height as usize,
                ),
            })
        }
    }
}

fn pack_plane_tight(
    frame: &ffmpeg::util::frame::Video,
    plane: usize,
    row_bytes: usize,
    rows: usize,
) -> Vec<u8> {
    let stride = frame.stride(plane);
    let data = frame.data(plane);
    if stride == row_bytes {
        return data[..row_bytes * rows].to_vec();
    }
    let mut out = Vec::with_capacity(row_bytes * rows);
    for r in 0..rows {
        let start = r * stride;
        out.extend_from_slice(&data[start..start + row_bytes]);
    }
    out
}

fn player_worker_loop(cmd_rx: Receiver<PlayerCommand>, evt_tx: SyncSender<PlayerEvent>) {
    let audio = AudioPlaybackEngine::new();
    let mut decoder: Option<HardwareVideoDecoder> = None;
    let mut playing = false;
    let mut reached_end = false;
    let mut frames_since_play: u64 = 0;
    let mut current_pts = 0.0_f64;
    let mut trim_in_sec: Option<f64> = None;
    let mut trim_out_sec: Option<f64> = None;
    let mut wall_start = Instant::now();
    let mut pts_at_wall_start = 0.0_f64;

    loop {
        let timeout = if playing && decoder.is_some() {
            Duration::from_millis(2)
        } else {
            Duration::from_millis(50)
        };

        let mut pending_seek: Option<f64> = None;
        let first_cmd = cmd_rx.recv_timeout(timeout).ok();
        let mut cmds = Vec::new();
        if let Some(c) = first_cmd {
            cmds.push(c);
            while let Ok(next_c) = cmd_rx.try_recv() {
                cmds.push(next_c);
            }
        }

        for cmd in cmds {
            match cmd {
                PlayerCommand::Shutdown => return,
                PlayerCommand::Open {
                    path,
                    trim_in_sec: tin,
                    trim_out_sec: tout,
                } => {
                    playing = false;
                    reached_end = false;
                    frames_since_play = 0;
                    audio.set_playing(false);
                    trim_in_sec = tin;
                    trim_out_sec = tout;
                    let start_t = tin.unwrap_or(0.0);

                    match HardwareVideoDecoder::open(&path) {
                        Ok(mut dec) => {
                            match dec.seek_exact(start_t) {
                                Ok(Some(frame)) => {
                                    current_pts = frame.pts_sec;
                                    audio.open(path, current_pts, tout);
                                    let _ = evt_tx.try_send(PlayerEvent::Frame(frame));
                                }
                                Ok(None) => {
                                    audio.open(path, start_t, tout);
                                }
                                Err(e) => {
                                    let _ = evt_tx.try_send(PlayerEvent::Error(format!("{e:#}")));
                                }
                            }
                            decoder = Some(dec);
                        }
                        Err(e) => {
                            decoder = None;
                            let _ = evt_tx.try_send(PlayerEvent::Error(format!("{e:#}")));
                        }
                    }
                }
                PlayerCommand::Seek(t) => {
                    reached_end = false;
                    pending_seek = Some(t);
                }
                PlayerCommand::SetPlaying(play) => {
                    playing = play;
                    if play {
                        frames_since_play = 0;
                        let start_t = trim_in_sec.unwrap_or(0.0);
                        let needs_restart = if let Some(dec) = &decoder {
                            let effective_end = trim_out_sec.unwrap_or_else(|| dec.duration_sec());
                            let end_tol = (2.0 / dec.fps().max(1.0)).max(0.04);
                            reached_end
                                || dec.is_at_eof()
                                || (effective_end > start_t + end_tol
                                    && current_pts + end_tol >= effective_end)
                        } else {
                            false
                        };
                        if needs_restart {
                            reached_end = false;
                            pending_seek = Some(start_t);
                        }
                        audio.set_playing(true);
                        wall_start = Instant::now();
                        pts_at_wall_start = current_pts;
                    } else {
                        audio.set_playing(false);
                    }
                }
                PlayerCommand::StepFrame(delta) => {
                    playing = false;
                    reached_end = false;
                    audio.set_playing(false);
                    if let Some(dec) = &decoder {
                        let dt = f64::from(delta) / dec.fps().max(1.0);
                        pending_seek = Some((current_pts + dt).max(0.0));
                    }
                }
                PlayerCommand::SetTrim {
                    trim_in_sec: tin,
                    trim_out_sec: tout,
                } => {
                    trim_in_sec = tin;
                    trim_out_sec = tout;
                    audio.set_trim_out(tout);
                }
            }
        }

        if let (Some(target_t), Some(dec)) = (pending_seek, decoder.as_mut()) {
            match dec.seek_exact(target_t) {
                Ok(Some(frame)) => {
                    current_pts = frame.pts_sec;
                    audio.seek(current_pts);
                    wall_start = Instant::now();
                    pts_at_wall_start = current_pts;
                    let _ = evt_tx.send(PlayerEvent::Frame(frame));
                }
                Ok(None) => {}
                Err(e) => {
                    let _ = evt_tx.try_send(PlayerEvent::Error(format!("{e:#}")));
                }
            }
        }

        if playing && let Some(dec) = decoder.as_mut() {
            match dec.decode_next_video_frame() {
                Ok(Some(frame)) => {
                    let pts = frame.pts_sec;
                    if let Some(tout) = trim_out_sec
                        && pts > tout
                    {
                        playing = false;
                        reached_end = true;
                        audio.set_playing(false);
                        let _ = evt_tx.try_send(PlayerEvent::PlaybackEnded(tout));
                        continue;
                    }

                    let master_now = if audio.is_clock_authoritative() {
                        audio.current_clock_sec()
                    } else {
                        pts_at_wall_start + wall_start.elapsed().as_secs_f64()
                    };
                    if pts > master_now {
                        let wait_sec = (pts - master_now).min(0.100);
                        if wait_sec > 0.002 {
                            thread::sleep(Duration::from_secs_f64(wait_sec));
                        }
                    }

                    current_pts = pts;
                    frames_since_play += 1;
                    let _ = evt_tx.try_send(PlayerEvent::Frame(frame));
                }
                Ok(None) => {
                    let start_t = trim_in_sec.unwrap_or(0.0);
                    if frames_since_play == 0 && current_pts > start_t + 0.02 {
                        // Play was pressed right on the final video frame (where container duration
                        // exceeded final video PTS); rewind immediately and play from start!
                        if let Ok(Some(first_frame)) = dec.seek_exact(start_t) {
                            current_pts = first_frame.pts_sec;
                            audio.seek(current_pts);
                            audio.set_playing(true);
                            wall_start = Instant::now();
                            pts_at_wall_start = current_pts;
                            frames_since_play = 1;
                            let _ = evt_tx.send(PlayerEvent::Frame(first_frame));
                            continue;
                        }
                    }
                    playing = false;
                    reached_end = true;
                    audio.set_playing(false);
                    let _ = evt_tx.try_send(PlayerEvent::PlaybackEnded(current_pts));
                }
                Err(e) => {
                    playing = false;
                    audio.set_playing(false);
                    let _ = evt_tx.try_send(PlayerEvent::Error(format!("{e:#}")));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    #[test]
    fn pressing_play_at_end_of_clip_restarts_from_beginning() {
        let tmp_mp4 = std::env::temp_dir().join(format!(
            "headroom_eof_restart_test_{}.mp4",
            std::process::id()
        ));
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=64x64:r=20:d=0.4",
                "-c:v",
                "mpeg4",
                tmp_mp4.to_str().unwrap(),
            ])
            .output()
            .expect("synthesize short MP4");
        assert!(status.status.success());

        let player = InteractivePlayer::new();
        player.send(PlayerCommand::Open {
            path: tmp_mp4.clone(),
            trim_in_sec: None,
            trim_out_sec: None,
        });
        thread::sleep(Duration::from_millis(80));
        let _ = player.poll_latest();

        // Scrub to 100% end of clip (`0.4s`) and press Play -> must rewind to 0.0s and play through
        player.send(PlayerCommand::Seek(0.40));
        thread::sleep(Duration::from_millis(80));
        let (end_frame, _, _) = player.poll_latest();
        assert!(end_frame.unwrap().pts_sec >= 0.30);

        player.send(PlayerCommand::SetPlaying(true));
        thread::sleep(Duration::from_millis(60));
        let (restarted_frame, _, _) = player.poll_latest();
        let restarted_pts = restarted_frame.expect("must emit restarted frame").pts_sec;
        assert!(
            restarted_pts < 0.15,
            "Pressing Play at end of clip must restart near 0.0s, got {restarted_pts}"
        );

        let _ = std::fs::remove_file(&tmp_mp4);
    }
}
