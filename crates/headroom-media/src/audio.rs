use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, bail};
use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ffmpeg_next as ffmpeg;

use crate::ensure_ffmpeg_init;

/// Direct `libswresample` (`swr_convert`) wrapper that handles Canon PCM tracks with
/// `AV_CHANNEL_ORDER_UNSPEC` as well as arbitrary output sample rates (`44.1k..192k`) and channel counts.
pub struct DirectSwResampler {
    ptr: *mut ffmpeg::ffi::SwrContext,
    src_fmt: ffmpeg::ffi::AVSampleFormat,
    src_rate: i32,
    src_channels: i32,
    dst_fmt: ffmpeg::ffi::AVSampleFormat,
    dst_rate: i32,
    dst_channels: usize,
}

unsafe impl Send for DirectSwResampler {}

impl DirectSwResampler {
    fn new_for_frame(
        frame: &ffmpeg::util::frame::Audio,
        dst_fmt: ffmpeg::ffi::AVSampleFormat,
        dst_rate: u32,
        dst_channels: u16,
    ) -> anyhow::Result<Self> {
        unsafe {
            let raw = frame.as_ptr();
            let src_fmt: ffmpeg::ffi::AVSampleFormat = core::mem::transmute((*raw).format);
            let src_rate = (*raw).sample_rate.max(1);
            let src_channels = (*raw).ch_layout.nb_channels.max(1);

            let mut in_layout: ffmpeg::ffi::AVChannelLayout = core::mem::zeroed();
            if (*raw).ch_layout.order == ffmpeg::ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC {
                ffmpeg::ffi::av_channel_layout_default(&mut in_layout, src_channels);
            } else {
                ffmpeg::ffi::av_channel_layout_copy(&mut in_layout, &(*raw).ch_layout);
            }

            let mut out_layout: ffmpeg::ffi::AVChannelLayout = core::mem::zeroed();
            ffmpeg::ffi::av_channel_layout_default(&mut out_layout, i32::from(dst_channels.max(1)));

            let mut swr_ptr: *mut ffmpeg::ffi::SwrContext = ptr::null_mut();
            let err = ffmpeg::ffi::swr_alloc_set_opts2(
                &mut swr_ptr,
                &out_layout,
                dst_fmt,
                dst_rate.max(1) as i32,
                &in_layout,
                src_fmt,
                src_rate,
                0,
                ptr::null_mut(),
            );
            ffmpeg::ffi::av_channel_layout_uninit(&mut in_layout);
            ffmpeg::ffi::av_channel_layout_uninit(&mut out_layout);

            if err < 0 || swr_ptr.is_null() {
                bail!("swr_alloc_set_opts2 failed with error {err}");
            }

            let init_err = ffmpeg::ffi::swr_init(swr_ptr);
            if init_err < 0 {
                ffmpeg::ffi::swr_free(&mut swr_ptr);
                bail!("swr_init failed with error {init_err}");
            }

            Ok(Self {
                ptr: swr_ptr,
                src_fmt,
                src_rate,
                src_channels,
                dst_fmt,
                dst_rate: dst_rate.max(1) as i32,
                dst_channels: usize::from(dst_channels.max(1)),
            })
        }
    }

    fn matches_frame(&self, frame: &ffmpeg::util::frame::Audio) -> bool {
        unsafe {
            let raw = frame.as_ptr();
            let fmt: ffmpeg::ffi::AVSampleFormat = core::mem::transmute((*raw).format);
            fmt == self.src_fmt
                && (*raw).sample_rate == self.src_rate
                && (*raw).ch_layout.nb_channels == self.src_channels
        }
    }

    fn convert_f32(
        &mut self,
        frame: &ffmpeg::util::frame::Audio,
        out: &mut Vec<f32>,
    ) -> anyhow::Result<usize> {
        debug_assert_eq!(self.dst_fmt, ffmpeg::ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT);
        unsafe {
            let raw = frame.as_ptr();
            let in_samples = (*raw).nb_samples;
            if in_samples <= 0 {
                out.clear();
                return Ok(0);
            }
            let delay = ffmpeg::ffi::swr_get_delay(self.ptr, i64::from(self.src_rate));
            let max_out_frames = ffmpeg::ffi::av_rescale_rnd(
                delay + i64::from(in_samples),
                i64::from(self.dst_rate),
                i64::from(self.src_rate),
                ffmpeg::ffi::AVRounding::AV_ROUND_UP,
            )
            .max(1) as usize
                + 32;

            out.resize(max_out_frames * self.dst_channels, 0.0);
            let mut out_ptr = out.as_mut_ptr() as *mut u8;
            let in_ptrs = (*raw).extended_data as *const *const u8;

            let got = ffmpeg::ffi::swr_convert(
                self.ptr,
                &mut out_ptr,
                max_out_frames as i32,
                in_ptrs,
                in_samples,
            );
            if got < 0 {
                bail!("swr_convert (f32) failed with error {got}");
            }
            let total_samples = (got as usize) * self.dst_channels;
            out.truncate(total_samples);
            Ok(got as usize)
        }
    }

    fn convert_i16(
        &mut self,
        frame: &ffmpeg::util::frame::Audio,
        out: &mut Vec<i16>,
    ) -> anyhow::Result<usize> {
        debug_assert_eq!(self.dst_fmt, ffmpeg::ffi::AVSampleFormat::AV_SAMPLE_FMT_S16);
        unsafe {
            let raw = frame.as_ptr();
            let in_samples = (*raw).nb_samples;
            if in_samples <= 0 {
                out.clear();
                return Ok(0);
            }
            let delay = ffmpeg::ffi::swr_get_delay(self.ptr, i64::from(self.src_rate));
            let max_out_frames = ffmpeg::ffi::av_rescale_rnd(
                delay + i64::from(in_samples),
                i64::from(self.dst_rate),
                i64::from(self.src_rate),
                ffmpeg::ffi::AVRounding::AV_ROUND_UP,
            )
            .max(1) as usize
                + 32;

            out.resize(max_out_frames * self.dst_channels, 0);
            let mut out_ptr = out.as_mut_ptr() as *mut u8;
            let in_ptrs = (*raw).extended_data as *const *const u8;

            let got = ffmpeg::ffi::swr_convert(
                self.ptr,
                &mut out_ptr,
                max_out_frames as i32,
                in_ptrs,
                in_samples,
            );
            if got < 0 {
                bail!("swr_convert (i16) failed with error {got}");
            }
            let total_samples = (got as usize) * self.dst_channels;
            out.truncate(total_samples);
            Ok(got as usize)
        }
    }
}

impl Drop for DirectSwResampler {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffmpeg::ffi::swr_free(&mut self.ptr);
            }
        }
    }
}

enum AudioThreadCmd {
    Open {
        path: PathBuf,
        start_sec: f64,
        trim_out_sec: Option<f64>,
    },
    Seek(f64),
    SetPlaying(bool),
    SetTrimOut(Option<f64>),
    Shutdown,
}

/// Independent audio demux + decode + `cpal` WASAPI engine running on its own thread so
/// video NVDEC keyframe seeking and frame sleeps never starve or drop audio chunks.
pub struct AudioPlaybackEngine {
    cmd_tx: Sender<AudioThreadCmd>,
    clock_sec_bits: Arc<AtomicU64>,
    active_audio: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AudioPlaybackEngine {
    pub fn new() -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let clock_sec_bits = Arc::new(AtomicU64::new(0.0_f64.to_bits()));
        let active_audio = Arc::new(AtomicBool::new(false));

        let clock_bg = Arc::clone(&clock_sec_bits);
        let active_bg = Arc::clone(&active_audio);

        let worker = thread::Builder::new()
            .name("headroom-audio-engine".into())
            .spawn(move || audio_engine_thread(cmd_rx, clock_bg, active_bg))
            .expect("spawn audio engine thread");

        Self {
            cmd_tx,
            clock_sec_bits,
            active_audio,
            worker: Some(worker),
        }
    }

    pub fn open(&self, path: PathBuf, start_sec: f64, trim_out_sec: Option<f64>) {
        let _ = self.cmd_tx.send(AudioThreadCmd::Open {
            path,
            start_sec,
            trim_out_sec,
        });
    }

    pub fn seek(&self, target_sec: f64) {
        let _ = self.cmd_tx.send(AudioThreadCmd::Seek(target_sec));
    }

    pub fn set_playing(&self, playing: bool) {
        let _ = self.cmd_tx.send(AudioThreadCmd::SetPlaying(playing));
    }

    pub fn set_trim_out(&self, trim_out_sec: Option<f64>) {
        let _ = self.cmd_tx.send(AudioThreadCmd::SetTrimOut(trim_out_sec));
    }

    /// Returns true if an audio device + clip audio stream are active and currently playing.
    pub fn is_clock_authoritative(&self) -> bool {
        self.active_audio.load(Ordering::Relaxed)
    }

    /// Current played audio timestamp in seconds.
    pub fn current_clock_sec(&self) -> f64 {
        f64::from_bits(self.clock_sec_bits.load(Ordering::Relaxed))
    }
}

impl Drop for AudioPlaybackEngine {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(AudioThreadCmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Independent FFmpeg audio stream reader/decoder for a single media file.
pub struct AudioStreamReader {
    ictx: ffmpeg::format::context::Input,
    stream_idx: usize,
    tb_sec: f64,
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<DirectSwResampler>,
    dst_rate: u32,
    dst_channels: u16,
    decode_frame: ffmpeg::util::frame::Audio,
    resample_scratch: Vec<f32>,
    eof: bool,
}

impl AudioStreamReader {
    pub fn open(path: &Path, dst_rate: u32, dst_channels: u16) -> anyhow::Result<Option<Self>> {
        ensure_ffmpeg_init();
        let ictx = ffmpeg::format::input(path)?;
        let Some(astream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
            return Ok(None);
        };
        let stream_idx = astream.index();
        let tb = astream.time_base();
        let tb_sec = if tb.denominator() > 0 {
            f64::from(tb.numerator()) / f64::from(tb.denominator())
        } else {
            1.0 / 48000.0
        };

        let ctx_dec = ffmpeg::codec::context::Context::from_parameters(astream.parameters())?;
        let decoder = ctx_dec.decoder().audio()?;

        Ok(Some(Self {
            ictx,
            stream_idx,
            tb_sec,
            decoder,
            resampler: None,
            dst_rate: dst_rate.max(1),
            dst_channels: dst_channels.max(1),
            decode_frame: ffmpeg::util::frame::Audio::empty(),
            resample_scratch: Vec::new(),
            eof: false,
        }))
    }

    /// Seeks to `target_sec`, flushes decoder/resampler, and decodes up to `prebuffer_sec` of
    /// sample-accurate audio starting at `>= target_sec` into `out_samples`.
    pub fn seek_and_prebuffer(
        &mut self,
        target_sec: f64,
        trim_out_sec: Option<f64>,
        prebuffer_sec: f64,
        out_samples: &mut Vec<f32>,
    ) {
        out_samples.clear();
        let clamped = target_sec.max(0.0);
        let ts_av = (clamped * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        let _ = self.ictx.seek(ts_av, ..ts_av.saturating_add(1));
        self.decoder.flush();
        self.resampler = None;
        self.eof = false;

        let target_sample_count =
            (prebuffer_sec * f64::from(self.dst_rate) * f64::from(self.dst_channels)) as usize;
        while out_samples.len() < target_sample_count && !self.eof {
            if !self.decode_next_chunk(clamped, trim_out_sec, out_samples) {
                break;
            }
        }
    }

    /// Decodes the next interleaved `f32` audio chunk in `[min_pts_sec, trim_out_sec]` and appends to `out_samples`.
    pub fn decode_next_chunk(
        &mut self,
        min_pts_sec: f64,
        trim_out_sec: Option<f64>,
        out_samples: &mut Vec<f32>,
    ) -> bool {
        loop {
            if self.decoder.receive_frame(&mut self.decode_frame).is_ok() {
                if let Some(keep) = self.convert_current_frame(min_pts_sec, trim_out_sec) {
                    if !keep.is_empty() {
                        out_samples.extend_from_slice(keep);
                        return true;
                    }
                    continue;
                } else {
                    self.eof = true;
                    return false;
                }
            }

            if self.eof {
                return false;
            }

            let mut fed_packet = false;
            for (stream, packet) in self.ictx.packets() {
                if stream.index() == self.stream_idx {
                    let _ = self.decoder.send_packet(&packet);
                    fed_packet = true;
                    break;
                }
            }

            if !fed_packet {
                let _ = self.decoder.send_eof();
                self.eof = true;
            }
        }
    }

    fn convert_current_frame(
        &mut self,
        min_pts_sec: f64,
        trim_out_sec: Option<f64>,
    ) -> Option<&[f32]> {
        let raw_pts = unsafe {
            let best = (*self.decode_frame.as_ptr()).best_effort_timestamp;
            if best != ffmpeg::ffi::AV_NOPTS_VALUE {
                best
            } else {
                self.decode_frame.pts().unwrap_or(0)
            }
        };
        let frame_pts = (raw_pts as f64 * self.tb_sec).max(0.0);
        let src_rate = f64::from(self.decode_frame.rate().max(1));
        let frame_dur = self.decode_frame.samples() as f64 / src_rate;
        let frame_end = frame_pts + frame_dur;

        if let Some(tout) = trim_out_sec
            && tout > 0.0
            && frame_pts >= tout
        {
            return None;
        }
        if frame_end <= min_pts_sec {
            self.resample_scratch.clear();
            return Some(&self.resample_scratch);
        }

        let needs_init = self
            .resampler
            .as_ref()
            .is_none_or(|r| !r.matches_frame(&self.decode_frame));
        if needs_init {
            match DirectSwResampler::new_for_frame(
                &self.decode_frame,
                ffmpeg::ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT,
                self.dst_rate,
                self.dst_channels,
            ) {
                Ok(r) => self.resampler = Some(r),
                Err(e) => {
                    tracing::warn!("Audio resampler init failed: {e}");
                    self.resample_scratch.clear();
                    return Some(&self.resample_scratch);
                }
            }
        }

        let resamp = self.resampler.as_mut().unwrap();
        let Ok(out_frames) = resamp.convert_f32(&self.decode_frame, &mut self.resample_scratch)
        else {
            self.resample_scratch.clear();
            return Some(&self.resample_scratch);
        };
        if out_frames == 0 {
            return Some(&self.resample_scratch);
        }

        let ch = usize::from(self.dst_channels);
        let skip_start = if frame_pts < min_pts_sec {
            (((min_pts_sec - frame_pts) * f64::from(self.dst_rate)).round() as usize)
                .min(out_frames)
        } else {
            0
        };
        let keep_end = if let Some(tout) = trim_out_sec
            && tout > 0.0
            && frame_end > tout
        {
            (((tout - frame_pts).max(0.0) * f64::from(self.dst_rate)).round() as usize)
                .min(out_frames)
        } else {
            out_frames
        };

        if keep_end <= skip_start {
            if trim_out_sec.is_some_and(|tout| tout > 0.0 && frame_end >= tout) {
                return None;
            }
            return Some(&[]);
        }

        Some(&self.resample_scratch[skip_start * ch..keep_end * ch])
    }
}

fn audio_engine_thread(
    cmd_rx: Receiver<AudioThreadCmd>,
    clock_sec_bits: Arc<AtomicU64>,
    active_audio: Arc<AtomicBool>,
) {
    let ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::with_capacity(48000 * 4)));
    let playing_flag = Arc::new(AtomicBool::new(false));

    let cpal_out = build_cpal_stream(
        Arc::clone(&ring),
        Arc::clone(&playing_flag),
        Arc::clone(&clock_sec_bits),
    );
    let (sample_rate, channels, has_device, _stream_keepalive) = match cpal_out {
        Some((sr, ch, stream)) => (sr, ch, true, Some(stream)),
        None => (48000, 2, false, None),
    };

    let mut reader: Option<AudioStreamReader> = None;
    let mut playing = false;
    let mut min_pts_sec = 0.0_f64;
    let mut trim_out_sec: Option<f64> = None;
    let mut chunk_buf: Vec<f32> = Vec::with_capacity(8192);

    let max_ring_samples = (sample_rate as usize) * (channels as usize); // ~1.0s buffer cap
    let low_water_samples = max_ring_samples / 2; // top up whenever < 0.5s buffered

    loop {
        let timeout = if playing && reader.is_some() && has_device {
            Duration::from_millis(5)
        } else {
            Duration::from_millis(40)
        };

        let first = cmd_rx.recv_timeout(timeout).ok();
        let mut cmds = Vec::new();
        if let Some(c) = first {
            cmds.push(c);
            while let Ok(nc) = cmd_rx.try_recv() {
                cmds.push(nc);
            }
        }

        let mut latest_seek: Option<f64> = None;
        for cmd in cmds {
            match cmd {
                AudioThreadCmd::Shutdown => return,
                AudioThreadCmd::Open {
                    path,
                    start_sec,
                    trim_out_sec: tout,
                } => {
                    playing = false;
                    playing_flag.store(false, Ordering::SeqCst);
                    active_audio.store(false, Ordering::Relaxed);
                    trim_out_sec = tout;
                    min_pts_sec = start_sec.max(0.0);
                    clock_sec_bits.store(min_pts_sec.to_bits(), Ordering::Relaxed);

                    if has_device {
                        match AudioStreamReader::open(&path, sample_rate, channels) {
                            Ok(Some(mut r)) => {
                                r.seek_and_prebuffer(
                                    min_pts_sec,
                                    trim_out_sec,
                                    0.25,
                                    &mut chunk_buf,
                                );
                                if let Ok(mut q) = ring.lock() {
                                    q.clear();
                                    q.extend(chunk_buf.iter().copied());
                                }
                                reader = Some(r);
                            }
                            _ => {
                                if let Ok(mut q) = ring.lock() {
                                    q.clear();
                                }
                                reader = None;
                            }
                        }
                    }
                }
                AudioThreadCmd::Seek(t) => {
                    latest_seek = Some(t.max(0.0));
                }
                AudioThreadCmd::SetPlaying(play) => {
                    playing = play;
                    playing_flag.store(play && has_device && reader.is_some(), Ordering::SeqCst);
                    active_audio.store(play && has_device && reader.is_some(), Ordering::Relaxed);
                }
                AudioThreadCmd::SetTrimOut(tout) => {
                    trim_out_sec = tout;
                }
            }
        }

        if let Some(target_t) = latest_seek {
            min_pts_sec = target_t;
            playing_flag.store(false, Ordering::SeqCst);
            clock_sec_bits.store(target_t.to_bits(), Ordering::Relaxed);

            if let Some(r) = reader.as_mut() {
                r.seek_and_prebuffer(target_t, trim_out_sec, 0.25, &mut chunk_buf);
                if let Ok(mut q) = ring.lock() {
                    q.clear();
                    q.extend(chunk_buf.iter().copied());
                }
            } else if let Ok(mut q) = ring.lock() {
                q.clear();
            }

            playing_flag.store(playing && has_device && reader.is_some(), Ordering::SeqCst);
            active_audio.store(playing && has_device && reader.is_some(), Ordering::Relaxed);
        }

        if playing
            && has_device
            && let Some(r) = reader.as_mut()
            && !r.eof
        {
            let cur_len = ring.lock().map(|q| q.len()).unwrap_or(0);
            if cur_len < low_water_samples {
                chunk_buf.clear();
                while chunk_buf.len() + cur_len < max_ring_samples && !r.eof {
                    if !r.decode_next_chunk(min_pts_sec, trim_out_sec, &mut chunk_buf) {
                        break;
                    }
                }
                if !chunk_buf.is_empty()
                    && let Ok(mut q) = ring.lock()
                {
                    q.extend(chunk_buf.iter().copied());
                }
            }
        }
    }
}

fn build_cpal_stream(
    ring: Arc<Mutex<VecDeque<f32>>>,
    playing: Arc<AtomicBool>,
    clock_sec_bits: Arc<AtomicU64>,
) -> Option<(u32, u16, cpal::Stream)> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let supported = device.default_output_config().ok()?;

    let sample_format = supported.sample_format();
    let sample_rate = supported.sample_rate();
    let channels = supported.channels().max(1);
    let config: cpal::StreamConfig = supported.into();

    let sr_f64 = f64::from(sample_rate.max(1));
    let ch_usize = usize::from(channels);

    let err_fn = |err| {
        tracing::warn!("cpal output stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => device
            .build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    fill_cpal_buffer(data, &ring, &playing, &clock_sec_bits, sr_f64, ch_usize, |s| s);
                },
                err_fn,
                None,
            )
            .ok()?,
        SampleFormat::I16 => device
            .build_output_stream(
                config,
                move |data: &mut [i16], _| {
                    fill_cpal_buffer(
                        data,
                        &ring,
                        &playing,
                        &clock_sec_bits,
                        sr_f64,
                        ch_usize,
                        |s| (s.clamp(-1.0, 1.0) * 32767.0) as i16,
                    );
                },
                err_fn,
                None,
            )
            .ok()?,
        SampleFormat::U16 => device
            .build_output_stream(
                config,
                move |data: &mut [u16], _| {
                    fill_cpal_buffer(
                        data,
                        &ring,
                        &playing,
                        &clock_sec_bits,
                        sr_f64,
                        ch_usize,
                        |s| ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16,
                    );
                },
                err_fn,
                None,
            )
            .ok()?,
        SampleFormat::I32 => device
            .build_output_stream(
                config,
                move |data: &mut [i32], _| {
                    fill_cpal_buffer(
                        data,
                        &ring,
                        &playing,
                        &clock_sec_bits,
                        sr_f64,
                        ch_usize,
                        |s| (f64::from(s.clamp(-1.0, 1.0)) * 2147483647.0) as i32,
                    );
                },
                err_fn,
                None,
            )
            .ok()?,
        _ => return None,
    };

    stream.play().ok()?;
    Some((sample_rate, channels, stream))
}

fn fill_cpal_buffer<T: cpal::Sample + Default, F: Fn(f32) -> T>(
    data: &mut [T],
    ring: &Arc<Mutex<VecDeque<f32>>>,
    playing: &Arc<AtomicBool>,
    clock_sec_bits: &Arc<AtomicU64>,
    sr_f64: f64,
    ch_usize: usize,
    convert: F,
) {
    let zero = convert(0.0);
    if !playing.load(Ordering::Relaxed) {
        data.fill(zero);
        return;
    }

    let mut consumed = 0usize;
    if let Ok(mut q) = ring.lock() {
        for out in data.iter_mut() {
            if let Some(s) = q.pop_front() {
                *out = convert(s);
                consumed += 1;
            } else {
                *out = zero;
            }
        }
    } else {
        data.fill(zero);
    }

    if consumed > 0 && ch_usize > 0 {
        let dt = (consumed as f64 / ch_usize as f64) / sr_f64;
        let _ = clock_sec_bits.try_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
            Some((f64::from_bits(bits) + dt).to_bits())
        });
    }
}

/// Extracts and trims audio in `[trim_in_sec, trim_out_sec]` from `source_mp4` into a lossless
/// 48 kHz 16-bit stereo RIFF `.wav` file for `NVEncC64.exe --audio-source "...:codec=libopus;bitrate=320"`.
pub fn extract_trimmed_wav(
    source_mp4: &Path,
    trim_in_sec: f64,
    trim_out_sec: f64,
    out_wav: &Path,
) -> anyhow::Result<bool> {
    ensure_ffmpeg_init();

    let mut ictx = ffmpeg::format::input(source_mp4)
        .with_context(|| format!("Failed to open {} for audio trim", source_mp4.display()))?;

    let Some(audio_stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
        return Ok(false);
    };
    let audio_stream_idx = audio_stream.index();
    let time_base = audio_stream.time_base();
    let tb_sec = if time_base.denominator() > 0 {
        f64::from(time_base.numerator()) / f64::from(time_base.denominator())
    } else {
        1.0 / 48000.0
    };

    let ctx_dec = ffmpeg::codec::context::Context::from_parameters(audio_stream.parameters())?;
    let mut decoder = ctx_dec.decoder().audio()?;

    if trim_in_sec > 0.001 {
        let target_ts = (trim_in_sec * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        let _ = ictx.seek(target_ts, ..target_ts.saturating_add(1));
    }

    let out_rate = 48000_u32;
    let out_channels = 2_u16;

    let file = File::create(out_wav)
        .with_context(|| format!("Failed to create temp WAV {}", out_wav.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    write_wav_header(&mut writer, out_rate, out_channels, 0)?;

    let mut data_bytes_written: u32 = 0;
    let mut resampler: Option<DirectSwResampler> = None;
    let mut decoded = ffmpeg::util::frame::Audio::empty();
    let mut i16_scratch: Vec<i16> = Vec::new();

    let process_decoded = |dec_frame: &ffmpeg::util::frame::Audio,
                               resampler: &mut Option<DirectSwResampler>,
                               i16_scratch: &mut Vec<i16>,
                               writer: &mut BufWriter<File>,
                               data_bytes: &mut u32|
     -> anyhow::Result<bool> {
        let raw_pts = unsafe {
            let best = (*dec_frame.as_ptr()).best_effort_timestamp;
            if best != ffmpeg::ffi::AV_NOPTS_VALUE {
                best
            } else {
                dec_frame.pts().unwrap_or(0)
            }
        };
        let frame_pts = (raw_pts as f64 * tb_sec).max(0.0);
        let frame_dur = dec_frame.samples() as f64 / f64::from(dec_frame.rate().max(1));
        let frame_end = frame_pts + frame_dur;

        if frame_end <= trim_in_sec {
            return Ok(true);
        }
        if trim_out_sec > 0.0 && frame_pts >= trim_out_sec {
            return Ok(false);
        }

        if resampler.as_ref().is_none_or(|r| !r.matches_frame(dec_frame)) {
            *resampler = Some(DirectSwResampler::new_for_frame(
                dec_frame,
                ffmpeg::ffi::AVSampleFormat::AV_SAMPLE_FMT_S16,
                out_rate,
                out_channels,
            )?);
        }

        let total_frames = resampler
            .as_mut()
            .unwrap()
            .convert_i16(dec_frame, i16_scratch)?;
        if total_frames == 0 {
            return Ok(true);
        }

        let skip_start_frames = if frame_pts < trim_in_sec {
            (((trim_in_sec - frame_pts) * f64::from(out_rate)).round() as usize).min(total_frames)
        } else {
            0
        };
        let keep_end_frames = if trim_out_sec > 0.0 && frame_end > trim_out_sec {
            (((trim_out_sec - frame_pts).max(0.0) * f64::from(out_rate)).round() as usize)
                .min(total_frames)
        } else {
            total_frames
        };

        if keep_end_frames > skip_start_frames {
            let ch = usize::from(out_channels);
            let sample_slice = &i16_scratch[skip_start_frames * ch..keep_end_frames * ch];
            let byte_slice: &[u8] = bytemuck::cast_slice(sample_slice);
            writer.write_all(byte_slice)?;
            *data_bytes = data_bytes.saturating_add(byte_slice.len() as u32);
        }

        Ok(!(trim_out_sec > 0.0 && frame_end >= trim_out_sec))
    };

    'packets: for (stream, packet) in ictx.packets() {
        if stream.index() != audio_stream_idx {
            continue;
        }
        if decoder.send_packet(&packet).is_ok() {
            while decoder.receive_frame(&mut decoded).is_ok() {
                if !process_decoded(
                    &decoded,
                    &mut resampler,
                    &mut i16_scratch,
                    &mut writer,
                    &mut data_bytes_written,
                )? {
                    break 'packets;
                }
            }
        }
    }

    let _ = decoder.send_eof();
    while decoder.receive_frame(&mut decoded).is_ok() {
        if !process_decoded(
            &decoded,
            &mut resampler,
            &mut i16_scratch,
            &mut writer,
            &mut data_bytes_written,
        )? {
            break;
        }
    }

    writer.flush()?;
    let mut inner = writer.into_inner().context("Failed to flush WAV buffer")?;
    inner.seek(SeekFrom::Start(0))?;
    write_wav_header(&mut inner, out_rate, out_channels, data_bytes_written)?;
    inner.flush()?;

    Ok(data_bytes_written > 0)
}

fn write_wav_header<W: Write>(
    w: &mut W,
    sample_rate: u32,
    channels: u16,
    data_bytes: u32,
) -> std::io::Result<()> {
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let riff_size = 36_u32.saturating_add(data_bytes);

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16_u32.to_le_bytes())?;
    w.write_all(&1_u16.to_le_bytes())?;
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&16_u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    #[test]
    fn decodes_canon_style_pcm_mp4_at_48k_and_96k_without_silence() {
        let tmp_mp4 = std::env::temp_dir().join(format!(
            "headroom_canon_pcm_test_{}.mp4",
            std::process::id()
        ));
        let tmp_wav = std::env::temp_dir().join(format!(
            "headroom_canon_trim_test_{}.wav",
            std::process::id()
        ));

        // Generate a 1.0s synthetic MP4 with 440Hz stereo sine wave encoded as PCM (`pcm_s16le` in MP4 / QuickTime `ipcm` style)
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=24:d=1.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.0",
                "-af",
                "pan=stereo|c0=c0|c1=c0",
                "-c:v",
                "mpeg4",
                "-c:a",
                "pcm_s16be",
                tmp_mp4.to_str().unwrap(),
            ])
            .output()
            .expect("run host ffmpeg to synthesize test clip");
        assert!(
            status.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );

        // 1. Test live AudioStreamReader upsampling to 96kHz (verifies UNSPEC channel layout + high DAC rate)
        let mut reader = AudioStreamReader::open(&tmp_mp4, 96000, 2)
            .expect("open audio")
            .expect("has audio stream");
        let mut samples = Vec::new();
        reader.seek_and_prebuffer(0.1, Some(0.8), 0.35, &mut samples);
        assert!(
            samples.len() >= 96000 / 2,
            "Expected substantial prebuffered samples, got {}",
            samples.len()
        );
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
        assert!(
            rms > 0.04,
            "Decoded Canon PCM audio must be audible (non-silent), got RMS={rms}"
        );

        // 2. Test trimmed WAV extractor
        let wrote = extract_trimmed_wav(&tmp_mp4, 0.2, 0.7, &tmp_wav).expect("extract wav");
        assert!(wrote, "WAV extractor must report audio written");
        let wav_len = std::fs::metadata(&tmp_wav).unwrap().len();
        assert!(wav_len > 80_000, "Trimmed 0.5s 48kHz stereo WAV should be ~96KB, got {wav_len}");

        let _ = std::fs::remove_file(&tmp_mp4);
        let _ = std::fs::remove_file(&tmp_wav);
    }
}
