use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{File, FileTimes};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, bail};
use headroom_core::{
    ClipEditState, CubeLut, GradeParams, Hdr10Measurement, MasteringDisplayPreset, NvencExportJob,
};
use headroom_gpu::{DecodedYuvFrame, GpuGradingEngine, P010ReadbackTicket, create_headless_engine};

use crate::Waker;
use crate::audio::extract_trimmed_wav;
use crate::decoder::HardwareVideoDecoder;
use crate::probe::MediaClipInfo;

/// Single item submitted to the sequential Batch Export Queue (or standalone MaxCLL measurement).
#[derive(Debug, Clone)]
pub struct ExportTask {
    pub clip: MediaClipInfo,
    pub edit: ClipEditState,
    pub export_dir: PathBuf,
    pub mastering_display: MasteringDisplayPreset,
    pub fast_sampled_maxcll: bool,
    /// When `true`, only measures `MaxCLL`/`MaxFALL` and skips `NVEncC64.exe` encoding.
    pub measure_only: bool,
}

#[derive(Debug, Clone)]
pub enum ExportProgressEvent {
    Started {
        clip_path: PathBuf,
        queue_index: usize,
        queue_total: usize,
        phase: Cow<'static, str>,
    },
    Progress {
        clip_path: PathBuf,
        queue_index: usize,
        queue_total: usize,
        phase: Cow<'static, str>,
        fraction: f32,
        fps: f32,
    },
    Measured {
        clip_path: PathBuf,
        measurement: Hdr10Measurement,
    },
    ClipFinished {
        clip_path: PathBuf,
        output_path: PathBuf,
        measurement: Hdr10Measurement,
    },
    ClipFailed {
        clip_path: PathBuf,
        error: String,
    },
    BatchIdle,
}

enum WorkerMsg {
    EnqueueBatch(Vec<ExportTask>),
    Shutdown,
}

struct EventEmitter {
    tx: Sender<ExportProgressEvent>,
    waker: Option<Waker>,
}

impl EventEmitter {
    fn send(&self, evt: ExportProgressEvent) {
        if self.tx.send(evt).is_ok()
            && let Some(w) = &self.waker
        {
            w();
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TrimRange {
    has_trim: bool,
    start_sec: f64,
    end_sec: f64,
}

impl TrimRange {
    fn resolve(duration_sec: f64, edit: &ClipEditState) -> Self {
        let has_trim = edit.has_trim(duration_sec);
        let trim_in = edit.trim_in_sec.unwrap_or(0.0).max(0.0);
        let trim_out = edit
            .trim_out_sec
            .unwrap_or(duration_sec)
            .min(duration_sec.max(0.001));
        let start_sec = if has_trim { trim_in } else { 0.0 };
        let end_sec = if has_trim && trim_out > start_sec {
            trim_out
        } else {
            duration_sec.max(0.1)
        };
        Self {
            has_trim,
            start_sec,
            end_sec,
        }
    }

    fn span_sec(self) -> f64 {
        (self.end_sec - self.start_sec).max(0.01)
    }
}

enum DecodePlan {
    Sequential { range: TrimRange, fps: f64 },
    Sampled { range: TrimRange, step_sec: f64 },
}

fn spawn_decode_ahead(
    path: PathBuf,
    plan: DecodePlan,
    cancel_flag: Arc<AtomicBool>,
) -> (Receiver<anyhow::Result<DecodedYuvFrame>>, JoinHandle<()>) {
    let (tx, rx) = mpsc::sync_channel(3);
    let handle = thread::Builder::new()
        .name("headroom-export-decode".into())
        .spawn(move || {
            let mut dec = match HardwareVideoDecoder::open(&path) {
                Ok(d) => d,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };

            match plan {
                DecodePlan::Sampled { range, step_sec } => {
                    let mut cur_t = range.start_sec;
                    while cur_t <= range.end_sec {
                        if cancel_flag.load(Ordering::SeqCst) {
                            return;
                        }
                        dec.seek_keyframe_before(cur_t);
                        match dec.decode_next_video_frame() {
                            Ok(Some(frame)) => {
                                if tx.send(Ok(frame)).is_err() {
                                    return;
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        }
                        cur_t += step_sec;
                    }
                }
                DecodePlan::Sequential { range, fps } => {
                    if range.start_sec > 0.005 {
                        dec.seek_keyframe_before(range.start_sec);
                    }
                    let start_tol = 0.5 / fps.max(1.0);
                    loop {
                        if cancel_flag.load(Ordering::SeqCst) {
                            return;
                        }
                        match dec.decode_next_video_frame() {
                            Ok(Some(frame)) => {
                                if range.has_trim && frame.pts_sec + start_tol < range.start_sec {
                                    continue;
                                }
                                if range.has_trim && frame.pts_sec > range.end_sec {
                                    return;
                                }
                                if tx.send(Ok(frame)).is_err() {
                                    return;
                                }
                            }
                            Ok(None) => return,
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        }
                    }
                }
            }
        })
        .expect("spawn export decode-ahead thread");

    (rx, handle)
}

/// Sequential background worker executing `MaxCLL`/`MaxFALL` GPU scans and `NVEncC64.exe` encodes.
pub struct BatchExportManager {
    tx: Sender<WorkerMsg>,
    rx: Receiver<ExportProgressEvent>,
    cancel_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl BatchExportManager {
    pub fn new() -> Self {
        Self::with_waker(None)
    }

    pub fn with_waker(waker: Option<Waker>) -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (evt_tx, rx) = mpsc::channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel_flag);
        let emitter = EventEmitter { tx: evt_tx, waker };

        let worker = thread::Builder::new()
            .name("headroom-export-queue".into())
            .spawn(move || export_worker_loop(cmd_rx, emitter, cancel_worker))
            .expect("spawn export queue worker");

        Self {
            tx,
            rx,
            cancel_flag,
            worker: Some(worker),
        }
    }

    pub fn submit_batch(&self, tasks: Vec<ExportTask>) {
        if tasks.is_empty() {
            return;
        }
        self.cancel_flag.store(false, Ordering::SeqCst);
        let _ = self.tx.send(WorkerMsg::EnqueueBatch(tasks));
    }

    pub fn cancel_active(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn drain_events(&self) -> Vec<ExportProgressEvent> {
        let mut out = Vec::new();
        while let Ok(evt) = self.rx.try_recv() {
            out.push(evt);
        }
        out
    }
}

impl Default for BatchExportManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BatchExportManager {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        let _ = self.tx.send(WorkerMsg::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn export_worker_loop(
    cmd_rx: Receiver<WorkerMsg>,
    emitter: EventEmitter,
    cancel_flag: Arc<AtomicBool>,
) {
    let mut gpu_engine: Option<GpuGradingEngine> = None;

    while let Ok(msg) = cmd_rx.recv() {
        match msg {
            WorkerMsg::Shutdown => return,
            WorkerMsg::EnqueueBatch(tasks) => {
                if gpu_engine.is_none() {
                    match pollster::block_on(create_headless_engine()) {
                        Ok(eng) => gpu_engine = Some(eng),
                        Err(e) => {
                            if let Some(first) = tasks.first() {
                                emitter.send(ExportProgressEvent::ClipFailed {
                                    clip_path: first.clip.path.clone(),
                                    error: format!("Failed to initialize export GPU device: {e:#}"),
                                });
                            }
                            emitter.send(ExportProgressEvent::BatchIdle);
                            continue;
                        }
                    }
                }

                let eng = gpu_engine.as_mut().unwrap();
                let total = tasks.len();
                for (idx, task) in tasks.into_iter().enumerate() {
                    if cancel_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    if let Err(err) =
                        execute_single_task(eng, &task, idx, total, &emitter, &cancel_flag)
                    {
                        emitter.send(ExportProgressEvent::ClipFailed {
                            clip_path: task.clip.path.clone(),
                            error: format!("{err:#}"),
                        });
                    }
                }
                emitter.send(ExportProgressEvent::BatchIdle);
            }
        }
    }
}

fn execute_single_task(
    gpu: &mut GpuGradingEngine,
    task: &ExportTask,
    queue_index: usize,
    queue_total: usize,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    // Load LUT if configured on clip
    if let Some(lut_path) = &task.edit.grade.lut_path {
        let lut = CubeLut::from_file(lut_path)?;
        gpu.set_lut(Some(&lut));
    } else {
        gpu.set_lut(None);
    }

    let range = TrimRange::resolve(task.clip.duration_sec, &task.edit);
    let state_hash = task
        .edit
        .measurement_hash(task.clip.duration_sec, task.clip.detected_profile);

    // Pass 1: Reuse valid cached MaxCLL/MaxFALL if grade + trim match, otherwise measure on GPU
    let measurement = match task.edit.cached_hdr10 {
        Some(cached)
            if !task.measure_only
                && cached.state_hash == state_hash
                && (!cached.sampled || task.fast_sampled_maxcll) =>
        {
            cached
        }
        _ => {
            let m = measure_clip_hdr10_on_gpu(
                gpu,
                &task.clip,
                &task.edit.grade,
                range,
                task.fast_sampled_maxcll,
                state_hash,
                queue_index,
                queue_total,
                emitter,
                cancel_flag,
            )?;
            emitter.send(ExportProgressEvent::Measured {
                clip_path: task.clip.path.clone(),
                measurement: m,
            });
            m
        }
    };

    if task.measure_only || cancel_flag.load(Ordering::SeqCst) {
        return Ok(());
    }

    // Pass 2: Hardware AV1 UHQ + Opus 320k Encode via NVEncC64.exe
    std::fs::create_dir_all(&task.export_dir).with_context(|| {
        format!(
            "Failed to create export directory {}",
            task.export_dir.display()
        )
    })?;
    let out_path = NvencExportJob::output_path_for(&task.export_dir, &task.clip.path);
    let nvencc_bin = resolve_nvencc_path();

    let use_avhw_fast_path = !range.has_trim
        && task
            .edit
            .grade
            .is_identity_for(task.clip.detected_profile);

    // Prepare audio source when taking the raw P010 pipe path
    let mut temp_wav_cleanup: Option<PathBuf> = None;
    let audio_source_path = if use_avhw_fast_path || !task.clip.has_audio {
        None
    } else if range.has_trim {
        let temp_wav = std::env::temp_dir().join(format!(
            "headroom_trim_{}_{}.wav",
            std::process::id(),
            queue_index
        ));
        emitter.send(ExportProgressEvent::Started {
            clip_path: task.clip.path.clone(),
            queue_index,
            queue_total,
            phase: Cow::Borrowed("Extracting trimmed PCM audio..."),
        });
        if extract_trimmed_wav(&task.clip.path, range.start_sec, range.end_sec, &temp_wav)? {
            temp_wav_cleanup = Some(temp_wav.clone());
            Some(temp_wav)
        } else {
            None
        }
    } else {
        Some(task.clip.path.clone())
    };

    let job = NvencExportJob {
        source_video: task.clip.path.clone(),
        output_video: out_path.clone(),
        width: task.clip.width & !1,
        height: task.clip.height & !1,
        fps_num: task.clip.fps_num,
        fps_den: task.clip.fps_den,
        detected_profile: task.clip.detected_profile,
        source_full_range: task.clip.full_range,
        use_avhw_fast_path,
        audio_source_path,
        metadata_tags: task.clip.global_metadata.clone(),
        mastering_display: task.mastering_display,
        hdr10_cll: measurement,
    };

    let encode_res = if use_avhw_fast_path {
        run_nvencc_avhw_fast_path(
            &nvencc_bin,
            &job,
            queue_index,
            queue_total,
            emitter,
            cancel_flag,
        )
    } else {
        run_nvencc_graded_p010_pipe(
            gpu,
            &nvencc_bin,
            &job,
            &task.clip,
            &task.edit.grade,
            range,
            queue_index,
            queue_total,
            emitter,
            cancel_flag,
        )
    };

    if let Some(wav) = temp_wav_cleanup {
        let _ = std::fs::remove_file(wav);
    }
    encode_res?;

    if cancel_flag.load(Ordering::SeqCst) {
        let _ = std::fs::remove_file(&out_path);
        bail!("Export cancelled");
    }

    if !out_path.exists() {
        bail!(
            "NVEncC64.exe exited without producing output file {}",
            out_path.display()
        );
    }

    // Sync CreationTime and LastWriteTime from source MP4 onto exported MP4
    sync_file_timestamps(&task.clip.path, &out_path)
        .context("Failed to sync CreationTime and LastWriteTime onto exported MP4")?;

    emitter.send(ExportProgressEvent::ClipFinished {
        clip_path: task.clip.path.clone(),
        output_path: out_path,
        measurement,
    });

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure_clip_hdr10_on_gpu(
    gpu: &mut GpuGradingEngine,
    clip: &MediaClipInfo,
    grade: &GradeParams,
    range: TrimRange,
    fast_sampled: bool,
    state_hash: u64,
    queue_index: usize,
    queue_total: usize,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<Hdr10Measurement> {
    let span_sec = range.span_sec();
    let use_sampled = fast_sampled && span_sec > 3.0;
    let phase: Cow<'static, str> = if use_sampled {
        Cow::Borrowed("Measuring MaxCLL / MaxFALL (Sampled)...")
    } else {
        Cow::Borrowed("Measuring MaxCLL / MaxFALL...")
    };
    emitter.send(ExportProgressEvent::Started {
        clip_path: clip.path.clone(),
        queue_index,
        queue_total,
        phase: phase.clone(),
    });

    let (plan, est_total, progress_stride) = if use_sampled {
        let step_sec = 0.25_f64;
        let total_samples = ((span_sec / step_sec).ceil() as u64).max(1);
        (
            DecodePlan::Sampled { range, step_sec },
            total_samples,
            1_u64,
        )
    } else {
        let est_frames = ((span_sec * clip.fps()).round() as u64).max(1);
        (
            DecodePlan::Sequential {
                range,
                fps: clip.fps(),
            },
            est_frames,
            12_u64,
        )
    };

    let (frame_rx, dec_handle) =
        spawn_decode_ahead(clip.path.clone(), plan, Arc::clone(cancel_flag));

    // Reset GPU-side running (MaxCLL, MaxFALL) accumulator once before scanning all frames
    let mut reset_enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    gpu.reset_light_level_accumulator(&mut reset_enc);
    gpu.queue.submit([reset_enc.finish()]);

    let t0 = Instant::now();
    let mut count = 0_u64;
    let mut in_flight: VecDeque<wgpu::SubmissionIndex> = VecDeque::with_capacity(8);

    let scan_res = (|| -> anyhow::Result<()> {
        for frame_res in &frame_rx {
            if cancel_flag.load(Ordering::SeqCst) {
                bail!("Cancelled during MaxCLL measurement");
            }
            let frame = frame_res?;

            gpu.upload_frame(&frame);
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu.encode_grade_pass(&mut enc, grade, clip.detected_profile, frame.full_range)?;
            gpu.encode_light_level_accumulate(&mut enc)?;
            let sub = gpu.queue.submit([enc.finish()]);
            in_flight.push_back(sub);

            // Bound GPU queue depth without stalling per frame
            if in_flight.len() >= 8
                && let Some(oldest) = in_flight.pop_front()
            {
                let _ = gpu.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(oldest),
                    timeout: None,
                });
            }

            count += 1;
            if count.is_multiple_of(progress_stride) {
                let elapsed = t0.elapsed().as_secs_f32().max(0.001);
                let max_frac = if use_sampled { 1.0 } else { 0.99 };
                emitter.send(ExportProgressEvent::Progress {
                    clip_path: clip.path.clone(),
                    queue_index,
                    queue_total,
                    phase: phase.clone(),
                    fraction: (count as f32 / est_total as f32).clamp(0.0, max_frac),
                    fps: count as f32 / elapsed,
                });
            }
        }
        Ok(())
    })();

    drop(frame_rx);
    let _ = dec_handle.join();
    scan_res?;

    let (max_cll, max_fall) = gpu.read_accumulated_light_levels()?;
    let cll_u16 = (max_cll.round() as u32).clamp(1, 10000) as u16;
    let fall_u16 = (max_fall.round() as u32).clamp(1, u32::from(cll_u16)) as u16;

    Ok(Hdr10Measurement {
        max_cll: cll_u16,
        max_fall: fall_u16,
        state_hash,
        sampled: fast_sampled,
    })
}

fn run_nvencc_avhw_fast_path(
    nvencc_bin: &Path,
    job: &NvencExportJob,
    queue_index: usize,
    queue_total: usize,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = Cow::Borrowed("Encoding AV1 UHQ (NVEncC --avhw)...");
    emitter.send(ExportProgressEvent::Started {
        clip_path: job.source_video.clone(),
        queue_index,
        queue_total,
        phase: phase.clone(),
    });

    let mut cmd = Command::new(nvencc_bin);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    apply_no_window_flag(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to launch {}", nvencc_bin.display()))?;

    if let Some(stderr) = child.stderr.take() {
        let mut reader = BufReader::new(stderr);
        let mut buf = Vec::with_capacity(256);
        // NVEncC uses `\r` carriage returns for live progress lines
        while let Ok(n) = read_until_cr_or_lf(&mut reader, &mut buf) {
            if n == 0 {
                break;
            }
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("Export cancelled");
            }
            let line = String::from_utf8_lossy(&buf);
            if let Some((pct, fps)) = parse_nvencc_progress(&line) {
                emitter.send(ExportProgressEvent::Progress {
                    clip_path: job.source_video.clone(),
                    queue_index,
                    queue_total,
                    phase: phase.clone(),
                    fraction: (pct / 100.0).clamp(0.0, 0.99),
                    fps,
                });
            }
            buf.clear();
        }
    }

    let status = child.wait()?;
    if !status.success() {
        bail!("NVEncC64.exe exited with status {status}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_nvencc_graded_p010_pipe(
    gpu: &mut GpuGradingEngine,
    nvencc_bin: &Path,
    job: &NvencExportJob,
    clip: &MediaClipInfo,
    grade: &GradeParams,
    range: TrimRange,
    queue_index: usize,
    queue_total: usize,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = Cow::Borrowed("Grading & Encoding AV1 UHQ...");
    emitter.send(ExportProgressEvent::Started {
        clip_path: job.source_video.clone(),
        queue_index,
        queue_total,
        phase: phase.clone(),
    });

    let mut cmd = Command::new(nvencc_bin);
    cmd.args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    apply_no_window_flag(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to launch {}", nvencc_bin.display()))?;

    // Drain stderr in background thread so NVEncC never blocks on stderr pipe buffer
    let stderr_tail = Arc::new(std::sync::Mutex::new(String::new()));
    let stderr_tail_bg = Arc::clone(&stderr_tail);
    let stderr_handle = child.stderr.take().map(|stderr| {
        thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::with_capacity(256);
            while let Ok(n) = read_until_cr_or_lf(&mut reader, &mut buf) {
                if n == 0 {
                    break;
                }
                let s = String::from_utf8_lossy(&buf).trim().to_owned();
                if !s.is_empty()
                    && let Ok(mut tail) = stderr_tail_bg.lock()
                {
                    *tail = s;
                }
                buf.clear();
            }
        })
    });

    let (frame_rx, dec_handle) = spawn_decode_ahead(
        clip.path.clone(),
        DecodePlan::Sequential {
            range,
            fps: clip.fps(),
        },
        Arc::clone(cancel_flag),
    );

    let pipe_res = (|| -> anyhow::Result<()> {
        let stdin = child.stdin.take().context("Missing NVEncC stdin pipe")?;
        let mut pipe_writer = BufWriter::with_capacity(8 * 1024 * 1024, stdin);
        let est_frames = ((range.span_sec() * clip.fps()).round() as u64).max(1);

        let t0 = Instant::now();
        let mut encoded_frames = 0_usize;
        let mut pending: Option<P010ReadbackTicket> = None;

        for (submitted_frames, frame_res) in frame_rx.iter().enumerate() {
            if cancel_flag.load(Ordering::SeqCst) {
                drop(pending);
                bail!("Export cancelled");
            }
            let frame = frame_res?;

            gpu.upload_frame(&frame);
            let slot = submitted_frames & 1;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu.encode_grade_pass(&mut enc, grade, clip.detected_profile, frame.full_range)?;
            gpu.encode_pack_p010(&mut enc, slot)?;
            let sub = gpu.queue.submit([enc.finish()]);
            let next_ticket = gpu.begin_p010_readback(slot, sub)?;

            // Drain previous slot while the GPU grades & packs the current frame in the other slot
            if let Some(prev_ticket) = pending.replace(next_ticket) {
                gpu.finish_p010_readback(prev_ticket, |bytes| {
                    pipe_writer
                        .write_all(bytes)
                        .context("Failed writing P010 frame to NVEncC64.exe stdin")
                })?;
                encoded_frames += 1;
                if encoded_frames.is_multiple_of(6) {
                    let elapsed = t0.elapsed().as_secs_f32().max(0.001);
                    emitter.send(ExportProgressEvent::Progress {
                        clip_path: job.source_video.clone(),
                        queue_index,
                        queue_total,
                        phase: phase.clone(),
                        fraction: (encoded_frames as f32 / est_frames as f32).clamp(0.0, 0.99),
                        fps: encoded_frames as f32 / elapsed,
                    });
                }
            }
        }

        if let Some(last_ticket) = pending.take() {
            gpu.finish_p010_readback(last_ticket, |bytes| {
                pipe_writer
                    .write_all(bytes)
                    .context("Failed writing P010 frame to NVEncC64.exe stdin")
            })?;
        }

        pipe_writer.flush()?;
        drop(pipe_writer); // Close stdin so NVEncC flushes lookahead & muxes output MP4
        Ok(())
    })();

    drop(frame_rx);
    let _ = dec_handle.join();

    if pipe_res.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }
    pipe_res?;

    if !status.success() {
        let last_err = stderr_tail
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();
        bail!("NVEncC64.exe failed ({status}): {last_err}");
    }
    Ok(())
}

pub fn resolve_nvencc_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let bundled = dir.join("NVEncC64.exe");
        if bundled.is_file() {
            return bundled;
        }
    }
    PathBuf::from("NVEncC64.exe")
}

/// Copies both `CreationTime` and `LastWriteTime` from `src` onto `dst`.
pub fn sync_file_timestamps(src: &Path, dst: &Path) -> anyhow::Result<()> {
    let meta = std::fs::metadata(src)
        .with_context(|| format!("Failed to read metadata of {}", src.display()))?;
    #[allow(unused_mut)]
    let mut times = FileTimes::new().set_modified(meta.modified()?);

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::fs::FileTimesExt as _;
        if let Ok(created) = meta.created() {
            times = times.set_created(created);
        }
    }

    File::options()
        .write(true)
        .open(dst)
        .with_context(|| format!("Failed to open {} to sync timestamps", dst.display()))?
        .set_times(times)
        .with_context(|| format!("Failed to set file timestamps on {}", dst.display()))?;
    Ok(())
}

fn apply_no_window_flag(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

fn read_until_cr_or_lf<R: BufRead>(reader: &mut R, out: &mut Vec<u8>) -> std::io::Result<usize> {
    let mut total = 0;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\r' || b == b'\n') {
            out.extend_from_slice(&avail[..pos]);
            reader.consume(pos + 1);
            return Ok(total + pos + 1);
        } else {
            let len = avail.len();
            out.extend_from_slice(avail);
            reader.consume(len);
            total += len;
        }
    }
}

fn parse_nvencc_progress(line: &str) -> Option<(f32, f32)> {
    // Example NVEncC stderr progress: `[34.2%] 512 frames: 185.32 fps, 14230 kb/s, remain 0:00:08`
    let lb = line.find('[')?;
    let rb = line[lb + 1..].find('%')?;
    let pct: f32 = line[lb + 1..lb + 1 + rb].trim().parse().ok()?;
    let fps = line
        .split("fps")
        .next()
        .and_then(|before| before.split_whitespace().last())
        .and_then(|tok| tok.parse::<f32>().ok())
        .unwrap_or(0.0);
    Some((pct, fps))
}
