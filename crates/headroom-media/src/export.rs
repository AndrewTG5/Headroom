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
use headroom_gpu::{GpuGradingEngine, create_headless_engine};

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
        phase: String,
    },
    Progress {
        clip_path: PathBuf,
        queue_index: usize,
        queue_total: usize,
        phase: String,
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

/// Sequential background worker executing `MaxCLL`/`MaxFALL` GPU scans and `NVEncC64.exe` encodes.
pub struct BatchExportManager {
    tx: Sender<WorkerMsg>,
    rx: Receiver<ExportProgressEvent>,
    cancel_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl BatchExportManager {
    pub fn new() -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (evt_tx, rx) = mpsc::channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel_flag);

        let worker = thread::Builder::new()
            .name("headroom-export-queue".into())
            .spawn(move || export_worker_loop(cmd_rx, evt_tx, cancel_worker))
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
    evt_tx: Sender<ExportProgressEvent>,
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
                                let _ = evt_tx.send(ExportProgressEvent::ClipFailed {
                                    clip_path: first.clip.path.clone(),
                                    error: format!("Failed to initialize export GPU device: {e:#}"),
                                });
                            }
                            let _ = evt_tx.send(ExportProgressEvent::BatchIdle);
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
                    if let Err(err) = execute_single_task(eng, &task, idx, total, &evt_tx, &cancel_flag)
                    {
                        let _ = evt_tx.send(ExportProgressEvent::ClipFailed {
                            clip_path: task.clip.path.clone(),
                            error: format!("{err:#}"),
                        });
                    }
                }
                let _ = evt_tx.send(ExportProgressEvent::BatchIdle);
            }
        }
    }
}

fn execute_single_task(
    gpu: &mut GpuGradingEngine,
    task: &ExportTask,
    queue_index: usize,
    queue_total: usize,
    evt_tx: &Sender<ExportProgressEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    // Load LUT if configured on clip
    if let Some(lut_path) = &task.edit.grade.lut_path {
        let lut = CubeLut::from_file(lut_path)?;
        gpu.set_lut(Some(&lut));
    } else {
        gpu.set_lut(None);
    }

    let trim_in = task.edit.trim_in_sec.unwrap_or(0.0).max(0.0);
    let trim_out = task
        .edit
        .trim_out_sec
        .unwrap_or(task.clip.duration_sec)
        .min(task.clip.duration_sec.max(0.001));
    let has_trim = task.edit.has_trim(task.clip.duration_sec);

    let trim_in_ms = has_trim.then(|| (trim_in * 1000.0).round() as u64);
    let trim_out_ms = has_trim.then(|| (trim_out * 1000.0).round() as u64);
    let state_hash = task
        .edit
        .grade
        .compute_state_hash(task.clip.detected_profile, trim_in_ms, trim_out_ms);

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
                trim_in,
                trim_out,
                has_trim,
                task.fast_sampled_maxcll,
                state_hash,
                queue_index,
                queue_total,
                evt_tx,
                cancel_flag,
            )?;
            let _ = evt_tx.send(ExportProgressEvent::Measured {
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

    let use_avhw_fast_path = !has_trim
        && task
            .edit
            .grade
            .is_identity_for(task.clip.detected_profile);

    // Prepare audio source when taking the raw P010 pipe path
    let mut temp_wav_cleanup: Option<PathBuf> = None;
    let audio_source_path = if use_avhw_fast_path || !task.clip.has_audio {
        None
    } else if has_trim {
        let temp_wav = std::env::temp_dir().join(format!(
            "headroom_trim_{}_{}.wav",
            std::process::id(),
            queue_index
        ));
        let _ = evt_tx.send(ExportProgressEvent::Started {
            clip_path: task.clip.path.clone(),
            queue_index,
            queue_total,
            phase: "Extracting trimmed PCM audio...".into(),
        });
        if extract_trimmed_wav(&task.clip.path, trim_in, trim_out, &temp_wav)? {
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
            evt_tx,
            cancel_flag,
        )
    } else {
        run_nvencc_graded_p010_pipe(
            gpu,
            &nvencc_bin,
            &job,
            &task.clip,
            &task.edit.grade,
            trim_in,
            trim_out,
            has_trim,
            queue_index,
            queue_total,
            evt_tx,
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

    let _ = evt_tx.send(ExportProgressEvent::ClipFinished {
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
    trim_in: f64,
    trim_out: f64,
    has_trim: bool,
    fast_sampled: bool,
    state_hash: u64,
    queue_index: usize,
    queue_total: usize,
    evt_tx: &Sender<ExportProgressEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<Hdr10Measurement> {
    let phase = if fast_sampled {
        "Measuring MaxCLL / MaxFALL (Sampled)...".to_owned()
    } else {
        "Measuring MaxCLL / MaxFALL...".to_owned()
    };
    let _ = evt_tx.send(ExportProgressEvent::Started {
        clip_path: clip.path.clone(),
        queue_index,
        queue_total,
        phase: phase.clone(),
    });

    let mut dec = HardwareVideoDecoder::open(&clip.path)?;
    let start_sec = if has_trim { trim_in } else { 0.0 };
    let end_sec = if has_trim && trim_out > start_sec {
        trim_out
    } else {
        clip.duration_sec.max(0.1)
    };
    let span_sec = (end_sec - start_sec).max(0.01);

    let mut max_cll = 0.0_f32;
    let mut max_fall = 0.0_f32;
    let t0 = Instant::now();

    if fast_sampled && span_sec > 3.0 {
        // Sample ~4 keyframes/frames per second across the clip
        let step_sec = 0.25_f64;
        let total_samples = ((span_sec / step_sec).ceil() as u64).max(1);
        let mut s_idx = 0_u64;
        let mut cur_t = start_sec;
        while cur_t <= end_sec {
            if cancel_flag.load(Ordering::SeqCst) {
                bail!("Cancelled during MaxCLL measurement");
            }
            dec.seek_keyframe_before(cur_t);
            if let Some(frame) = dec.decode_next_video_frame()? {
                gpu.upload_frame(&frame);
                let mut enc = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                gpu.encode_grade_pass(&mut enc, grade, clip.detected_profile, frame.full_range)?;
                gpu.encode_light_level_reduction_only(&mut enc)?;
                gpu.queue.submit([enc.finish()]);
                let (peak, avg) = gpu.read_frame_light_levels()?;
                max_cll = max_cll.max(peak);
                max_fall = max_fall.max(avg);
            }
            s_idx += 1;
            let elapsed = t0.elapsed().as_secs_f32().max(0.001);
            let _ = evt_tx.send(ExportProgressEvent::Progress {
                clip_path: clip.path.clone(),
                queue_index,
                queue_total,
                phase: phase.clone(),
                fraction: (s_idx as f32 / total_samples as f32).clamp(0.0, 1.0),
                fps: s_idx as f32 / elapsed,
            });
            cur_t += step_sec;
        }
    } else {
        if start_sec > 0.005 {
            dec.seek_keyframe_before(start_sec);
        }
        let est_frames = ((span_sec * clip.fps()).round() as u64).max(1);
        let mut count = 0_u64;

        while let Some(frame) = dec.decode_next_video_frame()? {
            if cancel_flag.load(Ordering::SeqCst) {
                bail!("Cancelled during MaxCLL measurement");
            }
            if has_trim && frame.pts_sec + (0.5 / clip.fps().max(1.0)) < start_sec {
                continue;
            }
            if has_trim && frame.pts_sec > end_sec {
                break;
            }

            gpu.upload_frame(&frame);
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu.encode_grade_pass(&mut enc, grade, clip.detected_profile, frame.full_range)?;
            gpu.encode_light_level_reduction_only(&mut enc)?;
            gpu.queue.submit([enc.finish()]);
            let (peak, avg) = gpu.read_frame_light_levels()?;
            max_cll = max_cll.max(peak);
            max_fall = max_fall.max(avg);

            count += 1;
            if count.is_multiple_of(12) {
                let elapsed = t0.elapsed().as_secs_f32().max(0.001);
                let _ = evt_tx.send(ExportProgressEvent::Progress {
                    clip_path: clip.path.clone(),
                    queue_index,
                    queue_total,
                    phase: phase.clone(),
                    fraction: (count as f32 / est_frames as f32).clamp(0.0, 0.99),
                    fps: count as f32 / elapsed,
                });
            }
        }
    }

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
    evt_tx: &Sender<ExportProgressEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = "Encoding AV1 UHQ (NVEncC --avhw)...".to_owned();
    let _ = evt_tx.send(ExportProgressEvent::Started {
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
                let _ = evt_tx.send(ExportProgressEvent::Progress {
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
    trim_in: f64,
    trim_out: f64,
    has_trim: bool,
    queue_index: usize,
    queue_total: usize,
    evt_tx: &Sender<ExportProgressEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = "Grading & Encoding AV1 UHQ...".to_owned();
    let _ = evt_tx.send(ExportProgressEvent::Started {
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
    let stderr_tail = Arc::new( std::sync::Mutex::new(String::new()) );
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

    let pipe_res = (|| -> anyhow::Result<()> {
        let stdin = child.stdin.take().context("Missing NVEncC stdin pipe")?;
        let mut pipe_writer = BufWriter::with_capacity(8 * 1024 * 1024, stdin);

        let mut dec = HardwareVideoDecoder::open(&clip.path)?;
        let start_sec = if has_trim { trim_in } else { 0.0 };
        let end_sec = if has_trim && trim_out > start_sec {
            trim_out
        } else {
            clip.duration_sec.max(0.1)
        };
        let span_sec = (end_sec - start_sec).max(0.01);
        let est_frames = ((span_sec * clip.fps()).round() as u64).max(1);

        if start_sec > 0.005 {
            dec.seek_keyframe_before(start_sec);
        }

        let t0 = Instant::now();
        let mut encoded_frames = 0_usize;

        while let Some(frame) = dec.decode_next_video_frame()? {
            if cancel_flag.load(Ordering::SeqCst) {
                bail!("Export cancelled");
            }
            if has_trim && frame.pts_sec + (0.5 / clip.fps().max(1.0)) < start_sec {
                continue;
            }
            if has_trim && frame.pts_sec > end_sec {
                break;
            }

            gpu.upload_frame(&frame);
            let slot = encoded_frames & 1;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu.encode_grade_pass(&mut enc, grade, clip.detected_profile, frame.full_range)?;
            gpu.encode_pack_p010(&mut enc, slot)?;
            gpu.queue.submit([enc.finish()]);

            gpu.read_packed_p010_into(slot, |bytes| {
                pipe_writer
                    .write_all(bytes)
                    .context("Failed writing P010 frame to NVEncC64.exe stdin")
            })?;

            encoded_frames += 1;
            if encoded_frames.is_multiple_of(6) {
                let elapsed = t0.elapsed().as_secs_f32().max(0.001);
                let _ = evt_tx.send(ExportProgressEvent::Progress {
                    clip_path: job.source_video.clone(),
                    queue_index,
                    queue_total,
                    phase: phase.clone(),
                    fraction: (encoded_frames as f32 / est_frames as f32).clamp(0.0, 0.99),
                    fps: encoded_frames as f32 / elapsed,
                });
            }
        }

        pipe_writer.flush()?;
        drop(pipe_writer); // Close stdin so NVEncC flushes lookahead & muxes output MP4
        Ok(())
    })();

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

/// Copies both `CreationTime` and `LastWriteTime` from `src` onto `dst` (matching the PowerShell script).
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
