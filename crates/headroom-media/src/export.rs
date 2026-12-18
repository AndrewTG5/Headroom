use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{File, FileTimes};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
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

/// Monotonic identifier assigned to each queued export or measurement job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExportJobId(pub u64);

/// Live status of a specific source clip inside the export queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipQueueStatus {
    InProgress {
        job_id: ExportJobId,
    },
    /// `position` is 1-based among pending non-measure export jobs.
    Queued {
        job_id: ExportJobId,
        position: usize,
    },
}

/// Snapshot of active and pending job counts in the export queue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueCounts {
    pub has_active: bool,
    pub pending_exports: usize,
    pub pending_measures: usize,
}

impl QueueCounts {
    pub fn is_idle(self) -> bool {
        !self.has_active && self.pending_exports == 0 && self.pending_measures == 0
    }

    pub fn pending_total(self) -> usize {
        self.pending_exports + self.pending_measures
    }
}

/// Single item submitted to the sequential Export Queue (or standalone MaxCLL measurement).
#[derive(Debug, Clone)]
pub struct ExportTask {
    pub clip: MediaClipInfo,
    pub edit: ClipEditState,
    pub export_dir: PathBuf,
    pub mastering_display: MasteringDisplayPreset,
    /// When `true`, only measures `MaxCLL`/`MaxFALL` and skips `NVEncC64.exe` encoding.
    pub measure_only: bool,
    /// Hash of grade, trim, mastering display, and export directory captured at enqueue time.
    pub export_signature: u64,
}

#[derive(Debug, Clone)]
pub enum ExportProgressEvent {
    Started {
        job_id: ExportJobId,
        clip_path: PathBuf,
        phase: Cow<'static, str>,
        measure_only: bool,
    },
    Progress {
        job_id: ExportJobId,
        clip_path: PathBuf,
        phase: Cow<'static, str>,
        fraction: f32,
        fps: f32,
    },
    Measured {
        job_id: ExportJobId,
        clip_path: PathBuf,
        measurement: Hdr10Measurement,
    },
    ClipFinished {
        job_id: ExportJobId,
        clip_path: PathBuf,
        output_path: PathBuf,
        measurement: Hdr10Measurement,
        export_signature: u64,
    },
    JobCancelled {
        job_id: ExportJobId,
        clip_path: PathBuf,
        measure_only: bool,
    },
    JobFailed {
        job_id: ExportJobId,
        clip_path: PathBuf,
        measure_only: bool,
        error: String,
    },
    QueueIdle,
}

#[derive(Debug, Clone)]
struct QueuedJob {
    id: ExportJobId,
    task: ExportTask,
}

#[derive(Debug)]
struct ActiveJob {
    id: ExportJobId,
    clip_path: PathBuf,
    measure_only: bool,
    cancel: Arc<AtomicBool>,
}

#[derive(Debug)]
struct QueueShared {
    next_id: u64,
    active: Option<ActiveJob>,
    pending: VecDeque<QueuedJob>,
    shutdown: bool,
}

impl Default for QueueShared {
    fn default() -> Self {
        Self {
            next_id: 1,
            active: None,
            pending: VecDeque::new(),
            shutdown: false,
        }
    }
}

impl QueueShared {
    fn alloc_id(&mut self) -> ExportJobId {
        let id = ExportJobId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Appends export jobs to the back of the queue.
    ///
    /// Re-queuing a clip that is already pending or active cancels the prior job for that clip
    /// and places the fresh snapshot at the back of the queue.
    fn enqueue_exports(&mut self, tasks: Vec<ExportTask>) -> Vec<ExportJobId> {
        let mut ids = Vec::with_capacity(tasks.len());
        for mut task in tasks {
            task.measure_only = false;
            let clip_path = &task.clip.path;
            self.pending
                .retain(|j| j.task.measure_only || &j.task.clip.path != clip_path);
            if let Some(active) = &self.active
                && !active.measure_only
                && &active.clip_path == clip_path
            {
                active.cancel.store(true, Ordering::SeqCst);
            }
            let id = self.alloc_id();
            self.pending.push_back(QueuedJob { id, task });
            ids.push(id);
        }
        ids
    }

    /// Inserts a `measure_only` job ahead of any pending exports (FIFO among pending measures).
    fn enqueue_measure(&mut self, mut task: ExportTask) -> ExportJobId {
        task.measure_only = true;
        let clip_path = &task.clip.path;
        self.pending
            .retain(|j| !j.task.measure_only || &j.task.clip.path != clip_path);
        if let Some(active) = &self.active
            && active.measure_only
            && &active.clip_path == clip_path
        {
            active.cancel.store(true, Ordering::SeqCst);
        }
        let id = self.alloc_id();
        let insert_idx = self
            .pending
            .iter()
            .take_while(|j| j.task.measure_only)
            .count();
        self.pending.insert(insert_idx, QueuedJob { id, task });
        id
    }

    fn cancel_current(&mut self) -> Option<ExportJobId> {
        let active = self.active.as_ref()?;
        active.cancel.store(true, Ordering::SeqCst);
        Some(active.id)
    }

    fn cancel_all(&mut self) -> Vec<(ExportJobId, PathBuf, bool)> {
        if let Some(active) = &self.active {
            active.cancel.store(true, Ordering::SeqCst);
        }
        self.pending
            .drain(..)
            .map(|j| (j.id, j.task.clip.path, j.task.measure_only))
            .collect()
    }

    fn cancel_clip(&mut self, clip_path: &Path) -> Option<ExportJobId> {
        if let Some(pos) = self
            .pending
            .iter()
            .position(|j| !j.task.measure_only && j.task.clip.path == clip_path)
            && let Some(removed) = self.pending.remove(pos)
        {
            return Some(removed.id);
        }
        if let Some(active) = &self.active
            && !active.measure_only
            && active.clip_path == clip_path
        {
            active.cancel.store(true, Ordering::SeqCst);
            return Some(active.id);
        }
        None
    }

    fn pop_next_active(&mut self) -> Option<(QueuedJob, Arc<AtomicBool>)> {
        let job = self.pending.pop_front()?;
        let cancel = Arc::new(AtomicBool::new(false));
        self.active = Some(ActiveJob {
            id: job.id,
            clip_path: job.task.clip.path.clone(),
            measure_only: job.task.measure_only,
            cancel: Arc::clone(&cancel),
        });
        Some((job, cancel))
    }

    fn counts(&self) -> QueueCounts {
        let mut pending_exports = 0usize;
        let mut pending_measures = 0usize;
        for j in &self.pending {
            if j.task.measure_only {
                pending_measures += 1;
            } else {
                pending_exports += 1;
            }
        }
        QueueCounts {
            has_active: self.active.is_some(),
            pending_exports,
            pending_measures,
        }
    }

    fn clip_queue_status(&self, clip_path: &Path) -> Option<ClipQueueStatus> {
        if let Some(active) = &self.active
            && !active.measure_only
            && active.clip_path == clip_path
        {
            return Some(ClipQueueStatus::InProgress { job_id: active.id });
        }
        let mut export_pos = 0usize;
        for j in &self.pending {
            if j.task.measure_only {
                continue;
            }
            export_pos += 1;
            if j.task.clip.path == clip_path {
                return Some(ClipQueueStatus::Queued {
                    job_id: j.id,
                    position: export_pos,
                });
            }
        }
        None
    }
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

fn spawn_decode_ahead(
    path: PathBuf,
    range: TrimRange,
    fps: f64,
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
        })
        .expect("spawn export decode-ahead thread");

    (rx, handle)
}

/// Sequential background worker executing `MaxCLL`/`MaxFALL` GPU scans and `NVEncC64.exe` encodes.
pub struct BatchExportManager {
    shared: Arc<(Mutex<QueueShared>, Condvar)>,
    rx: Receiver<ExportProgressEvent>,
    worker: Option<JoinHandle<()>>,
}

impl BatchExportManager {
    pub fn new() -> Self {
        Self::with_waker(None)
    }

    pub fn with_waker(waker: Option<Waker>) -> Self {
        let shared = Arc::new((Mutex::new(QueueShared::default()), Condvar::new()));
        let worker_shared = Arc::clone(&shared);
        let (evt_tx, rx) = mpsc::channel();
        let emitter = EventEmitter { tx: evt_tx, waker };

        let worker = thread::Builder::new()
            .name("headroom-export-queue".into())
            .spawn(move || export_worker_loop(worker_shared, emitter))
            .expect("spawn export queue worker");

        Self {
            shared,
            rx,
            worker: Some(worker),
        }
    }

    pub fn enqueue_exports(&self, tasks: Vec<ExportTask>) -> Vec<ExportJobId> {
        if tasks.is_empty() {
            return Vec::new();
        }
        let (lock, cvar) = &*self.shared;
        let ids = {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.enqueue_exports(tasks)
        };
        cvar.notify_one();
        ids
    }

    pub fn enqueue_measure(&self, task: ExportTask) -> ExportJobId {
        let (lock, cvar) = &*self.shared;
        let id = {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.enqueue_measure(task)
        };
        cvar.notify_one();
        id
    }

    pub fn cancel_current(&self) -> Option<ExportJobId> {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancel_current()
    }

    pub fn cancel_all(&self) -> Vec<(ExportJobId, PathBuf, bool)> {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancel_all()
    }

    pub fn cancel_clip(&self, clip_path: &Path) -> Option<ExportJobId> {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancel_clip(clip_path)
    }

    pub fn queue_counts(&self) -> QueueCounts {
        let (lock, _) = &*self.shared;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.counts()
    }

    pub fn clip_queue_status(&self, clip_path: &Path) -> Option<ClipQueueStatus> {
        let (lock, _) = &*self.shared;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.clip_queue_status(clip_path)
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
        let (lock, cvar) = &*self.shared;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            guard.cancel_all();
        }
        cvar.notify_all();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

enum TaskOutcome {
    Completed,
    Cancelled,
}

fn finish_active_and_maybe_emit_idle(
    shared: &Arc<(Mutex<QueueShared>, Condvar)>,
    emitter: &EventEmitter,
) {
    let (lock, _) = &**shared;
    let is_idle = {
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.active = None;
        guard.pending.is_empty()
    };
    if is_idle {
        emitter.send(ExportProgressEvent::QueueIdle);
    }
}

fn export_worker_loop(shared: Arc<(Mutex<QueueShared>, Condvar)>, emitter: EventEmitter) {
    let mut gpu_engine: Option<GpuGradingEngine> = None;

    loop {
        let (job, cancel_flag) = {
            let (lock, cvar) = &*shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !guard.shutdown && guard.pending.is_empty() {
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.shutdown {
                return;
            }
            match guard.pop_next_active() {
                Some(next) => next,
                None => continue,
            }
        };

        if gpu_engine.is_none() {
            match pollster::block_on(create_headless_engine()) {
                Ok(eng) => gpu_engine = Some(eng),
                Err(e) => {
                    emitter.send(ExportProgressEvent::JobFailed {
                        job_id: job.id,
                        clip_path: job.task.clip.path.clone(),
                        measure_only: job.task.measure_only,
                        error: format!("Failed to initialize export GPU device: {e:#}"),
                    });
                    finish_active_and_maybe_emit_idle(&shared, &emitter);
                    continue;
                }
            }
        }

        let eng = gpu_engine.as_mut().unwrap();
        match execute_single_task(eng, &job, &emitter, &cancel_flag) {
            Ok(TaskOutcome::Completed) => {}
            Ok(TaskOutcome::Cancelled) => {
                emitter.send(ExportProgressEvent::JobCancelled {
                    job_id: job.id,
                    clip_path: job.task.clip.path.clone(),
                    measure_only: job.task.measure_only,
                });
            }
            Err(err) => {
                if cancel_flag.load(Ordering::SeqCst) {
                    emitter.send(ExportProgressEvent::JobCancelled {
                        job_id: job.id,
                        clip_path: job.task.clip.path.clone(),
                        measure_only: job.task.measure_only,
                    });
                } else {
                    emitter.send(ExportProgressEvent::JobFailed {
                        job_id: job.id,
                        clip_path: job.task.clip.path.clone(),
                        measure_only: job.task.measure_only,
                        error: format!("{err:#}"),
                    });
                }
            }
        }

        finish_active_and_maybe_emit_idle(&shared, &emitter);
    }
}

fn execute_single_task(
    gpu: &mut GpuGradingEngine,
    job: &QueuedJob,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<TaskOutcome> {
    let task = &job.task;
    let job_id = job.id;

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
        Some(cached) if !task.measure_only && cached.state_hash == state_hash => cached,
        _ => {
            let m = measure_clip_hdr10_on_gpu(
                gpu,
                &task.clip,
                &task.edit.grade,
                range,
                state_hash,
                job_id,
                task.measure_only,
                emitter,
                cancel_flag,
            )?;
            emitter.send(ExportProgressEvent::Measured {
                job_id,
                clip_path: task.clip.path.clone(),
                measurement: m,
            });
            m
        }
    };

    if cancel_flag.load(Ordering::SeqCst) {
        return Ok(TaskOutcome::Cancelled);
    }
    if task.measure_only {
        return Ok(TaskOutcome::Completed);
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
            job_id.0
        ));
        emitter.send(ExportProgressEvent::Started {
            job_id,
            clip_path: task.clip.path.clone(),
            phase: Cow::Borrowed("Extracting trimmed PCM audio..."),
            measure_only: false,
        });
        let wav_res = extract_trimmed_wav(&task.clip.path, range.start_sec, range.end_sec, &temp_wav);
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = std::fs::remove_file(&temp_wav);
            return Ok(TaskOutcome::Cancelled);
        }
        if wav_res? {
            temp_wav_cleanup = Some(temp_wav.clone());
            Some(temp_wav)
        } else {
            None
        }
    } else {
        Some(task.clip.path.clone())
    };

    let nvenc_job = NvencExportJob {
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
        run_nvencc_avhw_fast_path(&nvencc_bin, &nvenc_job, job_id, emitter, cancel_flag)
    } else {
        run_nvencc_graded_p010_pipe(
            gpu,
            &nvencc_bin,
            &nvenc_job,
            &task.clip,
            &task.edit.grade,
            range,
            job_id,
            emitter,
            cancel_flag,
        )
    };

    if let Some(wav) = temp_wav_cleanup {
        let _ = std::fs::remove_file(wav);
    }
    if cancel_flag.load(Ordering::SeqCst) {
        let _ = std::fs::remove_file(&out_path);
        return Ok(TaskOutcome::Cancelled);
    }
    encode_res?;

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
        job_id,
        clip_path: task.clip.path.clone(),
        output_path: out_path,
        measurement,
        export_signature: task.export_signature,
    });

    Ok(TaskOutcome::Completed)
}

#[allow(clippy::too_many_arguments)]
fn measure_clip_hdr10_on_gpu(
    gpu: &mut GpuGradingEngine,
    clip: &MediaClipInfo,
    grade: &GradeParams,
    range: TrimRange,
    state_hash: u64,
    job_id: ExportJobId,
    measure_only: bool,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<Hdr10Measurement> {
    let span_sec = range.span_sec();
    let phase: Cow<'static, str> = Cow::Borrowed("Measuring MaxCLL / MaxFALL...");
    emitter.send(ExportProgressEvent::Started {
        job_id,
        clip_path: clip.path.clone(),
        phase: phase.clone(),
        measure_only,
    });

    let est_total = ((span_sec * clip.fps()).round() as u64).max(1);
    let progress_stride = 12_u64;

    let (frame_rx, dec_handle) =
        spawn_decode_ahead(clip.path.clone(), range, clip.fps(), Arc::clone(cancel_flag));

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
                emitter.send(ExportProgressEvent::Progress {
                    job_id,
                    clip_path: clip.path.clone(),
                    phase: phase.clone(),
                    fraction: (count as f32 / est_total as f32).clamp(0.0, 0.99),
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
    })
}

fn run_nvencc_avhw_fast_path(
    nvencc_bin: &Path,
    job: &NvencExportJob,
    job_id: ExportJobId,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = Cow::Borrowed("Encoding AV1 UHQ (NVEncC --avhw)...");
    emitter.send(ExportProgressEvent::Started {
        job_id,
        clip_path: job.source_video.clone(),
        phase: phase.clone(),
        measure_only: false,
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
                    job_id,
                    clip_path: job.source_video.clone(),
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
    job_id: ExportJobId,
    emitter: &EventEmitter,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let args = job.build_nvencc_args();
    let phase = Cow::Borrowed("Grading & Encoding AV1 UHQ...");
    emitter.send(ExportProgressEvent::Started {
        job_id,
        clip_path: job.source_video.clone(),
        phase: phase.clone(),
        measure_only: false,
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
        range,
        clip.fps(),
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
                        job_id,
                        clip_path: job.source_video.clone(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use headroom_core::ResolvedColorProfile;

    fn dummy_task(name: &str, measure_only: bool) -> ExportTask {
        ExportTask {
            clip: MediaClipInfo {
                path: PathBuf::from(format!("/clips/{name}")),
                file_name: name.to_owned(),
                width: 3840,
                height: 2160,
                fps_num: 24,
                fps_den: 1,
                duration_sec: 10.0,
                full_range: false,
                has_audio: true,
                detected_profile: ResolvedColorProfile::HdrPqBt2020,
                global_metadata: Vec::new(),
            },
            edit: ClipEditState::default(),
            export_dir: PathBuf::from("/exports"),
            mastering_display: MasteringDisplayPreset::default(),
            measure_only,
            export_signature: 42,
        }
    }

    #[test]
    fn queue_enqueue_requeue_priority_measure_and_cancels() {
        let mut q = QueueShared::default();
        assert!(q.counts().is_idle());

        // Enqueue A and B while idle, then pop A as active
        let ids = q.enqueue_exports(vec![dummy_task("A.MP4", false), dummy_task("B.MP4", false)]);
        assert_eq!(ids, vec![ExportJobId(1), ExportJobId(2)]);
        let (active_a, cancel_a) = q.pop_next_active().expect("A active");
        assert_eq!(active_a.id, ExportJobId(1));
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/A.MP4")),
            Some(ClipQueueStatus::InProgress {
                job_id: ExportJobId(1)
            })
        );
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/B.MP4")),
            Some(ClipQueueStatus::Queued {
                job_id: ExportJobId(2),
                position: 1
            })
        );

        // Enqueue C dynamically while A is active
        let ids_c = q.enqueue_exports(vec![dummy_task("C.MP4", false)]);
        assert_eq!(ids_c, vec![ExportJobId(3)]);
        assert_eq!(
            q.counts(),
            QueueCounts {
                has_active: true,
                pending_exports: 2,
                pending_measures: 0,
            }
        );

        // Re-queuing pending B moves it to the back with a new job ID
        let ids_b2 = q.enqueue_exports(vec![dummy_task("B.MP4", false)]);
        assert_eq!(ids_b2, vec![ExportJobId(4)]);
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/C.MP4")),
            Some(ClipQueueStatus::Queued {
                job_id: ExportJobId(3),
                position: 1
            })
        );
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/B.MP4")),
            Some(ClipQueueStatus::Queued {
                job_id: ExportJobId(4),
                position: 2
            })
        );

        // Re-queuing active A sets A's cancel flag and appends fresh A at the back
        let ids_a2 = q.enqueue_exports(vec![dummy_task("A.MP4", false)]);
        assert_eq!(ids_a2, vec![ExportJobId(5)]);
        assert!(cancel_a.load(Ordering::SeqCst));
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/A.MP4")),
            Some(ClipQueueStatus::InProgress {
                job_id: ExportJobId(1)
            })
        );

        // Priority measure inserts ahead of pending exports and preserves FIFO among measures
        let m_c = q.enqueue_measure(dummy_task("C.MP4", true));
        let m_b = q.enqueue_measure(dummy_task("B.MP4", true));
        assert_eq!(m_c, ExportJobId(6));
        assert_eq!(m_b, ExportJobId(7));
        // Duplicate measure for C replaces old pending measure
        let m_c2 = q.enqueue_measure(dummy_task("C.MP4", true));
        assert_eq!(m_c2, ExportJobId(8));

        let order: Vec<(u64, bool)> = q
            .pending
            .iter()
            .map(|j| (j.id.0, j.task.measure_only))
            .collect();
        assert_eq!(
            order,
            vec![
                (7, true),  // B measure
                (8, true),  // C measure
                (3, false), // C export
                (4, false), // B export
                (5, false), // A re-queued export
            ]
        );
        // Pending measure does not shift 1-based export position
        assert_eq!(
            q.clip_queue_status(Path::new("/clips/C.MP4")),
            Some(ClipQueueStatus::Queued {
                job_id: ExportJobId(3),
                position: 1
            })
        );

        // cancel_clip removes pending B export without touching B measure or other exports
        assert_eq!(
            q.cancel_clip(Path::new("/clips/B.MP4")),
            Some(ExportJobId(4))
        );
        assert_eq!(q.clip_queue_status(Path::new("/clips/B.MP4")), None);
        assert_eq!(
            q.counts(),
            QueueCounts {
                has_active: true,
                pending_exports: 2,
                pending_measures: 2,
            }
        );

        // Simulate A finishing & popping next active (B measure)
        q.active = None;
        let (next_m, cancel_m) = q.pop_next_active().expect("B measure active");
        assert_eq!(next_m.id, ExportJobId(7));
        assert!(!cancel_m.load(Ordering::SeqCst));

        // cancel_current sets only active cancel flag and keeps pending intact
        assert_eq!(q.cancel_current(), Some(ExportJobId(7)));
        assert!(cancel_m.load(Ordering::SeqCst));
        assert_eq!(q.pending.len(), 3);

        // cancel_all cancels active and drains all pending jobs
        let drained = q.cancel_all();
        assert_eq!(drained.len(), 3);
        assert!(q.pending.is_empty());
    }
}
