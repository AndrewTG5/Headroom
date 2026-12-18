use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use headroom_core::{
    ClipEditState, CubeLut, DEFAULT_EXPORT_DIR, GradeParams, Hdr10Measurement,
    MasteringDisplayPreset, PixelLoupeInfo, ResolvedColorProfile,
};
use headroom_gpu::{GpuGradingEngine, ScopeSnapshot};
use headroom_media::{
    BatchExportManager, ClipQueueStatus, ExportJobId, ExportProgressEvent, ExportTask,
    InteractivePlayer, MediaClipInfo, PlayerCommand, QueueCounts, ThumbnailGenerator,
    ThumbnailRequest, Waker, probe_media_clip,
};
use serde::{Deserialize, Serialize};

use crate::companion::CompanionServer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub export_dir: PathBuf,
    pub mastering_display: MasteringDisplayPreset,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            export_dir: PathBuf::from(DEFAULT_EXPORT_DIR),
            mastering_display: MasteringDisplayPreset::default(),
        }
    }
}

impl AppSettings {
    fn config_path() -> Option<PathBuf> {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .map(|p| p.join("Headroom").join("settings.json"))
    }

    pub fn load() -> Self {
        let Some(p) = Self::config_path() else {
            return Self::default();
        };
        std::fs::read_to_string(p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = Self::config_path() {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(json) = serde_json::to_string_pretty(self) {
                let _ = std::fs::write(p, json);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ViewportZoom {
    /// Fits the entire video frame inside the viewport
    #[default]
    Fit,
    /// Physical monitor-pixel zoom factor (`1.0` = 100%, 1 video pixel = 1 physical monitor pixel).
    MonitorScale(f32),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ClipExportState {
    #[default]
    Idle,
    Queued {
        job_id: ExportJobId,
    },
    InProgress {
        job_id: ExportJobId,
    },
    Done {
        output_path: PathBuf,
        export_signature: u64,
    },
    Failed(String),
}

impl ClipExportState {
    pub fn job_id(&self) -> Option<ExportJobId> {
        match *self {
            Self::Queued { job_id } | Self::InProgress { job_id } => Some(job_id),
            Self::Idle | Self::Done { .. } | Self::Failed(_) => None,
        }
    }
}

pub struct ClipEntry {
    pub info: MediaClipInfo,
    pub edit: ClipEditState,
    pub selected: bool,
    pub export_state: ClipExportState,
    pub thumbnail: Option<egui::TextureHandle>,
}

impl ClipEntry {
    /// Hash of all per-clip and global parameters that affect the exported output file.
    pub fn export_signature(&self, settings: &AppSettings) -> u64 {
        let mut h = DefaultHasher::new();
        self.edit
            .measurement_hash(self.info.duration_sec, self.info.detected_profile)
            .hash(&mut h);
        settings.mastering_display.hash(&mut h);
        settings.export_dir.hash(&mut h);
        h.finish()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ActiveExportBanner {
    pub running: bool,
    pub active_job_id: Option<ExportJobId>,
    pub clip_name: String,
    pub phase: Cow<'static, str>,
    pub fraction: f32,
    pub fps: f32,
    pub pending_exports: usize,
    pub pending_measures: usize,
}

pub struct HeadroomState {
    pub settings: AppSettings,
    pub clips: Vec<ClipEntry>,
    pub active_idx: Option<usize>,
    pub clipboard_grade: Option<GradeParams>,

    pub player: InteractivePlayer,
    pub exporter: BatchExportManager,
    pub thumbnails: ThumbnailGenerator,
    pub export_banner: ActiveExportBanner,

    pub playing: bool,
    pub current_pts_sec: f64,
    pub current_frame_full_range: bool,
    pub has_uploaded_frame: bool,
    pub needs_regrade: bool,
    pub grade_generation: u64,
    pub companion: CompanionServer,

    pub loaded_lut_cache: Option<(PathBuf, CubeLut)>,
    pub scopes: ScopeSnapshot,

    // Diagnostic overlays
    pub show_loupe: bool,
    pub hovered_pixel: Option<(u32, u32)>,
    pub probed_pixel_coords: Option<(u32, u32)>,
    pub loupe_info: Option<PixelLoupeInfo>,

    pub show_false_color: bool,
    pub show_shadow_clip: bool,
    pub show_highlight_clip: bool,
    pub show_zebras: bool,
    pub zebra_nits: f32,
    pub bypass_pre_lut: bool,
    pub bypass_lut: bool,
    pub bypass_post_lut: bool,

    // Viewport Zoom & Pan (`1.0` scale = 100% native video pixels on physical monitor pixels)
    pub zoom: ViewportZoom,
    pub effective_monitor_scale: f32,
    pub pan_uv: [f32; 2],

    pub status_message: Option<String>,
}

impl HeadroomState {
    pub fn new(waker: Option<Waker>) -> Self {
        Self {
            settings: AppSettings::load(),
            clips: Vec::new(),
            active_idx: None,
            clipboard_grade: None,
            player: InteractivePlayer::with_waker(waker.clone()),
            exporter: BatchExportManager::with_waker(waker.clone()),
            thumbnails: ThumbnailGenerator::with_waker(2, waker.clone()),
            export_banner: ActiveExportBanner::default(),
            playing: false,
            current_pts_sec: 0.0,
            current_frame_full_range: false,
            has_uploaded_frame: false,
            needs_regrade: false,
            grade_generation: 0,
            companion: CompanionServer::start(waker),
            loaded_lut_cache: None,
            scopes: ScopeSnapshot::default(),
            show_loupe: true,
            hovered_pixel: None,
            probed_pixel_coords: None,
            loupe_info: None,
            show_false_color: false,
            show_shadow_clip: false,
            show_highlight_clip: false,
            show_zebras: false,
            zebra_nits: 1000.0,
            bypass_pre_lut: false,
            bypass_lut: false,
            bypass_post_lut: false,
            zoom: ViewportZoom::Fit,
            effective_monitor_scale: 1.0,
            pan_uv: [0.5, 0.5],
            status_message: None,
        }
    }

    pub fn reset_zoom(&mut self) {
        self.zoom = ViewportZoom::Fit;
        self.pan_uv = [0.5, 0.5];
    }

    pub fn set_zoom_100_pct(&mut self) {
        self.zoom = ViewportZoom::MonitorScale(1.0);
    }

    pub fn active_clip_ceiling_nits(&self) -> f32 {
        let master_max = self.settings.mastering_display.max_luminance_nits();
        if !self.bypass_post_lut
            && let Some(idx) = self.active_idx
            && let Some(roll) = self.clips[idx].edit.grade.peak_rolloff.ceiling_nits()
        {
            return roll;
        }
        master_max
    }

    pub fn active_shadow_crush_nits(&self) -> f32 {
        self.settings.mastering_display.min_luminance_nits().max(0.005)
    }

    pub fn open_path(&mut self, path: &Path, gpu: &mut GpuGradingEngine) {
        if path.is_dir() {
            self.open_folder(path, gpu);
        } else if is_cube_extension(path) {
            self.apply_lut_to_active(Some(path.to_path_buf()), gpu);
        } else if is_video_extension(path) {
            self.load_clip_paths(vec![path.to_path_buf()], gpu);
        }
    }

    pub fn open_folder(&mut self, dir: &Path, gpu: &mut GpuGradingEngine) {
        let mut video_paths = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && is_video_extension(&p) {
                    video_paths.push(p);
                }
            }
        }
        video_paths.sort();
        if video_paths.is_empty() {
            self.status_message = Some(format!("No .MP4/.MOV clips found in {}", dir.display()));
            return;
        }
        self.load_clip_paths(video_paths, gpu);
    }

    pub fn load_clip_paths(&mut self, paths: Vec<PathBuf>, gpu: &mut GpuGradingEngine) {
        let mut loaded = Vec::with_capacity(paths.len());
        let mut thumb_reqs = Vec::with_capacity(paths.len());

        for p in paths {
            match probe_media_clip(&p) {
                Ok(info) => {
                    thumb_reqs.push(ThumbnailRequest {
                        path: info.path.clone(),
                        duration_sec: info.duration_sec,
                        detected_profile: info.detected_profile,
                        full_range: info.full_range,
                    });
                    let export_state = match self.exporter.clip_queue_status(&info.path) {
                        Some(ClipQueueStatus::InProgress { job_id }) => {
                            ClipExportState::InProgress { job_id }
                        }
                        Some(ClipQueueStatus::Queued { job_id, .. }) => {
                            ClipExportState::Queued { job_id }
                        }
                        None => ClipExportState::Idle,
                    };
                    loaded.push(ClipEntry {
                        info,
                        edit: ClipEditState::default(),
                        selected: false,
                        export_state,
                        thumbnail: None,
                    });
                }
                Err(e) => {
                    self.status_message = Some(format!("Skipped {}: {e}", p.display()));
                }
            }
        }

        if loaded.is_empty() {
            return;
        }

        self.clips = loaded;
        self.reset_zoom();
        if thumb_reqs.len() > 1 {
            self.thumbnails.request_batch(thumb_reqs);
        }
        self.select_active_clip(0, gpu);
    }

    pub fn select_active_clip(&mut self, idx: usize, gpu: &mut GpuGradingEngine) {
        if idx >= self.clips.len() {
            return;
        }
        for (i, c) in self.clips.iter_mut().enumerate() {
            if !c.selected {
                c.selected = i == idx;
            }
        }
        self.clips[idx].selected = true;
        self.active_idx = Some(idx);
        self.playing = false;
        self.has_uploaded_frame = false;
        self.probed_pixel_coords = None;
        self.loupe_info = None;

        let entry = &self.clips[idx];
        let lut_path = entry.edit.grade.lut_path.clone();
        let path = entry.info.path.clone();
        let tin = entry.edit.trim_in_sec;
        let tout = entry.edit.trim_out_sec;
        self.current_pts_sec = tin.unwrap_or(0.0);

        self.sync_gpu_lut(lut_path.as_deref(), gpu);
        self.player.send(PlayerCommand::Open {
            path,
            trim_in_sec: tin,
            trim_out_sec: tout,
        });
    }

    pub fn sync_gpu_lut(&mut self, lut_path: Option<&Path>, gpu: &mut GpuGradingEngine) -> bool {
        let Some(p) = lut_path else {
            gpu.set_lut(None);
            self.needs_regrade = true;
            return true;
        };

        if let Some((cached_p, cached_lut)) = &self.loaded_lut_cache
            && cached_p == p
        {
            gpu.set_lut(Some(cached_lut));
            self.needs_regrade = true;
            return true;
        }

        match CubeLut::from_file(p) {
            Ok(lut) => {
                gpu.set_lut(Some(&lut));
                self.loaded_lut_cache = Some((p.to_path_buf(), lut));
                self.needs_regrade = true;
                true
            }
            Err(e) => {
                gpu.set_lut(None);
                self.status_message = Some(format!("Failed to load LUT: {e:#}"));
                false
            }
        }
    }

    pub fn apply_lut_to_active(&mut self, lut_path: Option<PathBuf>, gpu: &mut GpuGradingEngine) {
        let Some(idx) = self.active_idx else {
            return;
        };
        self.clips[idx].edit.grade.lut_path = lut_path.clone();
        let loaded_ok = self.sync_gpu_lut(lut_path.as_deref(), gpu);
        if loaded_ok
            && let Some(path) = lut_path.as_deref()
            && let Some((profile, count)) =
                propagate_lut_to_matching_clog_clips(&mut self.clips, idx, path)
            && count > 0
        {
            let lut_name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            self.status_message = Some(format!(
                "Applied {lut_name} to {count} additional {} clip(s)",
                profile.label()
            ));
        }
    }

    pub fn copy_active_grade(&mut self) {
        if let Some(idx) = self.active_idx {
            self.clipboard_grade = Some(self.clips[idx].edit.grade.clone());
            self.status_message = Some(format!(
                "Copied grade from {}",
                self.clips[idx].info.file_name
            ));
        }
    }

    pub fn paste_grade_to_selected(&mut self, gpu: &mut GpuGradingEngine) {
        let Some(grade) = self.clipboard_grade.clone() else {
            return;
        };
        let mut count = 0usize;
        for i in 0..self.clips.len() {
            if self.clips[i].selected || Some(i) == self.active_idx {
                self.clips[i].edit.grade = grade.clone();
                count += 1;
            }
        }
        if let Some(active) = self.active_idx {
            let lut = self.clips[active].edit.grade.lut_path.clone();
            self.sync_gpu_lut(lut.as_deref(), gpu);
        }
        self.needs_regrade = true;
        self.status_message = Some(format!("Pasted grade to {count} clip(s)"));
    }

    pub fn toggle_play_pause(&mut self) {
        if self.active_idx.is_none() {
            return;
        }
        self.playing = !self.playing;
        self.player.send(PlayerCommand::SetPlaying(self.playing));
    }

    pub fn seek_to(&mut self, pts_sec: f64) {
        if let Some(idx) = self.active_idx {
            let dur = self.clips[idx].info.duration_sec;
            let clamped = pts_sec.clamp(0.0, dur.max(0.0));
            self.current_pts_sec = clamped;
            self.player.send(PlayerCommand::Seek(clamped));
        }
    }

    pub fn step_frame(&mut self, delta: i32) {
        self.playing = false;
        self.player.send(PlayerCommand::StepFrame(delta));
    }

    pub fn set_trim_in(&mut self) {
        if let Some(idx) = self.active_idx {
            let t = self.current_pts_sec;
            self.clips[idx].edit.trim_in_sec = Some(t);
            let tout = self.clips[idx].edit.trim_out_sec;
            self.player.send(PlayerCommand::SetTrim {
                trim_in_sec: Some(t),
                trim_out_sec: tout,
            });
        }
    }

    pub fn set_trim_out(&mut self) {
        if let Some(idx) = self.active_idx {
            let t = self.current_pts_sec;
            self.clips[idx].edit.trim_out_sec = Some(t);
            let tin = self.clips[idx].edit.trim_in_sec;
            self.player.send(PlayerCommand::SetTrim {
                trim_in_sec: tin,
                trim_out_sec: Some(t),
            });
        }
    }

    pub fn clear_trim(&mut self) {
        if let Some(idx) = self.active_idx {
            self.clips[idx].edit.trim_in_sec = None;
            self.clips[idx].edit.trim_out_sec = None;
            self.player.send(PlayerCommand::SetTrim {
                trim_in_sec: None,
                trim_out_sec: None,
            });
        }
    }

    /// Clears `Done` export badges whenever a clip's grade, trim, mastering display, or export
    /// directory changed since that clip was exported.
    pub fn sync_exported_states(&mut self) {
        for clip in &mut self.clips {
            if let ClipExportState::Done {
                export_signature, ..
            } = clip.export_state
                && export_signature != clip.export_signature(&self.settings)
            {
                clip.export_state = ClipExportState::Idle;
            }
        }
    }

    pub fn sync_queue_counts(&mut self) {
        let counts = self.exporter.queue_counts();
        self.export_banner.pending_exports = counts.pending_exports;
        self.export_banner.pending_measures = counts.pending_measures;
        self.export_banner.running = !counts.is_idle();
        if counts.is_idle() {
            self.export_banner.active_job_id = None;
        }
    }

    pub fn enqueue_measure_active(&mut self) {
        let Some(idx) = self.active_idx else {
            return;
        };
        let entry = &self.clips[idx];
        let export_signature = entry.export_signature(&self.settings);
        self.exporter.enqueue_measure(ExportTask {
            clip: entry.info.clone(),
            edit: entry.edit.clone(),
            export_dir: self.settings.export_dir.clone(),
            mastering_display: self.settings.mastering_display,
            measure_only: true,
            export_signature,
        });
        self.sync_queue_counts();
    }

    pub fn enqueue_export_indices(&mut self, indices: Vec<usize>) {
        self.sync_exported_states();
        let mut seen = Vec::with_capacity(indices.len());
        let mut tasks = Vec::with_capacity(indices.len());
        for i in indices {
            if i >= self.clips.len() || seen.contains(&i) {
                continue;
            }
            seen.push(i);
            let entry = &self.clips[i];
            let export_signature = entry.export_signature(&self.settings);
            tasks.push(ExportTask {
                clip: entry.info.clone(),
                edit: entry.edit.clone(),
                export_dir: self.settings.export_dir.clone(),
                mastering_display: self.settings.mastering_display,
                measure_only: false,
                export_signature,
            });
        }
        if !tasks.is_empty() {
            let job_ids = self.exporter.enqueue_exports(tasks);
            for (idx, job_id) in seen.into_iter().zip(job_ids) {
                self.clips[idx].export_state = ClipExportState::Queued { job_id };
            }
            self.sync_queue_counts();
        }
    }

    pub fn unexported_indices(&self) -> Vec<usize> {
        self.clips
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                matches!(
                    c.export_state,
                    ClipExportState::Idle | ClipExportState::Failed(_)
                )
                .then_some(i)
            })
            .collect()
    }

    pub fn cancel_current_export(&mut self) {
        if self.exporter.cancel_current().is_some() {
            self.status_message = Some("Cancelling current export...".to_owned());
        }
        self.sync_queue_counts();
    }

    pub fn cancel_all_exports(&mut self) {
        let removed = self.exporter.cancel_all();
        for (job_id, clip_path, measure_only) in removed {
            if !measure_only
                && let Some(c) = self.clips.iter_mut().find(|c| c.info.path == clip_path)
                && c.export_state.job_id() == Some(job_id)
            {
                c.export_state = ClipExportState::Idle;
            }
        }
        self.status_message = Some("Cancelled all exports".to_owned());
        self.sync_queue_counts();
    }

    pub fn cancel_clip_export(&mut self, idx: usize) {
        let Some(clip_path) = self.clips.get(idx).map(|c| c.info.path.clone()) else {
            return;
        };
        let cancelled = self.exporter.cancel_clip(&clip_path);
        if let Some(clip) = self.clips.get_mut(idx)
            && matches!(
                clip.export_state,
                ClipExportState::Queued { .. } | ClipExportState::InProgress { .. }
            )
        {
            clip.export_state = ClipExportState::Idle;
        }
        if cancelled.is_some() {
            self.status_message = Some(format!(
                "Cancelled export for {}",
                self.clips[idx].info.file_name
            ));
        }
        self.sync_queue_counts();
    }

    pub fn selected_indices(&self) -> Vec<usize> {
        let sel: Vec<usize> = self
            .clips
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.selected.then_some(i))
            .collect();
        if sel.is_empty() {
            self.active_idx.into_iter().collect()
        } else {
            sel
        }
    }

    pub fn current_valid_measurement(&self, idx: usize) -> Option<Hdr10Measurement> {
        let entry = self.clips.get(idx)?;
        let cached = entry.edit.cached_hdr10?;
        let expected_hash = entry
            .edit
            .measurement_hash(entry.info.duration_sec, entry.info.detected_profile);
        (cached.state_hash == expected_hash).then_some(cached)
    }

    /// Polls decoded video frames, background thumbnails, export events, and updates GPU scopes & Loupe.
    pub fn tick(&mut self, egui_ctx: &egui::Context, gpu: &mut GpuGradingEngine) {
        // 0. Drain async filmstrip video thumbnails
        for thumb in self.thumbnails.drain_ready() {
            if let Some(clip) = self.clips.iter_mut().find(|c| c.info.path == thumb.path) {
                let color_image = egui::ColorImage::from_rgba_unmultiplied(
                    [thumb.width as usize, thumb.height as usize],
                    &thumb.rgba8,
                );
                let handle = egui_ctx.load_texture(
                    format!("thumb_{}", clip.info.file_name),
                    color_image,
                    egui::TextureOptions::LINEAR,
                );
                clip.thumbnail = Some(handle);
            }
        }

        // 1. Poll background export/measurement worker
        for evt in self.exporter.drain_events() {
            self.handle_export_event(evt);
        }
        self.sync_queue_counts();
        self.sync_exported_states();

        // 2. Poll live preview decoder
        let (maybe_frame, ended_pts, maybe_err) = self.player.poll_latest();
        if let Some(err) = maybe_err {
            self.status_message = Some(err);
        }
        if let Some(end_t) = ended_pts {
            self.playing = false;
            self.current_pts_sec = end_t;
        }
        if let Some(frame) = maybe_frame {
            self.current_pts_sec = frame.pts_sec;
            self.current_frame_full_range = frame.full_range;
            gpu.upload_frame(&frame);
            self.has_uploaded_frame = true;
            self.needs_regrade = true;
        }

        // 3. Re-run GPU grade + PQ histogram + frame light levels + Loupe probe
        self.regrade_if_needed(gpu);
    }

    pub fn effective_preview_grade(&self, idx: usize) -> GradeParams {
        self.clips[idx].edit.grade.bypassed(
            self.bypass_pre_lut,
            self.bypass_lut,
            self.bypass_post_lut,
        )
    }

    /// Re-evaluates `grade.wgsl`, PQ scopes, and the 1-pixel Cursor Loupe probe whenever a frame,
    /// slider, bypass state, or hovered pixel coordinate changed.
    pub fn regrade_if_needed(&mut self, gpu: &mut GpuGradingEngine) {
        let mut frame_or_grade_updated = false;
        if self.has_uploaded_frame
            && self.needs_regrade
            && let Some(idx) = self.active_idx
        {
            let effective_grade = self.effective_preview_grade(idx);
            let detected = self.clips[idx].info.detected_profile;
            let mut enc = gpu
                .device
                .create_command_encoder(&egui_wgpu::wgpu::CommandEncoderDescriptor::default());
            if gpu
                .encode_grade_pass(
                    &mut enc,
                    &effective_grade,
                    detected,
                    self.current_frame_full_range,
                )
                .is_ok()
            {
                let stride = if self.playing { 4 } else { 2 };
                let _ = gpu.encode_scopes_and_light_levels(&mut enc, stride);
                gpu.queue.submit([enc.finish()]);
                if let Ok(snap) = gpu.read_scope_snapshot() {
                    self.scopes = snap;
                }
                frame_or_grade_updated = true;
                self.grade_generation = self.grade_generation.wrapping_add(1).max(1);
            }
            self.needs_regrade = false;
        }

        if self.show_loupe && self.has_uploaded_frame {
            if let Some((px, py)) = self.hovered_pixel {
                if (frame_or_grade_updated || self.probed_pixel_coords != Some((px, py)))
                    && let Ok(nits) = gpu.probe_graded_pixel_nits(px, py)
                {
                    self.loupe_info = Some(PixelLoupeInfo::from_bt2020_nits(px, py, nits));
                    self.probed_pixel_coords = Some((px, py));
                }
            } else {
                self.loupe_info = None;
                self.probed_pixel_coords = None;
            }
        } else {
            self.loupe_info = None;
            self.probed_pixel_coords = None;
        }
    }

    pub fn handle_export_event(&mut self, evt: ExportProgressEvent) {
        let counts = self.exporter.queue_counts();
        apply_export_progress_event(
            &mut self.clips,
            &self.settings,
            &mut self.export_banner,
            &mut self.status_message,
            counts,
            evt,
        );
    }

    /// Drives the non-blocking GPU -> TCP companion pipeline:
    /// 1. Completes any finished async `RGB10A2` staging readback and hands it to `CompanionServer`.
    /// 2. If a client has an unfulfilled `HRDY` credit and `grade_generation` changed, starts a
    ///    new GPU downscale + PQ pack pass fitted to the client's display resolution.
    pub fn pump_companion(&mut self, ctx: &egui::Context, gpu: &mut GpuGradingEngine) {
        if let Some(packed) = gpu.poll_companion_frame(self.companion.take_recycled_buf()) {
            self.companion.submit_frame(packed);
        }

        if self.has_uploaded_frame
            && !gpu.has_pending_companion_readback()
            && let Some((disp_w, disp_h)) = self.companion.take_frame_request(self.grade_generation)
            && let Err(e) = gpu.start_companion_pack(disp_w, disp_h, self.grade_generation)
        {
            tracing::warn!("Companion pack start failed: {e:#}");
        }

        if gpu.has_pending_companion_readback() {
            ctx.request_repaint();
        }
    }
}

/// Propagates `lut_path` from `active_idx` to all other clips whose resolved profile matches
/// `active_idx`'s C-Log 3 gamut and do not already have a LUT loaded.
fn propagate_lut_to_matching_clog_clips(
    clips: &mut [ClipEntry],
    active_idx: usize,
    lut_path: &Path,
) -> Option<(ResolvedColorProfile, usize)> {
    let active = clips.get(active_idx)?;
    let active_profile = active
        .edit
        .grade
        .input_profile
        .resolve(active.info.detected_profile);
    if !active_profile.is_clog3() {
        return None;
    }

    let mut count = 0usize;
    for (i, clip) in clips.iter_mut().enumerate() {
        if i == active_idx {
            continue;
        }
        let resolved = clip
            .edit
            .grade
            .input_profile
            .resolve(clip.info.detected_profile);
        if resolved == active_profile && clip.edit.grade.lut_path.is_none() {
            clip.edit.grade.lut_path = Some(lut_path.to_path_buf());
            count += 1;
        }
    }
    Some((active_profile, count))
}

fn apply_export_progress_event(
    clips: &mut [ClipEntry],
    settings: &AppSettings,
    export_banner: &mut ActiveExportBanner,
    status_message: &mut Option<String>,
    counts: QueueCounts,
    evt: ExportProgressEvent,
) {
    match evt {
        ExportProgressEvent::Started {
            job_id,
            clip_path,
            phase,
            measure_only,
        } => {
            *export_banner = ActiveExportBanner {
                running: true,
                active_job_id: Some(job_id),
                clip_name: clip_path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                phase,
                fraction: 0.0,
                fps: 0.0,
                pending_exports: counts.pending_exports,
                pending_measures: counts.pending_measures,
            };
            if !measure_only
                && let Some(c) = clips.iter_mut().find(|c| c.info.path == clip_path)
                && (c.export_state.job_id().is_none() || c.export_state.job_id() == Some(job_id))
            {
                c.export_state = ClipExportState::InProgress { job_id };
            }
        }
        ExportProgressEvent::Progress {
            job_id,
            phase,
            fraction,
            fps,
            ..
        } => {
            if export_banner.active_job_id == Some(job_id) {
                export_banner.running = true;
                export_banner.phase = phase;
                export_banner.fraction = fraction;
                export_banner.fps = fps;
                export_banner.pending_exports = counts.pending_exports;
                export_banner.pending_measures = counts.pending_measures;
            }
        }
        ExportProgressEvent::Measured {
            clip_path,
            measurement,
            ..
        } => {
            if let Some(c) = clips.iter_mut().find(|c| c.info.path == clip_path) {
                c.edit.cached_hdr10 = Some(measurement);
                *status_message = Some(format!(
                    "{}: MaxCLL {} nits, MaxFALL {} nits",
                    c.info.file_name, measurement.max_cll, measurement.max_fall
                ));
            }
        }
        ExportProgressEvent::ClipFinished {
            job_id,
            clip_path,
            output_path,
            measurement,
            export_signature,
        } => {
            if let Some(c) = clips.iter_mut().find(|c| c.info.path == clip_path) {
                c.edit.cached_hdr10 = Some(measurement);
                if c.export_state.job_id() == Some(job_id) {
                    if c.export_signature(settings) == export_signature {
                        c.export_state = ClipExportState::Done {
                            output_path: output_path.clone(),
                            export_signature,
                        };
                    } else {
                        c.export_state = ClipExportState::Idle;
                    }
                }
            }
            *status_message = Some(format!(
                "Exported {} (MaxCLL {}, MaxFALL {})",
                output_path.display(),
                measurement.max_cll,
                measurement.max_fall
            ));
        }
        ExportProgressEvent::JobCancelled {
            job_id,
            clip_path,
            measure_only,
        } => {
            if !measure_only
                && let Some(c) = clips.iter_mut().find(|c| c.info.path == clip_path)
                && c.export_state.job_id() == Some(job_id)
            {
                c.export_state = ClipExportState::Idle;
            }
            if export_banner.active_job_id == Some(job_id) {
                export_banner.active_job_id = None;
            }
        }
        ExportProgressEvent::JobFailed {
            job_id,
            clip_path,
            measure_only,
            error,
        } => {
            if !measure_only
                && let Some(c) = clips.iter_mut().find(|c| c.info.path == clip_path)
                && c.export_state.job_id() == Some(job_id)
            {
                c.export_state = ClipExportState::Failed(error.clone());
            }
            *status_message = Some(format!("Export failed: {error}"));
        }
        ExportProgressEvent::QueueIdle => {
            if counts.is_idle() {
                export_banner.running = false;
                export_banner.active_job_id = None;
                export_banner.pending_exports = 0;
                export_banner.pending_measures = 0;
            }
        }
    }
}

fn is_video_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4" | "mov" | "mkv" | "mxf" | "m4v"
            )
        })
}

fn is_cube_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cube"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use headroom_core::InputColorProfile;

    fn dummy_clip(name: &str) -> ClipEntry {
        ClipEntry {
            info: MediaClipInfo {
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
            selected: false,
            export_state: ClipExportState::Idle,
            thumbnail: None,
        }
    }

    #[test]
    fn legacy_settings_with_fast_sampled_maxcll_deserializes() {
        let json = r#"{
            "export_dir": "D:\\Exports",
            "mastering_display": "Rec2020D65_4000_0001",
            "fast_sampled_maxcll": true
        }"#;
        let loaded: AppSettings = serde_json::from_str(json).expect("legacy settings parse");
        assert_eq!(loaded.export_dir, PathBuf::from(r"D:\Exports"));
        let reserialized = serde_json::to_string(&loaded).expect("settings serialize");
        assert!(!reserialized.contains("fast_sampled_maxcll"));
    }

    #[test]
    fn export_events_transition_queued_in_progress_done_cancel_and_fail() {
        let settings = AppSettings::default();
        let mut clips = vec![
            dummy_clip("A.MP4"),
            dummy_clip("B.MP4"),
            dummy_clip("C.MP4"),
        ];
        let sig_a = clips[0].export_signature(&settings);
        let path_a = clips[0].info.path.clone();
        let path_b = clips[1].info.path.clone();
        let path_c = clips[2].info.path.clone();
        let job_a = ExportJobId(1);
        let job_b = ExportJobId(2);
        let job_c = ExportJobId(3);
        clips[0].export_state = ClipExportState::Queued { job_id: job_a };
        clips[1].export_state = ClipExportState::Queued { job_id: job_b };
        clips[2].export_state = ClipExportState::Queued { job_id: job_c };
        let mut banner = ActiveExportBanner::default();
        let mut status = None;
        let busy_counts = QueueCounts {
            has_active: true,
            pending_exports: 2,
            pending_measures: 0,
        };

        // Clip A starts export -> InProgress
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::Started {
                job_id: job_a,
                clip_path: path_a.clone(),
                phase: Cow::Borrowed("Measuring MaxCLL / MaxFALL..."),
                measure_only: false,
            },
        );
        assert_eq!(
            clips[0].export_state,
            ClipExportState::InProgress { job_id: job_a }
        );
        assert_eq!(
            clips[1].export_state,
            ClipExportState::Queued { job_id: job_b }
        );
        assert_eq!(
            clips[2].export_state,
            ClipExportState::Queued { job_id: job_c }
        );
        assert!(banner.running);

        // Clip A finishes -> Done
        let out_a = PathBuf::from("/exports/A.MP4");
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::ClipFinished {
                job_id: job_a,
                clip_path: path_a,
                output_path: out_a.clone(),
                measurement: Hdr10Measurement {
                    max_cll: 900,
                    max_fall: 200,
                    state_hash: 1,
                },
                export_signature: sig_a,
            },
        );
        assert_eq!(
            clips[0].export_state,
            ClipExportState::Done {
                output_path: out_a.clone(),
                export_signature: sig_a,
            }
        );

        // Clip B starts -> InProgress, then explicitly cancelled -> Idle
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::Started {
                job_id: job_b,
                clip_path: path_b.clone(),
                phase: Cow::Borrowed("Grading & Encoding AV1 UHQ..."),
                measure_only: false,
            },
        );
        assert_eq!(
            clips[1].export_state,
            ClipExportState::InProgress { job_id: job_b }
        );

        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::JobCancelled {
                job_id: job_b,
                clip_path: path_b,
                measure_only: false,
            },
        );
        assert_eq!(clips[1].export_state, ClipExportState::Idle);

        // Clip C starts -> InProgress, then fails on genuine error -> Failed
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::Started {
                job_id: job_c,
                clip_path: path_c.clone(),
                phase: Cow::Borrowed("Grading & Encoding AV1 UHQ..."),
                measure_only: false,
            },
        );
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            QueueCounts::default(),
            ExportProgressEvent::JobFailed {
                job_id: job_c,
                clip_path: path_c,
                measure_only: false,
                error: "NVEncC64.exe exited with status 1".to_owned(),
            },
        );
        assert_eq!(
            clips[2].export_state,
            ClipExportState::Failed("NVEncC64.exe exited with status 1".to_owned())
        );

        // QueueIdle clears banner only when counts are idle
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            busy_counts,
            ExportProgressEvent::QueueIdle,
        );
        assert!(banner.running);

        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            QueueCounts::default(),
            ExportProgressEvent::QueueIdle,
        );
        assert!(!banner.running);
        assert_eq!(
            clips[0].export_state,
            ClipExportState::Done {
                output_path: out_a,
                export_signature: sig_a,
            }
        );
        assert_eq!(clips[1].export_state, ClipExportState::Idle);
        assert_eq!(
            clips[2].export_state,
            ClipExportState::Failed("NVEncC64.exe exited with status 1".to_owned())
        );
    }

    #[test]
    fn requeue_ignores_stale_job_events_and_mid_export_edits_prevent_done() {
        let settings = AppSettings::default();
        let mut clips = vec![dummy_clip("A.MP4")];
        let sig_old = clips[0].export_signature(&settings);
        let path_a = clips[0].info.path.clone();
        let old_job = ExportJobId(1);
        let new_job = ExportJobId(2);
        let mut banner = ActiveExportBanner::default();
        let mut status = None;

        // Clip A was re-queued with job 2 while stale job 1 was still winding down
        clips[0].export_state = ClipExportState::Queued { job_id: new_job };

        // Stale JobCancelled and ClipFinished for job 1 must NOT overwrite Queued { job_id: 2 }
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            QueueCounts::default(),
            ExportProgressEvent::JobCancelled {
                job_id: old_job,
                clip_path: path_a.clone(),
                measure_only: false,
            },
        );
        assert_eq!(
            clips[0].export_state,
            ClipExportState::Queued { job_id: new_job }
        );

        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            QueueCounts::default(),
            ExportProgressEvent::ClipFinished {
                job_id: old_job,
                clip_path: path_a.clone(),
                output_path: PathBuf::from("/exports/A.MP4"),
                measurement: Hdr10Measurement {
                    max_cll: 800,
                    max_fall: 150,
                    state_hash: 1,
                },
                export_signature: sig_old,
            },
        );
        assert_eq!(
            clips[0].export_state,
            ClipExportState::Queued { job_id: new_job }
        );

        // Now clip is edited while job 2 runs; when job 2 finishes with old signature, it resets to Idle
        clips[0].export_state = ClipExportState::InProgress { job_id: new_job };
        clips[0].edit.grade.exposure_ev = 0.5;
        apply_export_progress_event(
            &mut clips,
            &settings,
            &mut banner,
            &mut status,
            QueueCounts::default(),
            ExportProgressEvent::ClipFinished {
                job_id: new_job,
                clip_path: path_a,
                output_path: PathBuf::from("/exports/A.MP4"),
                measurement: Hdr10Measurement {
                    max_cll: 800,
                    max_fall: 150,
                    state_hash: 1,
                },
                export_signature: sig_old,
            },
        );
        assert_eq!(clips[0].export_state, ClipExportState::Idle);
    }

    #[test]
    fn sync_exported_states_clears_done_on_grade_trim_display_or_dir_change() {
        let mut state = HeadroomState::new(None);
        state.clips = vec![
            dummy_clip("A.MP4"),
            dummy_clip("B.MP4"),
            dummy_clip("C.MP4"),
            dummy_clip("D.MP4"),
        ];

        for clip in &mut state.clips {
            let sig = clip.export_signature(&state.settings);
            clip.export_state = ClipExportState::Done {
                output_path: PathBuf::from(format!("/exports/{}", clip.info.file_name)),
                export_signature: sig,
            };
        }

        // Unchanged clip stays Done
        state.sync_exported_states();
        assert!(matches!(
            state.clips[0].export_state,
            ClipExportState::Done { .. }
        ));

        // Grade edit clears only clip 0
        state.clips[0].edit.grade.contrast = 12.0;
        // Trim edit clears only clip 1
        state.clips[1].edit.trim_in_sec = Some(1.5);
        state.sync_exported_states();
        assert_eq!(state.clips[0].export_state, ClipExportState::Idle);
        assert_eq!(state.clips[1].export_state, ClipExportState::Idle);
        assert!(matches!(
            state.clips[2].export_state,
            ClipExportState::Done { .. }
        ));

        // Changing Mastering Display clears remaining Done clips
        state.settings.mastering_display = MasteringDisplayPreset::Rec2020D65_1000_0001;
        state.sync_exported_states();
        assert_eq!(state.clips[2].export_state, ClipExportState::Idle);
        assert_eq!(state.clips[3].export_state, ClipExportState::Idle);

        // Re-mark clip 3 Done, then change export_dir -> clears Done
        let sig3 = state.clips[3].export_signature(&state.settings);
        state.clips[3].export_state = ClipExportState::Done {
            output_path: PathBuf::from("/exports/D.MP4"),
            export_signature: sig3,
        };
        state.settings.export_dir = PathBuf::from("/other_exports");
        state.sync_exported_states();
        assert_eq!(state.clips[3].export_state, ClipExportState::Idle);
    }

    #[test]
    fn unexported_indices_filters_done_queued_and_in_progress() {
        let mut state = HeadroomState::new(None);
        state.clips = vec![
            dummy_clip("idle.MP4"),
            dummy_clip("queued.MP4"),
            dummy_clip("in_progress.MP4"),
            dummy_clip("done.MP4"),
            dummy_clip("failed.MP4"),
        ];
        state.clips[1].export_state = ClipExportState::Queued {
            job_id: ExportJobId(1),
        };
        state.clips[2].export_state = ClipExportState::InProgress {
            job_id: ExportJobId(2),
        };
        let sig3 = state.clips[3].export_signature(&state.settings);
        state.clips[3].export_state = ClipExportState::Done {
            output_path: PathBuf::from("/exports/done.MP4"),
            export_signature: sig3,
        };
        state.clips[4].export_state = ClipExportState::Failed("err".to_owned());

        assert_eq!(state.unexported_indices(), vec![0, 4]);
    }

    #[test]
    fn measure_only_does_not_overwrite_export_state() {
        let settings = AppSettings::default();
        let out_a = PathBuf::from("/exports/A.MP4");
        let mut clips = vec![
            dummy_clip("A.MP4"),
            dummy_clip("B.MP4"),
            dummy_clip("C.MP4"),
        ];
        let sig_a = clips[0].export_signature(&settings);
        clips[0].export_state = ClipExportState::Done {
            output_path: out_a.clone(),
            export_signature: sig_a,
        };
        clips[2].export_state = ClipExportState::Queued {
            job_id: ExportJobId(5),
        };
        let paths = [
            clips[0].info.path.clone(),
            clips[1].info.path.clone(),
            clips[2].info.path.clone(),
        ];
        let mut banner = ActiveExportBanner::default();
        let mut status = None;

        for (i, clip_path) in paths.into_iter().enumerate() {
            apply_export_progress_event(
                &mut clips,
                &settings,
                &mut banner,
                &mut status,
                QueueCounts::default(),
                ExportProgressEvent::Started {
                    job_id: ExportJobId(10 + i as u64),
                    clip_path,
                    phase: Cow::Borrowed("Measuring MaxCLL / MaxFALL..."),
                    measure_only: true,
                },
            );
        }
        assert_eq!(
            clips[0].export_state,
            ClipExportState::Done {
                output_path: out_a,
                export_signature: sig_a,
            }
        );
        assert_eq!(clips[1].export_state, ClipExportState::Idle);
        assert_eq!(
            clips[2].export_state,
            ClipExportState::Queued {
                job_id: ExportJobId(5)
            }
        );
    }

    fn dummy_clip_with_profile(name: &str, profile: ResolvedColorProfile) -> ClipEntry {
        let mut clip = dummy_clip(name);
        clip.info.detected_profile = profile;
        clip
    }

    #[test]
    fn propagate_lut_matches_exact_clog3_gamut_and_skips_existing_luts() {
        let lut_a = PathBuf::from("/luts/clog3_cinema.cube");
        let existing_lut = PathBuf::from("/luts/custom.cube");

        let mut clips = vec![
            // 0: active C-Log 3 Cinema Gamut
            dummy_clip_with_profile("active.mp4", ResolvedColorProfile::CLog3CinemaGamut),
            // 1: another un-LUT'd C-Log 3 Cinema Gamut with prior WB/exposure edits
            dummy_clip_with_profile("same_gamut.mp4", ResolvedColorProfile::CLog3CinemaGamut),
            // 2: HDR PQ detected, overridden to C-Log 3 Cinema Gamut -> should match!
            dummy_clip_with_profile("overridden_to_cinema.mp4", ResolvedColorProfile::HdrPqBt2020),
            // 3: C-Log 3 Cinema Gamut that already has a LUT -> must NOT be overwritten
            dummy_clip_with_profile("already_lutd.mp4", ResolvedColorProfile::CLog3CinemaGamut),
            // 4: C-Log 3 BT.2020 -> different gamut, must NOT receive Cinema Gamut LUT
            dummy_clip_with_profile("bt2020.mp4", ResolvedColorProfile::CLog3Bt2020),
            // 5: C-Log 3 BT.709 -> different gamut, must NOT receive Cinema Gamut LUT
            dummy_clip_with_profile("bt709.mp4", ResolvedColorProfile::CLog3Bt709),
            // 6: HDR PQ -> must NOT receive LUT
            dummy_clip_with_profile("hdr_pq.mp4", ResolvedColorProfile::HdrPqBt2020),
        ];

        clips[0].edit.grade.lut_path = Some(lut_a.clone());
        clips[1].edit.grade.exposure_ev = 0.75;
        clips[1].edit.grade.lut_strength = 0.85;
        clips[2].edit.grade.input_profile = InputColorProfile::CLog3CinemaGamut;
        clips[3].edit.grade.lut_path = Some(existing_lut.clone());

        let result = propagate_lut_to_matching_clog_clips(&mut clips, 0, &lut_a);
        assert_eq!(result, Some((ResolvedColorProfile::CLog3CinemaGamut, 2)));

        assert_eq!(clips[1].edit.grade.lut_path, Some(lut_a.clone()));
        assert_eq!(clips[1].edit.grade.exposure_ev, 0.75);
        assert_eq!(clips[1].edit.grade.lut_strength, 0.85);
        assert_eq!(clips[2].edit.grade.lut_path, Some(lut_a));
        assert_eq!(clips[3].edit.grade.lut_path, Some(existing_lut));
        assert_eq!(clips[4].edit.grade.lut_path, None);
        assert_eq!(clips[5].edit.grade.lut_path, None);
        assert_eq!(clips[6].edit.grade.lut_path, None);
    }

    #[test]
    fn propagate_lut_does_not_run_when_active_resolves_to_hdr_pq() {
        let lut = PathBuf::from("/luts/creative.cube");
        let mut clips = vec![
            dummy_clip_with_profile("active_overridden.mp4", ResolvedColorProfile::CLog3CinemaGamut),
            dummy_clip_with_profile("other_cinema.mp4", ResolvedColorProfile::CLog3CinemaGamut),
            dummy_clip_with_profile("other_pq.mp4", ResolvedColorProfile::HdrPqBt2020),
        ];
        // Active clip's detected profile was C-Log 3, but user overrode it to HDR PQ
        clips[0].edit.grade.input_profile = InputColorProfile::HdrPqBt2020;
        clips[0].edit.grade.lut_path = Some(lut.clone());

        let result = propagate_lut_to_matching_clog_clips(&mut clips, 0, &lut);
        assert_eq!(result, None);
        assert_eq!(clips[1].edit.grade.lut_path, None);
        assert_eq!(clips[2].edit.grade.lut_path, None);
    }

    #[test]
    fn propagate_lut_does_not_overwrite_previously_propagated_clips_on_second_lut() {
        let lut_v1 = PathBuf::from("/luts/v1.cube");
        let lut_v2 = PathBuf::from("/luts/v2.cube");
        let mut clips = vec![
            dummy_clip_with_profile("clip1.mp4", ResolvedColorProfile::CLog3Bt2020),
            dummy_clip_with_profile("clip2.mp4", ResolvedColorProfile::CLog3Bt2020),
        ];

        // First LUT propagates to clip2
        clips[0].edit.grade.lut_path = Some(lut_v1.clone());
        assert_eq!(
            propagate_lut_to_matching_clog_clips(&mut clips, 0, &lut_v1),
            Some((ResolvedColorProfile::CLog3Bt2020, 1))
        );
        assert_eq!(clips[1].edit.grade.lut_path, Some(lut_v1.clone()));

        // Second LUT on clip1 does NOT overwrite clip2 because clip2 already has a LUT loaded
        clips[0].edit.grade.lut_path = Some(lut_v2.clone());
        assert_eq!(
            propagate_lut_to_matching_clog_clips(&mut clips, 0, &lut_v2),
            Some((ResolvedColorProfile::CLog3Bt2020, 0))
        );
        assert_eq!(clips[1].edit.grade.lut_path, Some(lut_v1));
    }
}
