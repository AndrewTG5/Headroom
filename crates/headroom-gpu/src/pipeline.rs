use std::borrow::Cow;
use std::sync::mpsc;

use anyhow::{Context, bail};
use bytemuck::{Pod, Zeroable};
use headroom_core::{
    CubeLut, GradeParams, ResolvedColorProfile, bt2020_to_scrgb_matrix, mat3_to_wgsl_cols,
    white_balance_matrix,
};
use wgpu::util::DeviceExt as _;

use crate::frame::{DecodedYuvFrame, ScopeSnapshot, YuvPixelFormat};

const GRADE_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/grade.wgsl"),
);
const HIST_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/histogram.wgsl"),
);
const REDUCE_WGSL: &str = include_str!("shaders/maxcll_reduce.wgsl");
const PACK_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/pack_p010.wgsl"),
);
const COMPANION_PACK_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/pack_companion.wgsl"),
);
const PRESENT_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/present.wgsl"),
);
const PROBE_WGSL: &str = include_str!("shaders/probe_pixel.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GradeUniformsGpu {
    width: u32,
    height: u32,
    pix_fmt: u32,
    full_range: u32,

    resolved_profile: u32,
    has_lut: u32,
    lut_size: u32,
    lut_strength: f32,

    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],

    wb_col0: [f32; 4],
    wb_col1: [f32; 4],
    wb_col2: [f32; 4],

    exposure_ev: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,

    blacks: f32,
    vibrance: f32,
    saturation: f32,
    peak_rolloff_nits: f32,

    tonal_zones_active: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HistParamsGpu {
    width: u32,
    height: u32,
    stride: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ReduceParamsGpu {
    width: u32,
    height: u32,
    num_workgroups: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PackParamsGpu {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CompanionPackParamsGpu {
    out_w: u32,
    out_h: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Packed 32-bit `RGB10A2` (BT.2020 ST.2084 PQ) frame ready to stream to the Android companion app.
#[derive(Debug)]
pub struct CompanionPackedFrame {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub rgba10a2_bytes: Vec<u8>,
}

/// Computes aspect-ratio-preserving target dimensions that fit `(src_w, src_h)` inside
/// `(disp_w, disp_h)` without upscaling beyond the source video resolution.
pub fn compute_companion_fit_dims(src_w: u32, src_h: u32, disp_w: u32, disp_h: u32) -> (u32, u32) {
    let sw = src_w.max(1) as f64;
    let sh = src_h.max(1) as f64;
    let dw = disp_w.max(1) as f64;
    let dh = disp_h.max(1) as f64;
    let scale = (dw / sw).min(dh / sh).min(1.0);
    let out_w = ((sw * scale).round() as u32).clamp(1, disp_w.max(1));
    let out_h = ((sh * scale).round() as u32).clamp(1, disp_h.max(1));
    (out_w, out_h)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeParamsGpu {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PresentUniformsGpu {
    bt2020_to_scrgb_col0: [f32; 4],
    bt2020_to_scrgb_col1: [f32; 4],
    bt2020_to_scrgb_col2: [f32; 4],
    ndc_rect: [f32; 4],
    uv_rect: [f32; 4],
    sdr_white_scale: f32,
    show_zebras: u32,
    zebra_nits: f32,
    frame_index: u32,
    show_false_color: u32,
    show_shadow_clip: u32,
    show_highlight_clip: u32,
    nearest_filter: u32,
    clip_ceiling_nits: f32,
    shadow_crush_nits: f32,
    tex_width: u32,
    tex_height: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct PresentViewOptions {
    pub ndc_video_rect: [f32; 4],
    pub uv_video_rect: [f32; 4],
    pub sdr_white_scale: f32,
    pub show_zebras: bool,
    pub zebra_nits: f32,
    pub show_false_color: bool,
    pub show_shadow_clip: bool,
    pub show_highlight_clip: bool,
    pub clip_ceiling_nits: f32,
    pub shadow_crush_nits: f32,
    pub nearest_filter: bool,
    pub frame_index: u32,
}

/// Handle representing an in-flight asynchronous `P010LE` staging buffer mapping.
/// Automatically unmaps the staging buffer if dropped before `finish_p010_readback`.
pub struct P010ReadbackTicket {
    buffer: wgpu::Buffer,
    byte_len: usize,
    submission_index: wgpu::SubmissionIndex,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    unmapped: bool,
}

impl Drop for P010ReadbackTicket {
    fn drop(&mut self) {
        if !self.unmapped {
            self.buffer.unmap();
            self.unmapped = true;
        }
    }
}

struct PendingCompanionReadback {
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    byte_len: usize,
    generation: u64,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    unmapped: bool,
}

impl Drop for PendingCompanionReadback {
    fn drop(&mut self) {
        if !self.unmapped {
            self.buffer.unmap();
            self.unmapped = true;
        }
    }
}

struct CompanionReadbackCache {
    out_w: u32,
    out_h: u32,
    byte_len: usize,
    gpu_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    cached_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    pending: Option<PendingCompanionReadback>,
}

struct CachedFrameTextures {
    width: u32,
    height: u32,
    format: YuvPixelFormat,
    y_tex: wgpu::Texture,
    y_view: wgpu::TextureView,
    u_tex: wgpu::Texture,
    u_view: wgpu::TextureView,
    v_tex: wgpu::Texture,
    v_view: wgpu::TextureView,
    _graded_tex: wgpu::Texture,
    graded_view: wgpu::TextureView,
    reduce_num_wg: u32,
    _reduce_partial_buf: wgpu::Buffer,
    p010_gpu_buf: wgpu::Buffer,
    p010_staging_bufs: [wgpu::Buffer; 2],
    p010_byte_len: usize,
    grade_bg: wgpu::BindGroup,
    hist_bg: wgpu::BindGroup,
    reduce_bg: wgpu::BindGroup,
    pack_bg: wgpu::BindGroup,
    probe_bg: wgpu::BindGroup,
    present_video_bg: Option<wgpu::BindGroup>,
}

/// Core GPU engine encapsulating all WGSL compute and HDR presentation pipelines.
pub struct GpuGradingEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,

    grade_bgl: wgpu::BindGroupLayout,
    grade_pipeline: wgpu::ComputePipeline,
    grade_uniform_buf: wgpu::Buffer,

    hist_bgl: wgpu::BindGroupLayout,
    hist_pipeline: wgpu::ComputePipeline,
    hist_uniform_buf: wgpu::Buffer,
    hist_gpu_buf: wgpu::Buffer,
    hist_staging_buf: wgpu::Buffer,

    reduce_bgl: wgpu::BindGroupLayout,
    reduce_wg_pipeline: wgpu::ComputePipeline,
    reduce_final_pipeline: wgpu::ComputePipeline,
    reduce_uniform_buf: wgpu::Buffer,
    reduce_final_gpu_buf: wgpu::Buffer,
    reduce_staging_buf: wgpu::Buffer,
    reduce_accum_gpu_buf: wgpu::Buffer,
    reduce_accum_staging_buf: wgpu::Buffer,

    pack_bgl: wgpu::BindGroupLayout,
    pack_pipeline: wgpu::ComputePipeline,
    pack_uniform_buf: wgpu::Buffer,

    companion_bgl: wgpu::BindGroupLayout,
    companion_pipeline: wgpu::ComputePipeline,
    companion_uniform_buf: wgpu::Buffer,
    companion_cache: Option<CompanionReadbackCache>,

    probe_bgl: wgpu::BindGroupLayout,
    probe_pipeline: wgpu::ComputePipeline,
    probe_uniform_buf: wgpu::Buffer,
    probe_gpu_buf: wgpu::Buffer,
    probe_staging_buf: wgpu::Buffer,

    present_bgl: Option<wgpu::BindGroupLayout>,
    present_video_pipeline: Option<wgpu::RenderPipeline>,
    present_ui_pipeline: Option<wgpu::RenderPipeline>,
    present_uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    cached_ui_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,

    lut_buf: wgpu::Buffer,
    lut_size: u32,
    lut_domain_min: [f32; 3],
    lut_domain_max: [f32; 3],
    has_lut: bool,

    frame_cache: Option<CachedFrameTextures>,
}

impl GpuGradingEngine {
    /// Creates a new `GpuGradingEngine`. Pass `Some(wgpu::TextureFormat::Rgba16Float)` when attached
    /// to a window swapchain, or `None` for headless compute (tests / background analysis).
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let grade_shader = create_shader(&device, "grade.wgsl", GRADE_WGSL);
        let hist_shader = create_shader(&device, "histogram.wgsl", HIST_WGSL);
        let reduce_shader = create_shader(&device, "maxcll_reduce.wgsl", REDUCE_WGSL);
        let pack_shader = create_shader(&device, "pack_p010.wgsl", PACK_WGSL);
        let companion_shader = create_shader(&device, "pack_companion.wgsl", COMPANION_PACK_WGSL);
        let probe_shader = create_shader(&device, "probe_pixel.wgsl", PROBE_WGSL);

        // --- Grade Pipeline ---
        let grade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                uint_tex_bgl_entry(1),
                uint_tex_bgl_entry(2),
                uint_tex_bgl_entry(3),
                storage_bgl_entry(4, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let grade_pipeline =
            create_compute_pipeline(&device, "grade_pipeline", &grade_shader, "main", &grade_bgl);
        let grade_uniform_buf = create_uniform_buffer::<GradeUniformsGpu>(&device, "grade_uniform_buf");

        // --- Histogram Pipeline ---
        let hist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hist_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let hist_pipeline =
            create_compute_pipeline(&device, "hist_pipeline", &hist_shader, "main", &hist_bgl);
        let hist_uniform_buf = create_uniform_buffer::<HistParamsGpu>(&device, "hist_uniform_buf");
        let hist_byte_size = (1024 * core::mem::size_of::<u32>()) as u64;
        let (hist_gpu_buf, hist_staging_buf) =
            create_readback_pair(&device, "hist", hist_byte_size, true);

        // --- MaxCLL / MaxFALL Reduction Pipelines ---
        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
                storage_bgl_entry(3, false),
                storage_bgl_entry(4, false),
            ],
        });
        let reduce_wg_pipeline = create_compute_pipeline(
            &device,
            "reduce_wg_pipeline",
            &reduce_shader,
            "reduce_workgroups",
            &reduce_bgl,
        );
        let reduce_final_pipeline = create_compute_pipeline(
            &device,
            "reduce_final_pipeline",
            &reduce_shader,
            "reduce_final",
            &reduce_bgl,
        );
        let reduce_uniform_buf =
            create_uniform_buffer::<ReduceParamsGpu>(&device, "reduce_uniform_buf");
        let (reduce_final_gpu_buf, reduce_staging_buf) =
            create_readback_pair(&device, "reduce_final", 16, false);
        let (reduce_accum_gpu_buf, reduce_accum_staging_buf) =
            create_readback_pair(&device, "reduce_accum", 16, true);

        // --- P010LE Pack Pipeline ---
        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pack_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let pack_pipeline =
            create_compute_pipeline(&device, "pack_pipeline", &pack_shader, "main", &pack_bgl);
        let pack_uniform_buf = create_uniform_buffer::<PackParamsGpu>(&device, "pack_uniform_buf");

        // --- Companion RGB10A2 PQ Pack Pipeline ---
        let companion_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("companion_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_bgl_entry(3, false),
            ],
        });
        let companion_pipeline = create_compute_pipeline(
            &device,
            "companion_pipeline",
            &companion_shader,
            "main",
            &companion_bgl,
        );
        let companion_uniform_buf =
            create_uniform_buffer::<CompanionPackParamsGpu>(&device, "companion_uniform_buf");

        // --- 1-Pixel Cursor Loupe Probe Pipeline ---
        let probe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let probe_pipeline =
            create_compute_pipeline(&device, "probe_pipeline", &probe_shader, "main", &probe_bgl);
        let probe_uniform_buf =
            create_uniform_buffer::<ProbeParamsGpu>(&device, "probe_uniform_buf");
        let (probe_gpu_buf, probe_staging_buf) = create_readback_pair(&device, "probe", 16, false);

        // --- Optional Window Present + UI Composite Render Pipelines ---
        let present_uniform_buf =
            create_uniform_buffer::<PresentUniformsGpu>(&device, "present_uniform_buf");
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let (present_bgl, present_video_pipeline, present_ui_pipeline) =
            if let Some(target_format) = surface_format {
                let present_shader = create_shader(&device, "present.wgsl", PRESENT_WGSL);
                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("present_bgl"),
                    entries: &[
                        uniform_bgl_entry(
                            0,
                            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ),
                        float_tex_bgl_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
                let video_pipe = create_present_render_pipeline(
                    &device,
                    "present_video_pipeline",
                    &present_shader,
                    &bgl,
                    "vs_video",
                    "fs_video",
                    target_format,
                    None,
                );
                let ui_pipe = create_present_render_pipeline(
                    &device,
                    "present_ui_pipeline",
                    &present_shader,
                    &bgl,
                    "vs_fullscreen",
                    "fs_ui_composite",
                    target_format,
                    Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                );
                (Some(bgl), Some(video_pipe), Some(ui_pipe))
            } else {
                (None, None, None)
            };

        // Dummy 2^3 LUT buffer when no LUT is loaded
        let dummy_lut = CubeLut::identity(2);
        let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dummy_lut_buf"),
            contents: bytemuck::cast_slice(&dummy_lut.table_rgba),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            device,
            queue,
            grade_bgl,
            grade_pipeline,
            grade_uniform_buf,
            hist_bgl,
            hist_pipeline,
            hist_uniform_buf,
            hist_gpu_buf,
            hist_staging_buf,
            reduce_bgl,
            reduce_wg_pipeline,
            reduce_final_pipeline,
            reduce_uniform_buf,
            reduce_final_gpu_buf,
            reduce_staging_buf,
            reduce_accum_gpu_buf,
            reduce_accum_staging_buf,
            pack_bgl,
            pack_pipeline,
            pack_uniform_buf,
            companion_bgl,
            companion_pipeline,
            companion_uniform_buf,
            companion_cache: None,
            probe_bgl,
            probe_pipeline,
            probe_uniform_buf,
            probe_gpu_buf,
            probe_staging_buf,
            present_bgl,
            present_video_pipeline,
            present_ui_pipeline,
            present_uniform_buf,
            linear_sampler,
            cached_ui_bg: None,
            lut_buf,
            lut_size: 2,
            lut_domain_min: [0.0; 3],
            lut_domain_max: [1.0; 3],
            has_lut: false,
            frame_cache: None,
        }
    }

    /// Uploads a parsed `.cube` 3D LUT to the GPU, or clears the active LUT when `None`.
    pub fn set_lut(&mut self, lut: Option<&CubeLut>) {
        if let Some(lut) = lut {
            self.lut_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("active_cube_lut_buf"),
                    contents: bytemuck::cast_slice(&lut.table_rgba),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            self.lut_size = lut.size;
            self.lut_domain_min = lut.domain_min;
            self.lut_domain_max = lut.domain_max;
            self.has_lut = true;

            if let Some(cache) = &mut self.frame_cache {
                cache.grade_bg = create_bind_group(
                    &self.device,
                    "grade_bg",
                    &self.grade_bgl,
                    &[
                        self.grade_uniform_buf.as_entire_binding(),
                        wgpu::BindingResource::TextureView(&cache.y_view),
                        wgpu::BindingResource::TextureView(&cache.u_view),
                        wgpu::BindingResource::TextureView(&cache.v_view),
                        self.lut_buf.as_entire_binding(),
                        wgpu::BindingResource::TextureView(&cache.graded_view),
                    ],
                );
            }
        } else {
            self.has_lut = false;
        }
    }

    fn ensure_frame_textures(&mut self, width: u32, height: u32, format: YuvPixelFormat) {
        let needs_recreate = self.frame_cache.as_ref().is_none_or(|c| {
            c.width != width || c.height != height || c.format != format
        });
        if !needs_recreate {
            return;
        }

        let (cw, ch) = format.chroma_dimensions(width, height);
        let mk_tex = |label: &str, w: u32, h: u32, fmt: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage,
                view_formats: &[],
            })
        };

        let yuv_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let y_tex = mk_tex("y_tex", width, height, wgpu::TextureFormat::R16Uint, yuv_usage);
        let u_fmt = if format.is_semi_planar() {
            wgpu::TextureFormat::Rg16Uint
        } else {
            wgpu::TextureFormat::R16Uint
        };
        let u_tex = mk_tex("u_tex", cw, ch, u_fmt, yuv_usage);
        let (vw, vh) = if format.is_semi_planar() {
            (1, 1)
        } else {
            (cw, ch)
        };
        let v_tex = mk_tex("v_tex", vw, vh, wgpu::TextureFormat::R16Uint, yuv_usage);

        let graded_tex = mk_tex(
            "graded_rgba16f",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );

        let y_view = y_tex.create_view(&Default::default());
        let u_view = u_tex.create_view(&Default::default());
        let v_view = v_tex.create_view(&Default::default());
        let graded_view = graded_tex.create_view(&Default::default());

        let wg_x = width.div_ceil(32);
        let wg_y = height.div_ceil(32);
        let reduce_num_wg = (wg_x * wg_y).max(1);
        let reduce_partial_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduce_partial_buf"),
            size: (reduce_num_wg as u64) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // P010LE frame size: Y (W*H*2) + UV ((W/2)*(H/2)*4) = W * H * 3 bytes
        let even_w = (width & !1).max(2);
        let even_h = (height & !1).max(2);
        let p010_byte_len = (even_w as usize) * (even_h as usize) * 3;
        let p010_aligned_size = (p010_byte_len as u64).div_ceil(4) * 4;

        let p010_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p010_gpu_buf"),
            size: p010_aligned_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mk_staging = |idx: usize| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("p010_staging_{idx}")),
                size: p010_aligned_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let grade_bg = create_bind_group(
            &self.device,
            "grade_bg",
            &self.grade_bgl,
            &[
                self.grade_uniform_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&y_view),
                wgpu::BindingResource::TextureView(&u_view),
                wgpu::BindingResource::TextureView(&v_view),
                self.lut_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&graded_view),
            ],
        );
        let hist_bg = create_bind_group(
            &self.device,
            "hist_bg",
            &self.hist_bgl,
            &[
                self.hist_uniform_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&graded_view),
                self.hist_gpu_buf.as_entire_binding(),
            ],
        );
        let reduce_bg = create_bind_group(
            &self.device,
            "reduce_bg",
            &self.reduce_bgl,
            &[
                self.reduce_uniform_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&graded_view),
                reduce_partial_buf.as_entire_binding(),
                self.reduce_final_gpu_buf.as_entire_binding(),
                self.reduce_accum_gpu_buf.as_entire_binding(),
            ],
        );
        let pack_bg = create_bind_group(
            &self.device,
            "pack_bg",
            &self.pack_bgl,
            &[
                self.pack_uniform_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&graded_view),
                p010_gpu_buf.as_entire_binding(),
            ],
        );
        let probe_bg = create_bind_group(
            &self.device,
            "probe_bg",
            &self.probe_bgl,
            &[
                self.probe_uniform_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&graded_view),
                self.probe_gpu_buf.as_entire_binding(),
            ],
        );
        let present_video_bg = self.present_bgl.as_ref().map(|bgl| {
            create_bind_group(
                &self.device,
                "present_video_bg",
                bgl,
                &[
                    self.present_uniform_buf.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&graded_view),
                    wgpu::BindingResource::Sampler(&self.linear_sampler),
                ],
            )
        });

        self.frame_cache = Some(CachedFrameTextures {
            width,
            height,
            format,
            y_tex,
            y_view,
            u_tex,
            u_view,
            v_tex,
            v_view,
            _graded_tex: graded_tex,
            graded_view,
            reduce_num_wg,
            _reduce_partial_buf: reduce_partial_buf,
            p010_gpu_buf,
            p010_staging_bufs: [mk_staging(0), mk_staging(1)],
            p010_byte_len,
            grade_bg,
            hist_bg,
            reduce_bg,
            pack_bg,
            probe_bg,
            present_video_bg,
        });
    }

    /// Uploads a decoded YUV frame into the cached `R16Uint` / `Rg16Uint` GPU textures
    /// directly using each plane's native row stride (no CPU repacking or padding copy).
    pub fn upload_frame(&mut self, frame: &DecodedYuvFrame) {
        self.ensure_frame_textures(frame.width, frame.height, frame.format);
        let (cw, ch) = frame.format.chroma_dimensions(frame.width, frame.height);
        let cache = self.frame_cache.as_ref().unwrap();

        let (y_bytes, y_stride) = frame.plane(0);
        write_plane(&self.queue, &cache.y_tex, y_bytes, y_stride, frame.width, frame.height, 2);

        let u_bpp = if frame.format.is_semi_planar() { 4 } else { 2 };
        let (u_bytes, u_stride) = frame.plane(1);
        write_plane(&self.queue, &cache.u_tex, u_bytes, u_stride, cw, ch, u_bpp);

        if !frame.format.is_semi_planar() {
            let (v_bytes, v_stride) = frame.plane(2);
            write_plane(&self.queue, &cache.v_tex, v_bytes, v_stride, cw, ch, 2);
        }
    }

    /// Re-runs the grading shader on the currently uploaded YUV frame (used when dragging sliders
    /// while paused without re-uploading YUV textures).
    pub fn encode_grade_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &GradeParams,
        detected_profile: ResolvedColorProfile,
        full_range: bool,
    ) -> anyhow::Result<()> {
        let Some(cache) = &self.frame_cache else {
            bail!("No video frame uploaded to GpuGradingEngine");
        };

        let resolved = params.input_profile.resolve(detected_profile);
        let resolved_id = match resolved {
            ResolvedColorProfile::HdrPqBt2020 => 0,
            ResolvedColorProfile::CLog3CinemaGamut => 1,
            ResolvedColorProfile::CLog3Bt2020 => 2,
            ResolvedColorProfile::CLog3Bt709 => 3,
        };
        let wb = white_balance_matrix(resolved, params.wb_temp, params.wb_tint);
        let wb_cols = mat3_to_wgsl_cols(wb);

        let uniforms = GradeUniformsGpu {
            width: cache.width,
            height: cache.height,
            pix_fmt: cache.format as u32,
            full_range: u32::from(full_range),
            resolved_profile: resolved_id,
            has_lut: u32::from(self.has_lut && params.lut_path.is_some()),
            lut_size: self.lut_size,
            lut_strength: params.lut_strength.clamp(0.0, 1.0),
            lut_domain_min: [
                self.lut_domain_min[0],
                self.lut_domain_min[1],
                self.lut_domain_min[2],
                0.0,
            ],
            lut_domain_max: [
                self.lut_domain_max[0],
                self.lut_domain_max[1],
                self.lut_domain_max[2],
                0.0,
            ],
            wb_col0: wb_cols[0],
            wb_col1: wb_cols[1],
            wb_col2: wb_cols[2],
            exposure_ev: params.exposure_ev,
            contrast: params.contrast,
            highlights: params.highlights,
            shadows: params.shadows,
            blacks: params.blacks,
            vibrance: params.vibrance,
            saturation: params.saturation,
            peak_rolloff_nits: params.peak_rolloff.ceiling_nits().unwrap_or(0.0),
            tonal_zones_active: u32::from(params.has_tonal_zone_adjustments()),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.grade_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grade_compute_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.grade_pipeline);
        cpass.set_bind_group(0, &cache.grade_bg, &[]);
        cpass.dispatch_workgroups(cache.width.div_ceil(16), cache.height.div_ceil(16), 1);
        Ok(())
    }

    /// Encodes the 256-bin PQ histogram + CTA-861.3 frame light level passes into `encoder`.
    pub fn encode_scopes_and_light_levels(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hist_stride: u32,
    ) -> anyhow::Result<()> {
        let Some(cache) = &self.frame_cache else {
            bail!("No graded frame available for scopes");
        };

        // 1. Histogram
        let stride = hist_stride.max(1);
        let hist_params = HistParamsGpu {
            width: cache.width,
            height: cache.height,
            stride,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.hist_uniform_buf, 0, bytemuck::bytes_of(&hist_params));
        encoder.clear_buffer(&self.hist_gpu_buf, 0, None);

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hist_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hist_pipeline);
            cpass.set_bind_group(0, &cache.hist_bg, &[]);
            let sw = cache.width.div_ceil(stride);
            let sh = cache.height.div_ceil(stride);
            cpass.dispatch_workgroups(sw.div_ceil(16), sh.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&self.hist_gpu_buf, 0, &self.hist_staging_buf, 0, 4096);

        // 2. Per-frame MaxCLL / MaxFALL reduction
        self.encode_light_level_reduction_only(encoder)?;
        Ok(())
    }

    /// Encodes the 2-pass CTA-861.3 per-frame MaxCLL/MaxFALL reduction and copies the `8 bytes`
    /// result into the single-frame staging buffer.
    pub fn encode_light_level_reduction_only(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> anyhow::Result<()> {
        self.encode_light_level_accumulate(encoder)?;
        encoder.copy_buffer_to_buffer(
            &self.reduce_final_gpu_buf,
            0,
            &self.reduce_staging_buf,
            0,
            8,
        );
        Ok(())
    }

    /// Clears the GPU-side running `(MaxCLL, MaxFALL)` accumulator before a multi-frame scan.
    pub fn reset_light_level_accumulator(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.reduce_accum_gpu_buf, 0, None);
    }

    /// Encodes the 2-pass CTA-861.3 reduction updating the GPU-side `(MaxCLL, MaxFALL)` accumulator
    /// without staging a per-frame CPU readback.
    pub fn encode_light_level_accumulate(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> anyhow::Result<()> {
        let Some(cache) = &self.frame_cache else {
            bail!("No graded frame available for reduction");
        };

        let reduce_params = ReduceParamsGpu {
            width: cache.width,
            height: cache.height,
            num_workgroups: cache.reduce_num_wg,
            _pad: 0,
        };
        self.queue.write_buffer(
            &self.reduce_uniform_buf,
            0,
            bytemuck::bytes_of(&reduce_params),
        );

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.reduce_wg_pipeline);
        cpass.set_bind_group(0, &cache.reduce_bg, &[]);
        cpass.dispatch_workgroups(cache.width.div_ceil(32), cache.height.div_ceil(32), 1);

        cpass.set_pipeline(&self.reduce_final_pipeline);
        cpass.set_bind_group(0, &cache.reduce_bg, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }

    /// Copies and reads back the accumulated `[max_cll_nits, max_fall_nits]` (`8 bytes`) once at
    /// the end of a multi-frame GPU scan.
    pub fn read_accumulated_light_levels(&self) -> anyhow::Result<(f32, f32)> {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("accum_readback_encoder"),
            });
        enc.copy_buffer_to_buffer(
            &self.reduce_accum_gpu_buf,
            0,
            &self.reduce_accum_staging_buf,
            0,
            8,
        );
        self.queue.submit([enc.finish()]);
        let bytes = map_and_read_bytes(&self.device, &self.reduce_accum_staging_buf, 8)?;
        let vals: &[f32] = bytemuck::cast_slice(&bytes);
        Ok((vals[0], vals[1]))
    }

    /// Reads back the latest `[frame_peak_nits, frame_avg_nits]` (`8 bytes`) after command submission.
    pub fn read_frame_light_levels(&self) -> anyhow::Result<(f32, f32)> {
        let bytes = map_and_read_bytes(&self.device, &self.reduce_staging_buf, 8)?;
        let vals: &[f32] = bytemuck::cast_slice(&bytes);
        Ok((vals[0], vals[1]))
    }

    /// Reads back the complete `ScopeSnapshot` (histogram + frame Peak/Avg nits).
    pub fn read_scope_snapshot(&self) -> anyhow::Result<ScopeSnapshot> {
        let hist_bytes = map_and_read_bytes(&self.device, &self.hist_staging_buf, 4096)?;
        let bins: &[u32] = bytemuck::cast_slice(&hist_bytes);
        let (peak, avg) = self.read_frame_light_levels()?;

        let mut snap = ScopeSnapshot {
            frame_peak_nits: peak,
            frame_avg_nits: avg,
            ..Default::default()
        };
        snap.r_bins.copy_from_slice(&bins[0..256]);
        snap.g_bins.copy_from_slice(&bins[256..512]);
        snap.b_bins.copy_from_slice(&bins[512..768]);
        snap.luma_bins.copy_from_slice(&bins[768..1024]);
        Ok(snap)
    }

    /// Probes a single graded texel `(x, y)` in linear BT.2020 nits (`16 bytes` readback, `<0.03 ms`).
    pub fn probe_graded_pixel_nits(&self, x: u32, y: u32) -> anyhow::Result<[f32; 3]> {
        let Some(cache) = &self.frame_cache else {
            bail!("No graded frame available to probe");
        };
        let params = ProbeParamsGpu {
            x: x.min(cache.width.saturating_sub(1)),
            y: y.min(cache.height.saturating_sub(1)),
            width: cache.width,
            height: cache.height,
        };
        self.queue
            .write_buffer(&self.probe_uniform_buf, 0, bytemuck::bytes_of(&params));

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pixel_probe_encoder"),
            });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixel_probe_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.probe_pipeline);
            cpass.set_bind_group(0, &cache.probe_bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.probe_gpu_buf, 0, &self.probe_staging_buf, 0, 16);
        self.queue.submit([enc.finish()]);

        let bytes = map_and_read_bytes(&self.device, &self.probe_staging_buf, 16)?;
        let rgba: &[f32] = bytemuck::cast_slice(&bytes);
        Ok([rgba[0], rgba[1], rgba[2]])
    }

    /// Encodes `pack_p010.wgsl` and copies into staging slot `slot_idx % 2` for double-buffered export.
    pub fn encode_pack_p010(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot_idx: usize,
    ) -> anyhow::Result<usize> {
        let Some(cache) = &self.frame_cache else {
            bail!("No graded frame available for P010 packing");
        };
        let even_w = (cache.width & !1).max(2);
        let even_h = (cache.height & !1).max(2);

        let pack_params = PackParamsGpu {
            width: even_w,
            height: even_h,
            _pad0: 0,
            _pad1: 0,
        };
        self.queue
            .write_buffer(&self.pack_uniform_buf, 0, bytemuck::bytes_of(&pack_params));

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pack_p010_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pack_pipeline);
            cpass.set_bind_group(0, &cache.pack_bg, &[]);
            cpass.dispatch_workgroups((even_w / 2).div_ceil(16), (even_h / 2).div_ceil(16), 1);
        }

        let staging = &cache.p010_staging_bufs[slot_idx & 1];
        encoder.copy_buffer_to_buffer(&cache.p010_gpu_buf, 0, staging, 0, cache.p010_byte_len as u64);
        Ok(cache.p010_byte_len)
    }

    /// Initiates a non-blocking `map_async(Read)` on staging slot `slot_idx % 2` after submitting
    /// `submission_index`, allowing the next frame's GPU work to overlap with CPU pipe writes.
    pub fn begin_p010_readback(
        &self,
        slot_idx: usize,
        submission_index: wgpu::SubmissionIndex,
    ) -> anyhow::Result<P010ReadbackTicket> {
        let Some(cache) = &self.frame_cache else {
            bail!("No frame cache for P010 readback");
        };
        let buffer = cache.p010_staging_bufs[slot_idx & 1].clone();
        let byte_len = cache.p010_byte_len;
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(0..byte_len as u64)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        Ok(P010ReadbackTicket {
            buffer,
            byte_len,
            submission_index,
            rx,
            unmapped: false,
        })
    }

    /// Waits for `ticket`'s submission to finish, passes the mapped `P010LE` slice directly to
    /// `writer`, and unmaps the staging buffer.
    pub fn finish_p010_readback<F>(
        &self,
        mut ticket: P010ReadbackTicket,
        mut writer: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(&[u8]) -> anyhow::Result<()>,
    {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(ticket.submission_index.clone()),
                timeout: None,
            })
            .context("GPU device poll failed during P010 readback")?;
        ticket
            .rx
            .recv()
            .context("P010 map_async channel dropped")?
            .context("Failed to map P010 staging buffer")?;
        let slice = ticket.buffer.slice(0..ticket.byte_len as u64);
        let write_res = {
            let view = slice
                .get_mapped_range()
                .context("Failed to get mapped P010 range")?;
            writer(&view[..ticket.byte_len])
        };
        ticket.buffer.unmap();
        ticket.unmapped = true;
        write_res
    }

    /// Synchronously maps staging slot `slot_idx % 2` and passes the raw `P010LE` slice to `writer`.
    pub fn read_packed_p010_into<F>(&self, slot_idx: usize, mut writer: F) -> anyhow::Result<()>
    where
        F: FnMut(&[u8]) -> anyhow::Result<()>,
    {
        let Some(cache) = &self.frame_cache else {
            bail!("No frame cache for P010 readback");
        };
        let staging = &cache.p010_staging_bufs[slot_idx & 1];
        let slice = staging.slice(0..cache.p010_byte_len as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .context("GPU device poll failed during P010 readback")?;
        rx.recv()
            .context("P010 map_async channel dropped")?
            .context("Failed to map P010 staging buffer")?;
        let res = {
            let view = slice
                .get_mapped_range()
                .context("Failed to get mapped P010 range")?;
            writer(&view[..cache.p010_byte_len])
        };
        staging.unmap();
        res
    }

    /// Renders the HDR `scRGB` video quad (if a frame is loaded) followed by the SDR-scaled `egui` UI texture
    /// onto `surface_view` (`Rgba16Float`).
    pub fn render_hdr_frame_and_ui(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        ui_rgba8_view: &wgpu::TextureView,
        opts: &PresentViewOptions,
    ) -> anyhow::Result<()> {
        let (Some(bgl), Some(video_pipe), Some(ui_pipe)) = (
            &self.present_bgl,
            &self.present_video_pipeline,
            &self.present_ui_pipeline,
        ) else {
            bail!("GpuGradingEngine was initialized without a surface format");
        };

        let (tex_width, tex_height) = self
            .frame_cache
            .as_ref()
            .map_or((0, 0), |c| (c.width, c.height));

        let m_cols = mat3_to_wgsl_cols(bt2020_to_scrgb_matrix());
        let uniforms = PresentUniformsGpu {
            bt2020_to_scrgb_col0: m_cols[0],
            bt2020_to_scrgb_col1: m_cols[1],
            bt2020_to_scrgb_col2: m_cols[2],
            ndc_rect: opts.ndc_video_rect,
            uv_rect: opts.uv_video_rect,
            sdr_white_scale: opts.sdr_white_scale,
            show_zebras: u32::from(opts.show_zebras),
            zebra_nits: opts.zebra_nits,
            frame_index: opts.frame_index,
            show_false_color: u32::from(opts.show_false_color),
            show_shadow_clip: u32::from(opts.show_shadow_clip),
            show_highlight_clip: u32::from(opts.show_highlight_clip),
            nearest_filter: u32::from(opts.nearest_filter),
            clip_ceiling_nits: opts.clip_ceiling_nits,
            shadow_crush_nits: opts.shadow_crush_nits,
            tex_width,
            tex_height,
        };
        self.queue
            .write_buffer(&self.present_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let rebuild_ui_bg = self
            .cached_ui_bg
            .as_ref()
            .is_none_or(|(cached_view, _)| cached_view != ui_rgba8_view);
        if rebuild_ui_bg {
            let ui_bg = create_bind_group(
                &self.device,
                "present_ui_bg",
                bgl,
                &[
                    self.present_uniform_buf.as_entire_binding(),
                    wgpu::BindingResource::TextureView(ui_rgba8_view),
                    wgpu::BindingResource::Sampler(&self.linear_sampler),
                ],
            );
            self.cached_ui_bg = Some((ui_rgba8_view.clone(), ui_bg));
        }

        let ui_bg = &self.cached_ui_bg.as_ref().unwrap().1;
        let video_bg = self
            .frame_cache
            .as_ref()
            .and_then(|c| c.present_video_bg.as_ref());

        let bg_c = 0.010 * f64::from(opts.sdr_white_scale);
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hdr_present_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: bg_c,
                        g: bg_c,
                        b: bg_c,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });

        if let Some(vbg) = video_bg {
            rpass.set_pipeline(video_pipe);
            rpass.set_bind_group(0, vbg, &[]);
            rpass.draw(0..6, 0..1);
        }

        rpass.set_pipeline(ui_pipe);
        rpass.set_bind_group(0, ui_bg, &[]);
        rpass.draw(0..3, 0..1);
        Ok(())
    }

    pub fn current_frame_dimensions(&self) -> Option<(u32, u32)> {
        self.frame_cache.as_ref().map(|c| (c.width, c.height))
    }

    /// Returns `true` if an asynchronous companion `RGB10A2` staging readback is currently in flight.
    pub fn has_pending_companion_readback(&self) -> bool {
        self.companion_cache
            .as_ref()
            .is_some_and(|c| c.pending.is_some())
    }

    /// Starts a non-blocking GPU downscale + ST.2084 PQ `RGB10A2` pack and async staging readback
    /// fitted to the companion device's `(disp_w, disp_h)` physical display resolution.
    /// Returns `Ok(false)` if no graded frame is loaded or a readback is already in flight.
    pub fn start_companion_pack(
        &mut self,
        disp_w: u32,
        disp_h: u32,
        generation: u64,
    ) -> anyhow::Result<bool> {
        if self.has_pending_companion_readback() {
            return Ok(false);
        }
        let Some(frame_cache) = &self.frame_cache else {
            return Ok(false);
        };

        let (out_w, out_h) =
            compute_companion_fit_dims(frame_cache.width, frame_cache.height, disp_w, disp_h);
        let byte_len = (out_w as usize) * (out_h as usize) * 4;
        let graded_view = frame_cache.graded_view.clone();

        let needs_alloc = self
            .companion_cache
            .as_ref()
            .is_none_or(|c| c.out_w != out_w || c.out_h != out_h);

        if needs_alloc {
            let gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("companion_gpu_buf"),
                size: byte_len as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("companion_staging_buf"),
                size: byte_len as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = create_bind_group(
                &self.device,
                "companion_pack_bg",
                &self.companion_bgl,
                &[
                    self.companion_uniform_buf.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&graded_view),
                    wgpu::BindingResource::Sampler(&self.linear_sampler),
                    gpu_buf.as_entire_binding(),
                ],
            );
            self.companion_cache = Some(CompanionReadbackCache {
                out_w,
                out_h,
                byte_len,
                gpu_buf,
                staging_buf,
                cached_view: graded_view,
                bind_group,
                pending: None,
            });
        } else if let Some(cache) = &mut self.companion_cache
            && cache.cached_view != graded_view
        {
            cache.bind_group = create_bind_group(
                &self.device,
                "companion_pack_bg",
                &self.companion_bgl,
                &[
                    self.companion_uniform_buf.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&graded_view),
                    wgpu::BindingResource::Sampler(&self.linear_sampler),
                    cache.gpu_buf.as_entire_binding(),
                ],
            );
            cache.cached_view = graded_view;
        }

        let cache = self.companion_cache.as_mut().unwrap();
        let params = CompanionPackParamsGpu {
            out_w,
            out_h,
            _pad0: 0,
            _pad1: 0,
        };
        self.queue
            .write_buffer(&self.companion_uniform_buf, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("companion_pack_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pack_companion_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.companion_pipeline);
            cpass.set_bind_group(0, &cache.bind_group, &[]);
            cpass.dispatch_workgroups(out_w.div_ceil(16), out_h.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&cache.gpu_buf, 0, &cache.staging_buf, 0, cache.byte_len as u64);
        self.queue.submit([encoder.finish()]);

        let buffer = cache.staging_buf.clone();
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(0..cache.byte_len as u64)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        cache.pending = Some(PendingCompanionReadback {
            buffer,
            width: out_w,
            height: out_h,
            byte_len: cache.byte_len,
            generation,
            rx,
            unmapped: false,
        });
        Ok(true)
    }

    /// Non-blocking poll for an in-flight companion `RGB10A2` readback.
    /// Copies the mapped bytes into `recycle_buf` (if provided) to avoid per-frame heap churn.
    pub fn poll_companion_frame(&mut self, recycle_buf: Option<Vec<u8>>) -> Option<CompanionPackedFrame> {
        let cache = self.companion_cache.as_mut()?;
        cache.pending.as_ref()?;

        let _ = self.device.poll(wgpu::PollType::Poll);

        let ready = match cache.pending.as_ref()?.rx.try_recv() {
            Ok(Ok(())) => true,
            Ok(Err(e)) => {
                tracing::warn!("Companion staging buffer map failed: {e}");
                cache.pending = None;
                return None;
            }
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => {
                cache.pending = None;
                return None;
            }
        };

        if !ready {
            return None;
        }

        let mut pending = cache.pending.take()?;
        let mut out_bytes = recycle_buf.unwrap_or_default();
        out_bytes.resize(pending.byte_len, 0);

        let slice = pending.buffer.slice(0..pending.byte_len as u64);
        let copy_ok = match slice.get_mapped_range() {
            Ok(view) => {
                out_bytes.copy_from_slice(&view[..pending.byte_len]);
                true
            }
            Err(e) => {
                tracing::warn!("Companion mapped range error: {e}");
                false
            }
        };
        pending.buffer.unmap();
        pending.unmapped = true;

        if !copy_ok {
            return None;
        }

        Some(CompanionPackedFrame {
            width: pending.width,
            height: pending.height,
            generation: pending.generation,
            rgba10a2_bytes: out_bytes,
        })
    }
}

fn create_shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(src)),
    })
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}_layout")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_present_render_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    vs_entry: &str,
    fs_entry: &str,
    target_format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}_layout")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_uniform_buffer<T: Pod>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: core::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_readback_pair(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    clearable: bool,
) -> (wgpu::Buffer, wgpu::Buffer) {
    let mut gpu_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    if clearable {
        gpu_usage |= wgpu::BufferUsages::COPY_DST;
    }
    let gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}_gpu_buf")),
        size,
        usage: gpu_usage,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}_staging_buf")),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (gpu_buf, staging_buf)
}

fn create_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
        .iter()
        .enumerate()
        .map(|(i, res)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: res.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn uniform_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uint_tex_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn float_tex_bgl_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_bgl_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn write_plane(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    data: &[u8],
    stride: usize,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
) {
    let row_bytes = (width * bytes_per_pixel) as usize;
    if height == 0 || row_bytes == 0 || stride < row_bytes {
        return;
    }
    let required_bytes = stride * (height as usize - 1) + row_bytes;
    if data.len() < required_bytes {
        return;
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data[..required_bytes],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride as u32),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn map_and_read_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: u64,
) -> anyhow::Result<Vec<u8>> {
    let slice = buffer.slice(0..len);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .context("GPU device poll failed")?;
    rx.recv()
        .context("map_async callback channel dropped")?
        .context("Failed to map staging buffer")?;
    let out = {
        let view = slice.get_mapped_range().context("get_mapped_range failed")?;
        view.to_vec()
    };
    buffer.unmap();
    Ok(out)
}
