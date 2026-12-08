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
struct ProbeParamsGpu {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PresentUniformsGpu {
    pub bt2020_to_scrgb_col0: [f32; 4],
    pub bt2020_to_scrgb_col1: [f32; 4],
    pub bt2020_to_scrgb_col2: [f32; 4],
    pub ndc_rect: [f32; 4],
    pub uv_rect: [f32; 4],
    pub sdr_white_scale: f32,
    pub show_zebras: u32,
    pub zebra_nits: f32,
    pub frame_index: u32,
    pub show_false_color: u32,
    pub show_shadow_clip: u32,
    pub show_highlight_clip: u32,
    pub nearest_filter: u32,
    pub clip_ceiling_nits: f32,
    pub shadow_crush_nits: f32,
    pub tex_width: u32,
    pub tex_height: u32,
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
    graded_storage_view: wgpu::TextureView,
    graded_sample_view: wgpu::TextureView,
    reduce_num_wg: u32,
    reduce_partial_buf: wgpu::Buffer,
    p010_gpu_buf: wgpu::Buffer,
    p010_staging_bufs: [wgpu::Buffer; 2],
    p010_byte_len: usize,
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

    pack_bgl: wgpu::BindGroupLayout,
    pack_pipeline: wgpu::ComputePipeline,
    pack_uniform_buf: wgpu::Buffer,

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

    lut_buf: wgpu::Buffer,
    lut_size: u32,
    lut_domain_min: [f32; 3],
    lut_domain_max: [f32; 3],
    has_lut: bool,

    frame_cache: Option<CachedFrameTextures>,
    upload_scratch: Vec<u8>,
}

impl GpuGradingEngine {
    /// Creates a new `GpuGradingEngine`. Pass `Some(wgpu::TextureFormat::Rgba16Float)` when attached
    /// to a window swapchain, or `None` for headless compute (tests / background analysis).
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let grade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grade.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("shaders/grade.wgsl"))),
        });
        let hist_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("histogram.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/histogram.wgsl"
            ))),
        });
        let reduce_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("maxcll_reduce.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/maxcll_reduce.wgsl"
            ))),
        });
        let pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pack_p010.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/pack_p010.wgsl"
            ))),
        });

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
        let grade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grade_pl"),
            bind_group_layouts: &[Some(&grade_bgl)],
            immediate_size: 0,
        });
        let grade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grade_pipeline"),
            layout: Some(&grade_pl),
            module: &grade_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let grade_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade_uniform_buf"),
            size: core::mem::size_of::<GradeUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Histogram Pipeline ---
        let hist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hist_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let hist_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hist_pl"),
            bind_group_layouts: &[Some(&hist_bgl)],
            immediate_size: 0,
        });
        let hist_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hist_pipeline"),
            layout: Some(&hist_pl),
            module: &hist_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let hist_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist_uniform_buf"),
            size: core::mem::size_of::<HistParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_byte_size = (1024 * core::mem::size_of::<u32>()) as u64;
        let hist_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist_gpu_buf"),
            size: hist_byte_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist_staging_buf"),
            size: hist_byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- MaxCLL / MaxFALL Reduction Pipelines ---
        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
                storage_bgl_entry(3, false),
            ],
        });
        let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reduce_pl"),
            bind_group_layouts: &[Some(&reduce_bgl)],
            immediate_size: 0,
        });
        let reduce_wg_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("reduce_wg_pipeline"),
            layout: Some(&reduce_pl),
            module: &reduce_shader,
            entry_point: Some("reduce_workgroups"),
            compilation_options: Default::default(),
            cache: None,
        });
        let reduce_final_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("reduce_final_pipeline"),
                layout: Some(&reduce_pl),
                module: &reduce_shader,
                entry_point: Some("reduce_final"),
                compilation_options: Default::default(),
                cache: None,
            });
        let reduce_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduce_uniform_buf"),
            size: core::mem::size_of::<ReduceParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let reduce_final_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduce_final_gpu_buf"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let reduce_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduce_staging_buf"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- P010LE Pack Pipeline ---
        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pack_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pack_pl"),
            bind_group_layouts: &[Some(&pack_bgl)],
            immediate_size: 0,
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pack_pipeline"),
            layout: Some(&pack_pl),
            module: &pack_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pack_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pack_uniform_buf"),
            size: core::mem::size_of::<PackParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Optional Window Present + UI Composite Render Pipelines ---
        let present_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present_uniform_buf"),
            size: core::mem::size_of::<PresentUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
                let present_shader =
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("present.wgsl"),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                            "shaders/present.wgsl"
                        ))),
                    });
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
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("present_pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });

                let video_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("present_video_pipeline"),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &present_shader,
                        entry_point: Some("vs_video"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &present_shader,
                        entry_point: Some("fs_video"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

                let ui_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("present_ui_pipeline"),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &present_shader,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &present_shader,
                        entry_point: Some("fs_ui_composite"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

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

        // --- 1-Pixel Cursor Loupe Probe Pipeline ---
        let probe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("probe_pixel.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/probe_pixel.wgsl"
            ))),
        });
        let probe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                float_tex_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_bgl_entry(2, false),
            ],
        });
        let probe_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe_pl"),
            bind_group_layouts: &[Some(&probe_bgl)],
            immediate_size: 0,
        });
        let probe_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("probe_pipeline"),
            layout: Some(&probe_pl),
            module: &probe_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let probe_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_uniform_buf"),
            size: core::mem::size_of::<ProbeParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let probe_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_gpu_buf"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let probe_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_staging_buf"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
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
            pack_bgl,
            pack_pipeline,
            pack_uniform_buf,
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
            lut_buf,
            lut_size: 2,
            lut_domain_min: [0.0; 3],
            lut_domain_max: [1.0; 3],
            has_lut: false,
            frame_cache: None,
            upload_scratch: Vec::new(),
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

        self.frame_cache = Some(CachedFrameTextures {
            width,
            height,
            format,
            y_view: y_tex.create_view(&Default::default()),
            y_tex,
            u_view: u_tex.create_view(&Default::default()),
            u_tex,
            v_view: v_tex.create_view(&Default::default()),
            v_tex,
            graded_storage_view: graded_tex.create_view(&Default::default()),
            graded_sample_view: graded_tex.create_view(&Default::default()),
            _graded_tex: graded_tex,
            reduce_num_wg,
            reduce_partial_buf,
            p010_gpu_buf,
            p010_staging_bufs: [mk_staging(0), mk_staging(1)],
            p010_byte_len,
        });
    }

    /// Uploads a decoded YUV frame into the cached `R16Uint` / `Rg16Uint` GPU textures.
    pub fn upload_frame(&mut self, frame: &DecodedYuvFrame) {
        self.ensure_frame_textures(frame.width, frame.height, frame.format);
        let (cw, ch) = frame.format.chroma_dimensions(frame.width, frame.height);

        // Borrow split fields safely
        let mut scratch = std::mem::take(&mut self.upload_scratch);
        {
            let cache = self.frame_cache.as_ref().unwrap();
            write_plane_aligned(
                &self.queue,
                &cache.y_tex,
                &frame.y_plane,
                frame.width,
                frame.height,
                2,
                &mut scratch,
            );

            let u_bpp = if frame.format.is_semi_planar() { 4 } else { 2 };
            write_plane_aligned(
                &self.queue,
                &cache.u_tex,
                &frame.u_plane,
                cw,
                ch,
                u_bpp,
                &mut scratch,
            );

            if !frame.format.is_semi_planar() {
                write_plane_aligned(
                    &self.queue,
                    &cache.v_tex,
                    &frame.v_plane,
                    cw,
                    ch,
                    2,
                    &mut scratch,
                );
            }
        }
        self.upload_scratch = scratch;
    }

    /// Re-runs the grading shader on the currently uploaded YUV frame (used when dragging sliders
    /// while paused without re-uploading YUV textures!).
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
        };
        self.queue
            .write_buffer(&self.grade_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade_bg"),
            layout: &self.grade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.grade_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cache.y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&cache.u_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&cache.v_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&cache.graded_storage_view),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grade_compute_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.grade_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(cache.width.div_ceil(16), cache.height.div_ceil(16), 1);
        Ok(())
    }

    /// Encodes the 256-bin PQ histogram + CTA-861.3 frame light level passes into `encoder`.
    pub fn encode_scopes_and_light_levels(&self, encoder: &mut wgpu::CommandEncoder, hist_stride: u32) -> anyhow::Result<()> {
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

        let hist_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hist_bg"),
            layout: &self.hist_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.hist_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cache.graded_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.hist_gpu_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hist_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hist_pipeline);
            cpass.set_bind_group(0, &hist_bg, &[]);
            let sw = cache.width.div_ceil(stride);
            let sh = cache.height.div_ceil(stride);
            cpass.dispatch_workgroups(sw.div_ceil(16), sh.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&self.hist_gpu_buf, 0, &self.hist_staging_buf, 0, 4096);

        // 2. Per-frame MaxCLL / MaxFALL reduction
        self.encode_light_level_reduction_only(encoder)?;
        Ok(())
    }

    /// Encodes only the fast 2-pass CTA-861.3 per-frame MaxCLL/MaxFALL reduction (`8 bytes` copy).
    pub fn encode_light_level_reduction_only(&self, encoder: &mut wgpu::CommandEncoder) -> anyhow::Result<()> {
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

        let reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce_bg"),
            layout: &self.reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.reduce_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cache.graded_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cache.reduce_partial_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.reduce_final_gpu_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reduce_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.reduce_wg_pipeline);
            cpass.set_bind_group(0, &reduce_bg, &[]);
            cpass.dispatch_workgroups(cache.width.div_ceil(32), cache.height.div_ceil(32), 1);

            cpass.set_pipeline(&self.reduce_final_pipeline);
            cpass.set_bind_group(0, &reduce_bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.reduce_final_gpu_buf,
            0,
            &self.reduce_staging_buf,
            0,
            8,
        );
        Ok(())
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

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe_bg"),
            layout: &self.probe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.probe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cache.graded_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.probe_gpu_buf.as_entire_binding(),
                },
            ],
        });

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
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.probe_gpu_buf, 0, &self.probe_staging_buf, 0, 16);
        self.queue.submit([enc.finish()]);

        let bytes = map_and_read_bytes(&self.device, &self.probe_staging_buf, 16)?;
        let rgba: &[f32] = bytemuck::cast_slice(&bytes);
        Ok([rgba[0], rgba[1], rgba[2]])
    }

    /// Encodes `pack_p010.wgsl` and copies into staging slot `slot_idx % 2` for double-buffered export.
    pub fn encode_pack_p010(&self, encoder: &mut wgpu::CommandEncoder, slot_idx: usize) -> anyhow::Result<usize> {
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

        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_bg"),
            layout: &self.pack_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.pack_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cache.graded_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cache.p010_gpu_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pack_p010_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pack_pipeline);
            cpass.set_bind_group(0, &pack_bg, &[]);
            cpass.dispatch_workgroups((even_w / 2).div_ceil(16), (even_h / 2).div_ceil(16), 1);
        }

        let staging = &cache.p010_staging_bufs[slot_idx & 1];
        encoder.copy_buffer_to_buffer(&cache.p010_gpu_buf, 0, staging, 0, cache.p010_byte_len as u64);
        Ok(cache.p010_byte_len)
    }

    /// Maps staging slot `slot_idx % 2` and passes the raw `P010LE` slice directly to `writer` without extra heap copies.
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
        {
            let view = slice
                .get_mapped_range()
                .context("Failed to get mapped P010 range")?;
            writer(&view[..cache.p010_byte_len])?;
        }
        staging.unmap();
        Ok(())
    }

    /// Renders the HDR `scRGB` video quad (if a frame is loaded) followed by the SDR-scaled `egui` UI texture
    /// onto `surface_view` (`Rgba16Float`).
    pub fn render_hdr_frame_and_ui(
        &self,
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

        let video_bg = self.frame_cache.as_ref().map(|cache| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("present_video_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.present_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&cache.graded_sample_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            })
        });

        let ui_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_ui_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.present_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(ui_rgba8_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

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

        if let Some(vbg) = &video_bg {
            rpass.set_pipeline(video_pipe);
            rpass.set_bind_group(0, vbg, &[]);
            rpass.draw(0..6, 0..1);
        }

        rpass.set_pipeline(ui_pipe);
        rpass.set_bind_group(0, &ui_bg, &[]);
        rpass.draw(0..3, 0..1);
        Ok(())
    }

    pub fn current_frame_dimensions(&self) -> Option<(u32, u32)> {
        self.frame_cache.as_ref().map(|c| (c.width, c.height))
    }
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

fn write_plane_aligned(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    tight_data: &[u8],
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    scratch: &mut Vec<u8>,
) {
    let row_bytes = (width * bytes_per_pixel) as usize;
    if height == 0 || row_bytes == 0 {
        return;
    }
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = row_bytes.div_ceil(align) * align;

    let upload_slice: &[u8] = if padded_row == row_bytes || height == 1 {
        tight_data
    } else {
        scratch.clear();
        scratch.resize(padded_row * (height as usize), 0);
        for y in 0..(height as usize) {
            let src = &tight_data[y * row_bytes..(y + 1) * row_bytes];
            scratch[y * padded_row..y * padded_row + row_bytes].copy_from_slice(src);
        }
        scratch.as_slice()
    };

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        upload_slice,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(if height == 1 {
                row_bytes as u32
            } else {
                padded_row as u32
            }),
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
