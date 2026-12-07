use std::sync::Arc;

use anyhow::Context;
use egui_wgpu::wgpu;
use headroom_gpu::GpuGradingEngine;
use winit::window::Window;

/// Owns the Windows 11 DX12 `Rgba16Float` (`scRGB`) swapchain, `GpuGradingEngine`,
/// offscreen `Rgba8Unorm` `egui` render target, and Windows DWM SDR white-level scale.
pub struct HdrWindowContext {
    pub window: Arc<Window>,
    pub surface: wgpu::Surface<'static>,
    pub surface_config: wgpu::SurfaceConfiguration,
    pub gpu: GpuGradingEngine,
    pub egui_renderer: egui_wgpu::Renderer,
    pub ui_tex: wgpu::Texture,
    pub ui_tex_view: wgpu::TextureView,
    /// `SDRWhiteLevel / 80 nits` (`2.5375` = `203 nits`).
    pub sdr_white_scale: f32,
    pub frame_index: u32,
}

impl HdrWindowContext {
    pub async fn new(window: Arc<Window>) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance
            .create_surface(Arc::clone(&window))
            .context("Failed to create DX12 wgpu surface")?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .context("Failed to request NVIDIA DX12 adapter")?;

        tracing::info!("Selected GPU adapter: {:?}", adapter.get_info());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("headroom_dx12_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: 8192,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .context("Failed to create DX12 device")?;

        let caps = surface.get_capabilities(&adapter);
        // Windows 11 26H2 with HDR enabled exposes `Rgba16Float` (`DXGI_FORMAT_R16G16B16A16_FLOAT` = linear scRGB)
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|&f| f == wgpu::TextureFormat::Rgba16Float)
            .unwrap_or(caps.formats[0]);

        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|&m| m == wgpu::CompositeAlphaMode::Opaque)
            .unwrap_or(caps.alpha_modes[0]);

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let color_space = if format == wgpu::TextureFormat::Rgba16Float {
            wgpu::SurfaceColorSpace::ExtendedSrgbLinear
        } else {
            wgpu::SurfaceColorSpace::Auto
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &surface_config);

        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            egui_wgpu::RendererOptions::default(),
        );
        let (ui_tex, ui_tex_view) = create_ui_offscreen_texture(&device, width, height);

        let gpu = GpuGradingEngine::new(device, queue, Some(format));
        let sdr_white_scale = query_windows_sdr_white_scale();

        Ok(Self {
            window,
            surface,
            surface_config,
            gpu,
            egui_renderer,
            ui_tex,
            ui_tex_view,
            sdr_white_scale,
            frame_index: 0,
        })
    }

    pub fn resize(&mut self, new_width: u32, new_height: u32) {
        if new_width == 0 || new_height == 0 {
            return;
        }
        if self.surface_config.width == new_width && self.surface_config.height == new_height {
            return;
        }
        self.surface_config.width = new_width;
        self.surface_config.height = new_height;
        self.surface.configure(&self.gpu.device, &self.surface_config);

        let (ui_tex, ui_tex_view) =
            create_ui_offscreen_texture(&self.gpu.device, new_width, new_height);
        self.ui_tex = ui_tex;
        self.ui_tex_view = ui_tex_view;
        self.sdr_white_scale = query_windows_sdr_white_scale();
    }

    pub fn refresh_sdr_white_scale(&mut self) {
        self.sdr_white_scale = query_windows_sdr_white_scale();
    }
}

fn create_ui_offscreen_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("egui_offscreen_rgba8"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

/// Queries Windows 11 DWM `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL` so `egui` panels
/// match the user's Windows HDR "SDR content brightness" slider (`1.0 scRGB = 80 nits`).
pub fn query_windows_sdr_white_scale() -> f32 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Devices::Display::{
            DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_HEADER,
            DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SDR_WHITE_LEVEL,
            DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
            QueryDisplayConfig,
        };

        unsafe {
            let mut num_paths: u32 = 0;
            let mut num_modes: u32 = 0;
            if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut num_paths, &mut num_modes)
                == 0
                && num_paths > 0
            {
                let mut paths = vec![core::mem::zeroed::<DISPLAYCONFIG_PATH_INFO>(); num_paths as usize];
                let mut modes = vec![core::mem::zeroed::<DISPLAYCONFIG_MODE_INFO>(); num_modes as usize];
                if QueryDisplayConfig(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut num_paths,
                    paths.as_mut_ptr(),
                    &mut num_modes,
                    modes.as_mut_ptr(),
                    core::ptr::null_mut(),
                ) == 0
                {
                    for path in paths.iter().take(num_paths as usize) {
                        let mut req = DISPLAYCONFIG_SDR_WHITE_LEVEL {
                            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                                size: core::mem::size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
                                adapterId: path.targetInfo.adapterId,
                                id: path.targetInfo.id,
                            },
                            SDRWhiteLevel: 0,
                        };
                        if DisplayConfigGetDeviceInfo(&mut req.header) == 0
                            && req.SDRWhiteLevel >= 1000
                        {
                            // 1000 == 80 nits (1.0 scRGB), 2538 ~= 203 nits
                            return (req.SDRWhiteLevel as f32 / 1000.0).clamp(1.0, 6.0);
                        }
                    }
                }
            }
        }
    }

    // Standard ITU-R BT.2408 HDR reference diffuse white: 203 nits / 80 nits = 2.5375
    203.0 / 80.0
}
