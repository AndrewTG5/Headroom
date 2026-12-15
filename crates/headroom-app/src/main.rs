#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod companion;
mod hdr_surface;
mod state;
mod ui;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui_wgpu::wgpu;
use headroom_gpu::PresentViewOptions;
use headroom_media::Waker;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::monitor::MonitorHandle;
use winit::window::{Theme, Window, WindowId};

use crate::hdr_surface::HdrWindowContext;
use crate::state::HeadroomState;

#[derive(Debug, Clone, Copy)]
enum AppWake {
    Redraw,
    RepaintAfter(Duration),
}

struct HeadroomApp {
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    hdr_ctx: Option<HdrWindowContext>,
    state: HeadroomState,
    initial_cli_path: Option<PathBuf>,
    repaint_after: Option<Instant>,
    last_monitor: Option<MonitorHandle>,
}

impl HeadroomApp {
    fn new(initial_cli_path: Option<PathBuf>, proxy: EventLoopProxy<AppWake>) -> Self {
        let egui_ctx = egui::Context::default();
        ui::configure_colorist_theme(&egui_ctx);

        let egui_proxy = proxy.clone();
        egui_ctx.set_request_repaint_callback(move |info| {
            let evt = if info.delay.is_zero() {
                AppWake::Redraw
            } else {
                AppWake::RepaintAfter(info.delay)
            };
            let _ = egui_proxy.send_event(evt);
        });

        let waker: Waker = Arc::new(move || {
            let _ = proxy.send_event(AppWake::Redraw);
        });

        Self {
            egui_ctx,
            egui_state: None,
            hdr_ctx: None,
            state: HeadroomState::new(Some(waker)),
            initial_cli_path,
            repaint_after: None,
            last_monitor: None,
        }
    }

    fn schedule_repaint_after(&mut self, delay: Duration) {
        schedule_repaint_after(&mut self.repaint_after, delay);
    }

    fn render_frame(&mut self) {
        let (Some(hdr), Some(egui_state)) = (&mut self.hdr_ctx, &mut self.egui_state) else {
            return;
        };

        self.state.tick(&self.egui_ctx, &mut hdr.gpu);

        let surface_tex = match hdr.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                let sz = hdr.window.inner_size();
                hdr.resize(sz.width, sz.height);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };

        let raw_input = egui_state.take_egui_input(&hdr.window);
        let state_ref = &mut self.state;
        let gpu_ref = &mut hdr.gpu;
        let mut vp_layout = ui::ViewportRenderLayout {
            ndc_video_rect: [0.0; 4],
            uv_video_rect: [0.0, 0.0, 1.0, 1.0],
            nearest_filter: false,
            clip_ceiling_nits: 1000.0,
            shadow_crush_nits: 0.005,
        };

        let full_output = self.egui_ctx.run_ui(raw_input, |root_ui| {
            vp_layout = ui::draw_ui(root_ui, state_ref, gpu_ref);
        });

        self.repaint_after = None;
        if let Some(vp_out) = full_output.viewport_output.get(&egui::ViewportId::ROOT) {
            schedule_repaint_after(&mut self.repaint_after, vp_out.repaint_delay);
        }

        // Apply any slider or hold-to-bypass changes immediately on this exact frame!
        self.state.regrade_if_needed(&mut hdr.gpu);
        self.state.pump_companion(&self.egui_ctx, &mut hdr.gpu);

        egui_state.handle_platform_output(&hdr.window, full_output.platform_output);

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [hdr.surface_config.width, hdr.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                hdr.egui_renderer
                    .update_texture(&hdr.gpu.device, &hdr.gpu.queue, *id, delta);
            }
        }

        let mut encoder = hdr
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headroom_frame_encoder"),
            });

        let user_cmd_bufs = hdr.egui_renderer.update_buffers(
            &hdr.gpu.device,
            &hdr.gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );

        // Pass 1: Render egui into offscreen Rgba8Unorm texture cleared to transparent (0,0,0,0)
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_offscreen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr.ui_tex_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            let mut static_pass = rpass.forget_lifetime();
            hdr.egui_renderer
                .render(&mut static_pass, &paint_jobs, &screen_desc);
        }

        // Pass 2: Render full-range scRGB HDR video + SDR-white-scaled UI onto Rgba16Float DX12 swapchain
        let surface_view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let present_opts = PresentViewOptions {
            ndc_video_rect: vp_layout.ndc_video_rect,
            uv_video_rect: vp_layout.uv_video_rect,
            sdr_white_scale: hdr.sdr_white_scale,
            show_zebras: self.state.show_zebras,
            zebra_nits: self.state.zebra_nits,
            show_false_color: self.state.show_false_color,
            show_shadow_clip: self.state.show_shadow_clip,
            show_highlight_clip: self.state.show_highlight_clip,
            clip_ceiling_nits: vp_layout.clip_ceiling_nits,
            shadow_crush_nits: vp_layout.shadow_crush_nits,
            nearest_filter: vp_layout.nearest_filter,
            frame_index: hdr.frame_index,
        };
        let _ = hdr.gpu.render_hdr_frame_and_ui(
            &mut encoder,
            &surface_view,
            &hdr.ui_tex_view,
            &present_opts,
        );
        hdr.frame_index = hdr.frame_index.wrapping_add(1);

        let mut all_bufs = user_cmd_bufs;
        all_bufs.push(encoder.finish());
        hdr.gpu.queue.submit(all_bufs);
        hdr.gpu.queue.present(surface_tex);

        for id in &full_output.textures_delta.free {
            hdr.egui_renderer.free_texture(id);
        }
    }
}

impl ApplicationHandler<AppWake> for HeadroomApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.hdr_ctx.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("Headroom — HDR Video Grading")
            .with_inner_size(LogicalSize::new(1520.0, 920.0))
            .with_min_inner_size(LogicalSize::new(1024.0, 640.0))
            .with_theme(Some(Theme::Dark));

        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                tracing::error!("Failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            event_loop,
            Some(window.scale_factor() as f32),
            Some(Theme::Dark),
            Some(8192),
        );

        match pollster::block_on(HdrWindowContext::new(Arc::clone(&window))) {
            Ok(mut hdr_ctx) => {
                self.last_monitor = hdr_ctx.window.current_monitor();
                if let Some(init_path) = self.initial_cli_path.take() {
                    self.state.open_path(&init_path, &mut hdr_ctx.gpu);
                }
                self.egui_state = Some(egui_state);
                self.hdr_ctx = Some(hdr_ctx);
                window.request_redraw();
            }
            Err(e) => {
                tracing::error!("Failed to initialize DX12 HDR context: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: AppWake) {
        match event {
            AppWake::Redraw => {
                if let Some(hdr) = &self.hdr_ctx {
                    hdr.window.request_redraw();
                }
            }
            AppWake::RepaintAfter(delay) => {
                self.schedule_repaint_after(delay);
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(egui_state), Some(hdr)) = (&mut self.egui_state, &self.hdr_ctx) {
            let resp = egui_state.on_window_event(&hdr.window, &event);
            if resp.repaint {
                hdr.window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(hdr) = &mut self.hdr_ctx {
                    hdr.resize(new_size.width, new_size.height);
                    hdr.window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(hdr) = &mut self.hdr_ctx {
                    self.last_monitor = hdr.window.current_monitor();
                    hdr.refresh_sdr_white_scale();
                    hdr.window.request_redraw();
                }
            }
            WindowEvent::Moved(_) => {
                if let Some(hdr) = &mut self.hdr_ctx {
                    let cur_mon = hdr.window.current_monitor();
                    if cur_mon != self.last_monitor {
                        self.last_monitor = cur_mon;
                        hdr.refresh_sdr_white_scale();
                        hdr.window.request_redraw();
                    }
                }
            }
            WindowEvent::DroppedFile(path) => {
                if let Some(hdr) = &mut self.hdr_ctx {
                    self.state.open_path(&path, &mut hdr.gpu);
                    hdr.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(hdr) = &self.hdr_ctx {
            if self.state.playing || self.state.needs_regrade {
                hdr.window.request_redraw();
                event_loop.set_control_flow(ControlFlow::Poll);
            } else if let Some(when) = self.repaint_after {
                if when <= Instant::now() {
                    self.repaint_after = None;
                    hdr.window.request_redraw();
                    event_loop.set_control_flow(ControlFlow::Poll);
                } else {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(when));
                }
            } else {
                // Idle: sleep completely until input, egui repaint request, or background media wakeup
                event_loop.set_control_flow(ControlFlow::Wait);
            }
        }
    }
}

fn schedule_repaint_after(slot: &mut Option<Instant>, delay: Duration) {
    if delay >= Duration::from_secs(3600) {
        return;
    }
    let target = Instant::now() + delay;
    *slot = Some(match *slot {
        Some(prev) => prev.min(target),
        None => target,
    });
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let initial_cli_path = std::env::args_os().nth(1).map(PathBuf::from);
    let event_loop = EventLoop::<AppWake>::with_user_event().build()?;
    let proxy = event_loop.create_proxy();
    let mut app = HeadroomApp::new(initial_cli_path, proxy);
    event_loop.run_app(&mut app)?;
    Ok(())
}
