mod bottom_dock;
mod grading_dock;
mod histogram;
mod toolbar;
mod viewport;
mod widgets;

use egui::{Color32, CursorIcon, Frame, Pos2, Rect, RichText, Sense};
use headroom_gpu::GpuGradingEngine;

use crate::state::HeadroomState;

/// Calculated viewport placement and UV crop passed to `present.wgsl` each frame.
#[derive(Debug, Clone, Copy)]
pub struct ViewportRenderLayout {
    pub ndc_video_rect: [f32; 4],
    pub uv_video_rect: [f32; 4],
    pub nearest_filter: bool,
    pub clip_ceiling_nits: f32,
    pub shadow_crush_nits: f32,
}

/// Configures a subdued neutral colorist dark theme so surrounding UI never distracts HDR adaptation.
pub fn configure_colorist_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(20, 21, 24);
    visuals.window_fill = Color32::from_rgb(24, 25, 29);
    visuals.extreme_bg_color = Color32::from_rgb(12, 13, 15);
    visuals.faint_bg_color = Color32::from_rgb(28, 30, 35);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(28, 30, 35);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 41, 48);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 57, 68);
    visuals.widgets.active.bg_fill = Color32::from_rgb(70, 125, 210);
    visuals.selection.bg_fill = Color32::from_rgb(56, 110, 195);
    ctx.set_visuals(visuals);
}

/// Draws the entire Headroom UI and returns the `ViewportRenderLayout` for `present.wgsl`.
pub fn draw_ui(
    root_ui: &mut egui::Ui,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) -> ViewportRenderLayout {
    let ctx = root_ui.ctx().clone();
    let frame_dims = gpu.current_frame_dimensions();
    handle_keyboard_shortcuts(&ctx, state, gpu);

    toolbar::draw_top_toolbar(root_ui, state, gpu);
    grading_dock::draw_right_grading_dock(root_ui, state, gpu);
    state.sync_exported_states();
    bottom_dock::draw_bottom_dock(root_ui, state, gpu);

    // Transparent CentralPanel lets `Rgba16Float` scRGB HDR video render directly into the swapchain!
    let mut viewport_rect = Rect::NOTHING;
    let mut hover_pointer: Option<Pos2> = None;

    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(root_ui, |ui| {
            viewport_rect = ui.max_rect();

            if state.active_idx.is_none() {
                state.hovered_pixel = None;
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(
                            "Drop a Canon R6 II .MP4 clip or shoot folder here, or click Open Folder / Open Clip",
                        )
                        .size(16.0)
                        .color(Color32::from_gray(150)),
                    );
                });
                return;
            }

            let resp = ui.allocate_rect(viewport_rect, Sense::click_and_drag());
            let inner_avail = viewport_rect.shrink(8.0);
            let ppp = ctx.pixels_per_point().max(0.5);

            // `1` key jumps to 100% (1:1 video resolution to physical monitor pixels)
            if !ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Num1)) {
                state.set_zoom_100_pct();
            }

            // Double-click viewport resets Zoom & Pan to Fit
            if resp.double_clicked() {
                state.reset_zoom();
            }

            // Cursor-centered scroll-wheel zoom in physical monitor-pixel scale
            if resp.hovered() {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.1
                    && let Some((fw, fh)) = frame_dims
                {
                    let ptr = ui
                        .input(|i| i.pointer.hover_pos())
                        .unwrap_or_else(|| inner_avail.center());
                    viewport::apply_cursor_centered_zoom(
                        state,
                        inner_avail,
                        fw,
                        fh,
                        ppp,
                        ptr,
                        scroll_y,
                    );
                }
            }

            // Left-drag or Middle-drag pans whenever zoomed larger than the available viewport
            let middle_down = ui.input(|i| i.pointer.middle_down());
            let drag_delta = ui.input(|i| i.pointer.delta());
            if let Some((fw, fh)) = frame_dims {
                let cur_scale =
                    viewport::resolve_monitor_scale(state.zoom, inner_avail, fw, fh, ppp);
                let virt_w = ((fw as f32) * cur_scale / ppp).max(1.0);
                let virt_h = ((fh as f32) * cur_scale / ppp).max(1.0);
                let can_pan =
                    virt_w > inner_avail.width() + 0.5 || virt_h > inner_avail.height() + 0.5;

                if can_pan
                    && (resp.dragged() || (resp.hovered() && middle_down))
                    && drag_delta.length_sq() > 0.0
                {
                    state.pan_uv[0] -= drag_delta.x / virt_w;
                    state.pan_uv[1] -= drag_delta.y / virt_h;
                    viewport::clamp_pan_uv(&mut state.pan_uv, inner_avail, fw, fh, cur_scale, ppp);
                    ctx.set_cursor_icon(CursorIcon::Grabbing);
                } else if resp.hovered() && state.show_loupe {
                    ctx.set_cursor_icon(CursorIcon::Crosshair);
                }
            }

            if resp.hovered() {
                hover_pointer = ui.input(|i| i.pointer.hover_pos());
            }
        });

    let inner_avail = viewport_rect.shrink(8.0);
    let ppp = ctx.pixels_per_point().max(0.5);
    let (vis_rect, ndc_video_rect, uv_video_rect, nearest_filter, effective_scale) =
        viewport::compute_zoomed_viewport_mapping(
            ctx.content_rect(),
            inner_avail,
            frame_dims,
            state.zoom,
            &mut state.pan_uv,
            ppp,
        );
    state.effective_monitor_scale = effective_scale;

    // Map cursor position inside `vis_rect` to exact native video pixel `(px, py)`
    if let (Some(ptr), Some((fw, fh))) = (hover_pointer, frame_dims)
        && vis_rect.width() > 1.0
        && vis_rect.height() > 1.0
        && vis_rect.contains(ptr)
    {
        let rel_x = ((ptr.x - vis_rect.left()) / vis_rect.width()).clamp(0.0, 0.999999);
        let rel_y = ((ptr.y - vis_rect.top()) / vis_rect.height()).clamp(0.0, 0.999999);
        let u = uv_video_rect[0] + rel_x * (uv_video_rect[2] - uv_video_rect[0]);
        let v = uv_video_rect[1] + rel_y * (uv_video_rect[3] - uv_video_rect[1]);
        let px = ((u * fw as f32).floor() as u32).min(fw.saturating_sub(1));
        let py = ((v * fh as f32).floor() as u32).min(fh.saturating_sub(1));
        state.hovered_pixel = Some((px, py));
    } else {
        state.hovered_pixel = None;
    }

    let clip_ceiling_nits = state.active_clip_ceiling_nits();
    let shadow_crush_nits = state.active_shadow_crush_nits();

    // Draw HDR False Color Nit Legend in top-left of viewport when False Color is active
    if state.show_false_color && state.active_idx.is_some() {
        viewport::draw_false_color_legend(&ctx, inner_avail, clip_ceiling_nits);
    }

    // Draw Floating Cursor Pixel Loupe Tooltip when hovering video pixels
    if state.show_loupe
        && let (Some(ptr), Some(info)) = (hover_pointer, state.loupe_info)
        && state.hovered_pixel.is_some()
    {
        viewport::draw_floating_pixel_loupe(&ctx, viewport_rect, ptr, &info);
    }

    ViewportRenderLayout {
        ndc_video_rect,
        uv_video_rect,
        nearest_filter,
        clip_ceiling_nits,
        shadow_crush_nits,
    }
}

fn handle_keyboard_shortcuts(
    ctx: &egui::Context,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) {
    if ctx.egui_wants_keyboard_input() {
        return;
    }

    ctx.input(|i| {
        if i.key_pressed(egui::Key::Space) {
            state.toggle_play_pause();
        }
        if i.key_pressed(egui::Key::ArrowLeft) {
            state.step_frame(-1);
        }
        if i.key_pressed(egui::Key::ArrowRight) {
            state.step_frame(1);
        }
        if i.key_pressed(egui::Key::L) {
            state.show_loupe = !state.show_loupe;
        }
        if i.key_pressed(egui::Key::V) {
            state.show_false_color = !state.show_false_color;
        }
        if i.key_pressed(egui::Key::J) {
            let enable = !(state.show_shadow_clip && state.show_highlight_clip);
            state.show_shadow_clip = enable;
            state.show_highlight_clip = enable;
        }
        if !i.modifiers.ctrl && (i.key_pressed(egui::Key::F) || i.key_pressed(egui::Key::Num0)) {
            state.reset_zoom();
        }
        if i.key_pressed(egui::Key::I) {
            state.set_trim_in();
        }
        if i.key_pressed(egui::Key::O) {
            state.set_trim_out();
        }
        if i.modifiers.ctrl && i.key_pressed(egui::Key::C) {
            state.copy_active_grade();
        }
        if i.modifiers.ctrl && i.key_pressed(egui::Key::V) {
            state.paste_grade_to_selected(gpu);
        }
        if i.modifiers.ctrl && i.key_pressed(egui::Key::A) {
            for c in &mut state.clips {
                c.selected = true;
            }
        }
    });
}
