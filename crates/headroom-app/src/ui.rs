use egui::{
    Align2, Area, Color32, CornerRadius, CursorIcon, FontId, Frame, Id, Margin, Mesh, Order, Pos2,
    Rect, RichText, Sense, Shape, Stroke, TextureId, Vec2,
};
use headroom_core::{
    GamutTier, GradeParams, InputColorProfile, MasteringDisplayPreset, PeakRolloff, PixelLoupeInfo,
    nits_to_pq,
};
use headroom_gpu::{GpuGradingEngine, ScopeSnapshot};
use headroom_media::PlayerCommand;

use crate::state::{ClipExportState, HeadroomState, ViewportZoom};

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

    draw_top_toolbar(root_ui, state, gpu);
    draw_right_grading_dock(root_ui, state, gpu);
    draw_bottom_dock(root_ui, state, gpu);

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
                    apply_cursor_centered_zoom(state, inner_avail, fw, fh, ppp, ptr, scroll_y);
                }
            }

            // Left-drag or Middle-drag pans whenever zoomed larger than the available viewport
            let middle_down = ui.input(|i| i.pointer.middle_down());
            let drag_delta = ui.input(|i| i.pointer.delta());
            if let Some((fw, fh)) = frame_dims {
                let cur_scale = resolve_monitor_scale(state.zoom, inner_avail, fw, fh, ppp);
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
                    clamp_pan_uv(&mut state.pan_uv, inner_avail, fw, fh, cur_scale, ppp);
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
        compute_zoomed_viewport_mapping(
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
        draw_false_color_legend(&ctx, inner_avail, clip_ceiling_nits);
    }

    // Draw Floating Cursor Pixel Loupe Tooltip when hovering video pixels
    if state.show_loupe
        && let (Some(ptr), Some(info)) = (hover_pointer, state.loupe_info)
        && state.hovered_pixel.is_some()
    {
        draw_floating_pixel_loupe(&ctx, viewport_rect, ptr, &info);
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
            state.playing = false;
            state.player.send(PlayerCommand::StepFrame(-1));
        }
        if i.key_pressed(egui::Key::ArrowRight) {
            state.playing = false;
            state.player.send(PlayerCommand::StepFrame(1));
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
        if i.key_pressed(egui::Key::I)
            && let Some(idx) = state.active_idx
        {
            let t = state.current_pts_sec;
            state.clips[idx].edit.trim_in_sec = Some(t);
            let tout = state.clips[idx].edit.trim_out_sec;
            state.player.send(PlayerCommand::SetTrim {
                trim_in_sec: Some(t),
                trim_out_sec: tout,
            });
        }
        if i.key_pressed(egui::Key::O)
            && let Some(idx) = state.active_idx
        {
            let t = state.current_pts_sec;
            state.clips[idx].edit.trim_out_sec = Some(t);
            let tin = state.clips[idx].edit.trim_in_sec;
            state.player.send(PlayerCommand::SetTrim {
                trim_in_sec: tin,
                trim_out_sec: Some(t),
            });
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

fn draw_top_toolbar(root_ui: &mut egui::Ui, state: &mut HeadroomState, gpu: &mut GpuGradingEngine) {
    let panel_frame = Frame::side_top_panel(root_ui.style()).inner_margin(Margin::symmetric(12, 7));
    egui::Panel::top("top_toolbar")
        .frame(panel_frame)
        .show(root_ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("HEADROOM")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(235, 180, 75)),
                );
                ui.separator();

                if ui.button("Open Clip...").clicked()
                    && let Some(file) = rfd::FileDialog::new()
                        .add_filter("Video Clips", &["MP4", "mp4", "MOV", "mov", "MKV", "mkv"])
                        .pick_file()
                {
                    state.open_path(&file, gpu);
                }

                if ui.button("Open Folder...").clicked()
                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                {
                    state.open_folder(&folder, gpu);
                }

                ui.separator();

                if ui
                    .add_enabled(state.active_idx.is_some(), egui::Button::new("Copy Grade"))
                    .on_hover_text("Copy current clip's grade (Ctrl+C)")
                    .clicked()
                {
                    state.copy_active_grade();
                }

                if ui
                    .add_enabled(
                        state.clipboard_grade.is_some() && !state.clips.is_empty(),
                        egui::Button::new("Paste Grade"),
                    )
                    .on_hover_text("Paste grade onto all selected clips in filmstrip (Ctrl+V)")
                    .clicked()
                {
                    state.paste_grade_to_selected(gpu);
                }

                if ui
                    .add_enabled(state.active_idx.is_some(), egui::Button::new("Reset Grade"))
                    .clicked()
                    && let Some(idx) = state.active_idx
                {
                    state.clips[idx].edit.grade = GradeParams::default();
                    gpu.set_lut(None);
                    state.needs_regrade = true;
                }

                ui.separator();

                ui.checkbox(&mut state.show_loupe, "Loupe")
                    .on_hover_text("Live Cursor Pixel Inspector (L)");
                ui.checkbox(&mut state.show_false_color, "False Color")
                    .on_hover_text("HDR Nit Heatmap Overlay (V)");
                ui.checkbox(&mut state.show_zebras, "Zebras");
                if state.show_zebras {
                    ui.add(
                        egui::DragValue::new(&mut state.zebra_nits)
                            .speed(25.0)
                            .range(100.0..=10000.0)
                            .suffix(" nits"),
                    );
                }

                if state.active_idx.is_some() {
                    ui.separator();
                    let pct = (state.effective_monitor_scale * 100.0).round();
                    let is_fit = state.zoom == ViewportZoom::Fit;
                    let is_100 = matches!(state.zoom, ViewportZoom::MonitorScale(s) if (s - 1.0).abs() < 0.005);

                    ui.label(
                        RichText::new(format!("{pct:.0}%"))
                            .monospace()
                            .size(12.0)
                            .color(Color32::from_gray(205)),
                    )
                    .on_hover_text("Video-to-monitor pixel scale (100% = 1:1 native video pixels on monitor)");

                    if ui
                        .selectable_label(is_fit, "Fit")
                        .on_hover_text("Fit video to viewport (Double-click / F / 0)")
                        .clicked()
                    {
                        state.reset_zoom();
                    }
                    if ui
                        .selectable_label(is_100, "100%")
                        .on_hover_text("1:1 native video resolution on monitor (1)")
                        .clicked()
                    {
                        state.set_zoom_100_pct();
                    }
                }

                if let Some(msg) = &state.status_message {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(msg).size(12.0).color(Color32::from_gray(175)));
                    });
                }
            });
        });
}

fn draw_right_grading_dock(
    root_ui: &mut egui::Ui,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) {
    let panel_frame =
        Frame::side_top_panel(root_ui.style()).inner_margin(Margin::symmetric(12, 10));
    egui::Panel::right("right_grading_dock")
        .resizable(false)
        .exact_size(350.0)
        .frame(panel_frame)
        .show(root_ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                // 1. HDR PQ Histogram & Frame Light Levels
                let active_rolloff_nits = state
                    .active_idx
                    .and_then(|i| state.clips[i].edit.grade.peak_rolloff.ceiling_nits());
                let zebra_marker = state.show_zebras.then_some(state.zebra_nits);
                let clip_ceiling_nits = state.active_clip_ceiling_nits();

                ui.label(RichText::new("HDR PQ Histogram").strong());
                draw_pq_histogram(
                    ui,
                    &state.scopes,
                    active_rolloff_nits,
                    zebra_marker,
                    clip_ceiling_nits,
                    &mut state.show_shadow_clip,
                    &mut state.show_highlight_clip,
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Frame Peak: {:>4.0} nits",
                            state.scopes.frame_peak_nits
                        ))
                        .monospace()
                        .size(11.5),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "FALL: {:>4.0} nits",
                                state.scopes.frame_avg_nits
                            ))
                            .monospace()
                            .size(11.5),
                        );
                    });
                });

                if let Some(idx) = state.active_idx {
                    let valid_meta = state.current_valid_measurement(idx);
                    ui.horizontal(|ui| {
                        match valid_meta {
                            Some(m) => {
                                let tag = if m.sampled { " (sampled)" } else { "" };
                                ui.label(
                                    RichText::new(format!(
                                        "Clip MaxCLL: {} | MaxFALL: {}{}",
                                        m.max_cll, m.max_fall, tag
                                    ))
                                    .size(11.5)
                                    .color(Color32::from_rgb(125, 215, 145)),
                                );
                            }
                            None => {
                                ui.label(
                                    RichText::new("Clip MaxCLL/FALL: auto on export")
                                        .size(11.5)
                                        .color(Color32::from_gray(145)),
                                );
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !state.export_banner.running,
                                    egui::Button::new("Measure Now").small(),
                                )
                                .clicked()
                            {
                                state.enqueue_measure_active();
                            }
                        });
                    });
                }

                ui.separator();

                // 2. Input Color Profile & 3D .cube LUT
                let Some(active_idx) = state.active_idx else {
                    ui.label(
                        RichText::new("Open a clip to adjust color grading and export.")
                            .color(Color32::from_gray(140)),
                    );
                    return;
                };

                let detected = state.clips[active_idx].info.detected_profile;
                let mut grade_changed = false;
                let mut picked_new_lut: Option<Option<std::path::PathBuf>> = None;
                let held_bypass_lut: bool;
                let held_bypass_pre: bool;
                let held_bypass_post: bool;

                {
                    let grade = &mut state.clips[active_idx].edit.grade;

                    let lut_active = grade.lut_path.is_some() && grade.lut_strength > 1e-4;
                    held_bypass_lut = section_header_with_bypass(
                        ui,
                        "Color Space & LUT",
                        "hold_bypass_lut",
                        lut_active,
                        "Hold to temporarily bypass the .cube LUT",
                    );
                    ui.add_space(2.0);

                    egui::ComboBox::from_label("Input Profile")
                        .selected_text(grade.input_profile.label(Some(detected)))
                        .width(200.0)
                        .show_ui(ui, |ui| {
                            for p in InputColorProfile::ALL {
                                if ui
                                    .selectable_value(
                                        &mut grade.input_profile,
                                        p,
                                        p.label(Some(detected)),
                                    )
                                    .changed()
                                {
                                    grade_changed = true;
                                }
                            }
                        });

                    let resolved = grade.input_profile.resolve(detected);
                    if resolved.is_clog3() && grade.lut_path.is_none() {
                        Frame::NONE
                            .fill(Color32::from_rgb(65, 48, 18))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(
                                        "C-Log 3 raw flat view — select a .cube LUT to transform to HDR PQ.",
                                    )
                                    .size(11.5)
                                    .color(Color32::from_rgb(245, 200, 110)),
                                );
                            });
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let lut_btn_label = format_lut_button_label(grade.lut_path.as_deref());
                        let mut lut_btn = ui.button(lut_btn_label);
                        if let Some(path) = grade.lut_path.as_ref() {
                            lut_btn = lut_btn.on_hover_text(path.to_string_lossy());
                        }

                        if lut_btn.clicked()
                            && let Some(cube) = rfd::FileDialog::new()
                                .add_filter("3D/1D Cube LUT", &["cube", "CUBE"])
                                .pick_file()
                        {
                            picked_new_lut = Some(Some(cube));
                        }

                        if grade.lut_path.is_some() && ui.small_button("Clear").clicked() {
                            picked_new_lut = Some(None);
                        }
                    });

                    if grade.lut_path.is_some() {
                        grade_changed |= gradient_grade_slider(
                            ui,
                            "LUT Strength",
                            &mut grade.lut_strength,
                            0.0..=1.0,
                            1.0,
                            "%",
                            100.0,
                            SliderGradient::Tonal,
                        );
                    }

                    ui.separator();

                    // 3. Pre-LUT Scene-Linear Adjustments
                    let pre_active = grade.wb_temp.abs() > 1e-4
                        || grade.wb_tint.abs() > 1e-4
                        || grade.exposure_ev.abs() > 1e-4;
                    held_bypass_pre = section_header_with_bypass(
                        ui,
                        "Pre-LUT (Scene Linear)",
                        "hold_bypass_pre",
                        pre_active,
                        "Hold to temporarily bypass Pre-LUT adjustments",
                    );
                    ui.add_space(2.0);
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Temp",
                        &mut grade.wb_temp,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Temp,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Tint",
                        &mut grade.wb_tint,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Tint,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Exposure",
                        &mut grade.exposure_ev,
                        -5.0..=5.0,
                        0.0,
                        " EV",
                        1.0,
                        SliderGradient::Tonal,
                    );

                    ui.separator();

                    // 4. Post-LUT HDR BT.2020 Trim Adjustments
                    let post_active = grade.contrast.abs() > 1e-4
                        || grade.highlights.abs() > 1e-4
                        || grade.shadows.abs() > 1e-4
                        || grade.blacks.abs() > 1e-4
                        || grade.vibrance.abs() > 1e-4
                        || grade.saturation.abs() > 1e-4
                        || grade.peak_rolloff != PeakRolloff::Off;
                    held_bypass_post = section_header_with_bypass(
                        ui,
                        "Post-LUT (HDR BT.2020)",
                        "hold_bypass_post",
                        post_active,
                        "Hold to temporarily bypass Post-LUT adjustments",
                    );
                    ui.add_space(2.0);
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Contrast",
                        &mut grade.contrast,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Tonal,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Highlights",
                        &mut grade.highlights,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Tonal,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Shadows",
                        &mut grade.shadows,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Tonal,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Blacks",
                        &mut grade.blacks,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Tonal,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Vibrance",
                        &mut grade.vibrance,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Chroma,
                    );
                    grade_changed |= gradient_grade_slider(
                        ui,
                        "Saturation",
                        &mut grade.saturation,
                        -100.0..=100.0,
                        0.0,
                        "",
                        1.0,
                        SliderGradient::Chroma,
                    );

                    ui.add_space(3.0);
                    egui::ComboBox::from_label("Highlight Roll-off")
                        .selected_text(grade.peak_rolloff.label())
                        .width(180.0)
                        .show_ui(ui, |ui| {
                            for preset in PeakRolloff::ALL {
                                if ui
                                    .selectable_value(
                                        &mut grade.peak_rolloff,
                                        preset,
                                        preset.label(),
                                    )
                                    .changed()
                                {
                                    grade_changed = true;
                                }
                            }
                        });
                }

                let bypass_changed = state.bypass_lut != held_bypass_lut
                    || state.bypass_pre_lut != held_bypass_pre
                    || state.bypass_post_lut != held_bypass_post;
                if bypass_changed {
                    state.bypass_lut = held_bypass_lut;
                    state.bypass_pre_lut = held_bypass_pre;
                    state.bypass_post_lut = held_bypass_post;
                    state.needs_regrade = true;
                }

                if let Some(new_lut) = picked_new_lut {
                    state.apply_lut_to_active(new_lut, gpu);
                } else if grade_changed {
                    state.needs_regrade = true;
                }

                ui.separator();

                // 5. Export & Batch Queue (AV1 10-bit P7 UHQ QVBR-24 2pass-full + Opus 320k)
                ui.label(RichText::new("Export (AV1 10-bit UHQ + Opus 320k)").strong());
                ui.add_space(3.0);

                ui.horizontal(|ui| {
                    let dir_str = state.settings.export_dir.to_string_lossy();
                    ui.label(
                        RichText::new(format!("Folder: {dir_str}"))
                            .size(11.5)
                            .color(Color32::from_gray(190)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Choose Folder...").clicked()
                            && let Some(dir) = rfd::FileDialog::new()
                                .set_directory(&state.settings.export_dir)
                                .pick_folder()
                        {
                            state.settings.export_dir = dir;
                            state.settings.save();
                        }
                    });
                });

                egui::ComboBox::from_label("Mastering Display")
                    .selected_text(state.settings.mastering_display.label())
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for md in MasteringDisplayPreset::ALL {
                            if ui
                                .selectable_value(
                                    &mut state.settings.mastering_display,
                                    md,
                                    md.label(),
                                )
                                .changed()
                            {
                                state.settings.save();
                            }
                        }
                    });

                if ui
                    .checkbox(
                        &mut state.settings.fast_sampled_maxcll,
                        "Fast sampled MaxCLL scan (long clips)",
                    )
                    .changed()
                {
                    state.settings.save();
                }

                ui.add_space(6.0);

                if state.export_banner.running {
                    let b = &state.export_banner;
                    ui.label(
                        RichText::new(format!(
                            "[{}/{}] {} — {}",
                            b.queue_index + 1,
                            b.queue_total.max(1),
                            b.clip_name,
                            b.phase
                        ))
                        .size(11.5),
                    );
                    let bar_text = if b.fps > 0.1 {
                        format!("{:>3.0}% ({:.1} fps)", b.fraction * 100.0, b.fps)
                    } else {
                        format!("{:>3.0}%", b.fraction * 100.0)
                    };
                    ui.add(egui::ProgressBar::new(b.fraction).text(bar_text));
                    if ui.button("Cancel Export").clicked() {
                        state.exporter.cancel_active();
                    }
                } else {
                    let selected = state.selected_indices();
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Export Current Clip").strong())
                                    .fill(Color32::from_rgb(48, 105, 185)),
                            )
                            .clicked()
                        {
                            state.enqueue_export_indices(vec![active_idx]);
                        }

                        let batch_indices = if selected.len() > 1 {
                            selected
                        } else {
                            (0..state.clips.len()).collect()
                        };
                        if state.clips.len() > 1
                            && ui
                                .button(format!("Batch Export ({})", batch_indices.len()))
                                .clicked()
                        {
                            state.enqueue_export_indices(batch_indices);
                        }
                    });
                }
            });
        });
}

fn draw_bottom_dock(root_ui: &mut egui::Ui, state: &mut HeadroomState, gpu: &mut GpuGradingEngine) {
    let dock_height = if state.clips.len() > 1 { 184.0 } else { 68.0 };
    let panel_frame = Frame::side_top_panel(root_ui.style()).inner_margin(Margin::symmetric(14, 8));
    egui::Panel::bottom("bottom_dock")
        .resizable(false)
        .exact_size(dock_height)
        .frame(panel_frame)
        .show(root_ui, |ui| {
            // 1. Scrub & Trim Controls
            if let Some(idx) = state.active_idx {
                let dur = state.clips[idx].info.duration_sec.max(0.01);
                let fps = state.clips[idx].info.fps();
                let tin = state.clips[idx].edit.trim_in_sec;
                let tout = state.clips[idx].edit.trim_out_sec;

                draw_scrub_and_trim_bar(ui, state.current_pts_sec, dur, tin, tout, |new_t| {
                    state.seek_to(new_t);
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let play_label = if state.playing { "Pause" } else { "Play" };
                    if ui.button(play_label).clicked() {
                        state.toggle_play_pause();
                    }
                    if ui
                        .small_button("|<")
                        .on_hover_text("Previous frame (Left)")
                        .clicked()
                    {
                        state.playing = false;
                        state.player.send(PlayerCommand::StepFrame(-1));
                    }
                    if ui
                        .small_button(">|")
                        .on_hover_text("Next frame (Right)")
                        .clicked()
                    {
                        state.playing = false;
                        state.player.send(PlayerCommand::StepFrame(1));
                    }

                    ui.separator();

                    if ui
                        .small_button("[ Set In")
                        .on_hover_text("Mark Trim In (I)")
                        .clicked()
                    {
                        let t = state.current_pts_sec;
                        state.clips[idx].edit.trim_in_sec = Some(t);
                        let cur_out = state.clips[idx].edit.trim_out_sec;
                        state.player.send(PlayerCommand::SetTrim {
                            trim_in_sec: Some(t),
                            trim_out_sec: cur_out,
                        });
                    }
                    if ui
                        .small_button("Set Out ]")
                        .on_hover_text("Mark Trim Out (O)")
                        .clicked()
                    {
                        let t = state.current_pts_sec;
                        state.clips[idx].edit.trim_out_sec = Some(t);
                        let cur_in = state.clips[idx].edit.trim_in_sec;
                        state.player.send(PlayerCommand::SetTrim {
                            trim_in_sec: cur_in,
                            trim_out_sec: Some(t),
                        });
                    }
                    if (tin.is_some() || tout.is_some()) && ui.small_button("Clear Trim").clicked()
                    {
                        state.clips[idx].edit.trim_in_sec = None;
                        state.clips[idx].edit.trim_out_sec = None;
                        state.player.send(PlayerCommand::SetTrim {
                            trim_in_sec: None,
                            trim_out_sec: None,
                        });
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let c = &state.clips[idx].info;
                        ui.label(
                            RichText::new(format!(
                                "{} / {}  ({}x{} {:.2}p {})",
                                format_timecode(state.current_pts_sec, fps),
                                format_timecode(dur, fps),
                                c.width,
                                c.height,
                                fps,
                                c.detected_profile.label()
                            ))
                            .monospace()
                            .size(11.5)
                            .color(Color32::from_gray(175)),
                        );
                    });
                });
            }

            // 2. Folder Filmstrip with Async HDR-Tonemapped Video Thumbnails
            if state.clips.len() > 1 {
                ui.separator();
                let mut clicked_clip: Option<(usize, bool, bool)> = None;
                egui::ScrollArea::horizontal()
                    .id_salt("filmstrip_scroll")
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for (i, clip) in state.clips.iter().enumerate() {
                                let is_active = state.active_idx == Some(i);
                                let bg = if is_active {
                                    Color32::from_rgb(32, 46, 68)
                                } else if clip.selected {
                                    Color32::from_rgb(28, 36, 52)
                                } else {
                                    Color32::from_rgb(18, 20, 24)
                                };
                                let border = if is_active {
                                    Stroke::new(2.0, Color32::from_rgb(235, 180, 75))
                                } else if clip.selected {
                                    Stroke::new(1.5, Color32::from_rgb(95, 150, 225))
                                } else {
                                    Stroke::new(1.0, Color32::from_gray(46))
                                };

                                let (rect, resp) =
                                    ui.allocate_exact_size(Vec2::new(158.0, 92.0), Sense::click());
                                let painter = ui.painter_at(rect);
                                painter.rect_filled(rect, CornerRadius::same(5), bg);

                                // Render 16:9 tone-mapped video thumbnail if ready
                                let inner_rect = rect.shrink(1.5);
                                if let Some(tex) = &clip.thumbnail {
                                    let tex_sz = tex.resolution_vec2();
                                    let aspect = (tex_sz.x / tex_sz.y.max(1.0)).max(0.1);
                                    let avail_aspect = inner_rect.width() / inner_rect.height();
                                    let img_rect = if avail_aspect > aspect {
                                        let w = inner_rect.height() * aspect;
                                        Rect::from_center_size(
                                            inner_rect.center(),
                                            Vec2::new(w, inner_rect.height()),
                                        )
                                    } else {
                                        let h = inner_rect.width() / aspect;
                                        Rect::from_center_size(
                                            inner_rect.center(),
                                            Vec2::new(inner_rect.width(), h),
                                        )
                                    };
                                    painter.image(
                                        tex.id(),
                                        img_rect,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                } else {
                                    painter.text(
                                        inner_rect.center() - Vec2::new(0.0, 8.0),
                                        Align2::CENTER_CENTER,
                                        "Loading...",
                                        FontId::proportional(10.5),
                                        Color32::from_gray(95),
                                    );
                                }

                                // Top-left profile badge pill (`HDR PQ` / `C-Log 3`)
                                let prof_short = if clip.info.detected_profile.is_clog3() {
                                    "C-Log 3"
                                } else {
                                    "HDR PQ"
                                };
                                let badge_rect = Rect::from_min_size(
                                    rect.left_top() + Vec2::new(5.0, 5.0),
                                    Vec2::new(48.0, 15.0),
                                );
                                painter.rect_filled(
                                    badge_rect,
                                    CornerRadius::same(3),
                                    Color32::from_rgba_unmultiplied(12, 13, 16, 200),
                                );
                                painter.text(
                                    badge_rect.center(),
                                    Align2::CENTER_CENTER,
                                    prof_short,
                                    FontId::proportional(9.5),
                                    Color32::from_gray(220),
                                );

                                // Top-right export status badge
                                let (status_str, status_col, hover_detail) =
                                    match &clip.export_state {
                                        ClipExportState::Idle => ("", Color32::TRANSPARENT, None),
                                        ClipExportState::Queued => {
                                            ("Queued", Color32::from_rgb(235, 195, 100), None)
                                        }
                                        ClipExportState::Done(p) => (
                                            "Exported",
                                            Color32::from_rgb(115, 225, 140),
                                            Some(format!("Exported to {}", p.display())),
                                        ),
                                        ClipExportState::Failed(err) => (
                                            "Failed",
                                            Color32::from_rgb(240, 95, 95),
                                            Some(format!("Export error: {err}")),
                                        ),
                                    };
                                if !status_str.is_empty() {
                                    let st_rect = Rect::from_min_size(
                                        Pos2::new(rect.right() - 56.0, rect.top() + 5.0),
                                        Vec2::new(51.0, 15.0),
                                    );
                                    painter.rect_filled(
                                        st_rect,
                                        CornerRadius::same(3),
                                        Color32::from_rgba_unmultiplied(12, 13, 16, 210),
                                    );
                                    painter.text(
                                        st_rect.center(),
                                        Align2::CENTER_CENTER,
                                        status_str,
                                        FontId::proportional(9.5),
                                        status_col,
                                    );
                                }

                                // Translucent dark bottom footer strip for filename + Graded/Trim indicators
                                let footer_rect = Rect::from_min_max(
                                    Pos2::new(rect.left() + 1.0, rect.bottom() - 22.0),
                                    Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
                                );
                                painter.rect_filled(
                                    footer_rect,
                                    CornerRadius {
                                        nw: 0,
                                        ne: 0,
                                        sw: 4,
                                        se: 4,
                                    },
                                    Color32::from_rgba_unmultiplied(10, 11, 14, 215),
                                );

                                painter.text(
                                    Pos2::new(footer_rect.left() + 6.0, footer_rect.center().y),
                                    Align2::LEFT_CENTER,
                                    &clip.info.file_name,
                                    FontId::proportional(11.0),
                                    Color32::from_gray(235),
                                );

                                // Small indicator dots on bottom-right for Graded (amber) and Trim (blue)
                                let mut dot_x = footer_rect.right() - 8.0;
                                if clip.edit.has_trim(clip.info.duration_sec) {
                                    painter.circle_filled(
                                        Pos2::new(dot_x, footer_rect.center().y),
                                        3.2,
                                        Color32::from_rgb(90, 165, 245),
                                    );
                                    dot_x -= 9.0;
                                }
                                if clip.edit.grade.is_modified() {
                                    painter.circle_filled(
                                        Pos2::new(dot_x, footer_rect.center().y),
                                        3.2,
                                        Color32::from_rgb(240, 180, 65),
                                    );
                                }

                                // Card frame border on top
                                painter.rect_stroke(
                                    rect,
                                    CornerRadius::same(5),
                                    border,
                                    egui::StrokeKind::Inside,
                                );

                                let resp = if let Some(tip) = hover_detail {
                                    resp.on_hover_text(tip)
                                } else {
                                    resp
                                };

                                if resp.clicked() {
                                    let mods = ui.input(|inp| inp.modifiers);
                                    clicked_clip = Some((i, mods.ctrl, mods.shift));
                                }
                            }
                        });
                    });

                if let Some((idx, ctrl, shift)) = clicked_clip {
                    if shift && let Some(anchor) = state.active_idx {
                        let lo = anchor.min(idx);
                        let hi = anchor.max(idx);
                        for j in lo..=hi {
                            state.clips[j].selected = true;
                        }
                        state.select_active_clip(idx, gpu);
                    } else if ctrl {
                        state.clips[idx].selected = !state.clips[idx].selected;
                        if state.clips[idx].selected {
                            state.select_active_clip(idx, gpu);
                        }
                    } else {
                        for c in &mut state.clips {
                            c.selected = false;
                        }
                        state.select_active_clip(idx, gpu);
                    }
                }
            }
        });
}

fn draw_floating_pixel_loupe(
    ctx: &egui::Context,
    viewport_rect: Rect,
    cursor_pos: Pos2,
    info: &PixelLoupeInfo,
) {
    let box_w = 138.0_f32;
    let box_h = 48.0_f32;
    let offset = Vec2::new(13.0, 13.0);

    let x = if cursor_pos.x + offset.x + box_w > viewport_rect.right() - 4.0 {
        (cursor_pos.x - offset.x - box_w).max(viewport_rect.left() + 4.0)
    } else {
        cursor_pos.x + offset.x
    };
    let y = if cursor_pos.y + offset.y + box_h > viewport_rect.bottom() - 4.0 {
        (cursor_pos.y - offset.y - box_h).max(viewport_rect.top() + 4.0)
    } else {
        cursor_pos.y + offset.y
    };

    Area::new(Id::unique("pixel_loupe_tooltip"))
        .order(Order::Tooltip)
        .fixed_pos(Pos2::new(x, y))
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 13, 17, 224))
                .stroke(Stroke::new(0.8, Color32::from_gray(56)))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(5, 3))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 1.0);

                    // Line 1: [swatch] Y nits | EV vs 18% | Gamut tier
                    ui.horizontal(|ui| {
                        let (sw_rect, _) =
                            ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                        let [sr, sg, sb] = info.srgb_swatch;
                        ui.painter().rect_filled(
                            sw_rect,
                            CornerRadius::same(1),
                            Color32::from_rgb(sr, sg, sb),
                        );

                        let stops_str = if info.luma_nits < 0.001 {
                            "-inf".to_owned()
                        } else {
                            format!("{:+.1} EV  ", info.stops_vs_18pct_grey)
                        };
                        let y_str = if info.luma_nits >= 100.0 {
                            format!("{:.0}n", info.luma_nits)
                        } else {
                            format!("{:.1}n", info.luma_nits)
                        };
                        ui.label(
                            RichText::new(format!("{y_str} {stops_str}"))
                                .monospace()
                                .size(11.0)
                                .color(Color32::from_gray(236)),
                        );

                        let gamut_fg = match info.gamut_tier {
                            GamutTier::Rec709 => Color32::from_rgb(130, 215, 155),
                            GamutTier::DciP3 => Color32::from_rgb(115, 200, 250),
                            GamutTier::Bt2020 => Color32::from_rgb(248, 185, 80),
                        };
                        ui.label(
                            RichText::new(info.gamut_tier.label())
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(gamut_fg),
                        );
                    });

                    // Line 2: Compact RGB nits
                    let fmt_n = |v: f32| -> String {
                        if v >= 100.0 {
                            format!("{:.0}", v)
                        } else {
                            format!("{:.1}", v)
                        }
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("R{}n", fmt_n(info.rgb_nits[0])))
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(238, 110, 110)),
                        );
                        ui.label(
                            RichText::new(format!("G{}n", fmt_n(info.rgb_nits[1])))
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(110, 225, 128)),
                        );
                        ui.label(
                            RichText::new(format!("B{}n", fmt_n(info.rgb_nits[2])))
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(120, 170, 250)),
                        );
                    });
                });
        });
}

fn draw_false_color_legend(ctx: &egui::Context, viewport_rect: Rect, ceiling_nits: f32) {
    let pos = viewport_rect.left_top() + Vec2::new(10.0, 10.0);
    let orange_start = if ceiling_nits <= 1050.0 { 750 } else { 1000 };
    let ceil_int = ceiling_nits.round() as u32;

    let bands: [(Color32, String); 9] = [
        (
            Color32::from_rgb(235, 45, 45),
            format!(">= {ceil_int} nits (Clip)"),
        ),
        (
            Color32::from_rgb(235, 130, 35),
            format!("{orange_start}..{ceil_int} nits"),
        ),
        (
            Color32::from_rgb(230, 210, 50),
            format!("240..{orange_start} nits"),
        ),
        (
            Color32::from_rgb(55, 200, 220),
            "175..240 nits (203n SDR)".to_owned(),
        ),
        (Color32::from_rgb(155, 155, 160), "90..175 nits".to_owned()),
        (
            Color32::from_rgb(215, 125, 155),
            "50..90 nits (~70n Skin)".to_owned(),
        ),
        (
            Color32::from_rgb(55, 185, 85),
            "25..50 nits (36.5n 18%)".to_owned(),
        ),
        (
            Color32::from_rgb(45, 115, 215),
            "0.02..5 nits (Shadows)".to_owned(),
        ),
        (
            Color32::from_rgb(135, 45, 195),
            "< 0.02 nits (Crush)".to_owned(),
        ),
    ];

    Area::new(Id::unique("false_color_legend"))
        .order(Order::Foreground)
        .fixed_pos(pos)
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 13, 16, 218))
                .stroke(Stroke::new(1.0, Color32::from_gray(52)))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("HDR False Color")
                            .strong()
                            .size(10.5)
                            .color(Color32::from_gray(215)),
                    );
                    ui.add_space(2.0);
                    for (col, label) in &bands {
                        ui.horizontal(|ui| {
                            let (sw, _) =
                                ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                            ui.painter().rect_filled(sw, CornerRadius::same(2), *col);
                            ui.label(
                                RichText::new(label)
                                    .monospace()
                                    .size(9.8)
                                    .color(Color32::from_gray(205)),
                            );
                        });
                    }
                });
        });
}

fn draw_scrub_and_trim_bar<F: FnOnce(f64)>(
    ui: &mut egui::Ui,
    current_sec: f64,
    duration_sec: f64,
    trim_in_sec: Option<f64>,
    trim_out_sec: Option<f64>,
    on_seek: F,
) {
    let desired = Vec2::new(ui.available_width(), 18.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    let track = Rect::from_min_max(
        Pos2::new(rect.left(), rect.center().y - 3.0),
        Pos2::new(rect.right(), rect.center().y + 3.0),
    );
    painter.rect_filled(track, CornerRadius::same(3), Color32::from_rgb(42, 45, 52));

    let in_f = (trim_in_sec.unwrap_or(0.0) / duration_sec).clamp(0.0, 1.0) as f32;
    let out_f = (trim_out_sec.unwrap_or(duration_sec) / duration_sec).clamp(0.0, 1.0) as f32;
    if trim_in_sec.is_some() || trim_out_sec.is_some() {
        let trim_rect = Rect::from_min_max(
            Pos2::new(egui::lerp(track.left()..=track.right(), in_f), track.top()),
            Pos2::new(
                egui::lerp(track.left()..=track.right(), out_f),
                track.bottom(),
            ),
        );
        painter.rect_filled(
            trim_rect,
            CornerRadius::same(2),
            Color32::from_rgb(70, 125, 195),
        );
        for boundary_f in [in_f, out_f] {
            let bx = egui::lerp(track.left()..=track.right(), boundary_f);
            painter.line_segment(
                [
                    Pos2::new(bx, rect.top() + 1.0),
                    Pos2::new(bx, rect.bottom() - 1.0),
                ],
                Stroke::new(2.0, Color32::from_rgb(235, 180, 75)),
            );
        }
    }

    let pos_f = (current_sec / duration_sec).clamp(0.0, 1.0) as f32;
    let px = egui::lerp(track.left()..=track.right(), pos_f);
    painter.circle_filled(Pos2::new(px, rect.center().y), 6.5, Color32::from_gray(235));

    if (resp.clicked() || resp.dragged())
        && let Some(pointer) = resp.interact_pointer_pos()
    {
        let f = ((pointer.x - track.left()) / track.width().max(1.0)).clamp(0.0, 1.0);
        on_seek(f64::from(f) * duration_sec);
    }
}

fn draw_pq_histogram(
    ui: &mut egui::Ui,
    scopes: &ScopeSnapshot,
    rolloff_ceiling_nits: Option<f32>,
    zebra_threshold_nits: Option<f32>,
    clip_ceiling_nits: f32,
    show_shadow_clip: &mut bool,
    show_highlight_clip: &mut bool,
) {
    let desired = Vec2::new(ui.available_width(), 132.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 13, 16));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_gray(42)),
        egui::StrokeKind::Inside,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 5.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 5.0, rect.bottom() - 14.0),
    );

    // 1. Standard PQ Nit Gridlines (100, 203, 1k, 4k, 10k)
    for (nits, label) in [
        (100.0_f32, "100"),
        (203.0, "203"),
        (1000.0, "1k"),
        (4000.0, "4k"),
        (10000.0, "10k"),
    ] {
        let pq_x = nits_to_pq(nits);
        let x = egui::lerp(plot.left()..=plot.right(), pq_x);
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 130, 150, 48)),
        );
        let align = if nits >= 9000.0 {
            Align2::RIGHT_BOTTOM
        } else {
            Align2::CENTER_BOTTOM
        };
        painter.text(
            Pos2::new(x, rect.bottom() - 1.0),
            align,
            label,
            FontId::monospace(9.5),
            Color32::from_gray(135),
        );
    }

    // 2. Translucent Filled Curves + Crisp Lines
    let max_count = scopes.r_bins[1..255]
        .iter()
        .chain(&scopes.g_bins[1..255])
        .chain(&scopes.b_bins[1..255])
        .chain(&scopes.luma_bins[1..255])
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    let log_denom = (1.0 + max_count).ln().max(1.0);

    let draw_filled_channel = |bins: &[u32; 256], fill_col: Color32, stroke: Stroke| {
        let mut pts = Vec::with_capacity(256);
        let mut mesh = Mesh::with_texture(TextureId::default());
        let base_col = Color32::from_rgba_unmultiplied(fill_col.r(), fill_col.g(), fill_col.b(), 8);

        for (i, &c) in bins.iter().enumerate() {
            let fx = i as f32 / 255.0;
            let fy = (((1.0 + c as f32).ln()) / log_denom).clamp(0.0, 1.0);
            let x = egui::lerp(plot.left()..=plot.right(), fx);
            let y = egui::lerp(plot.bottom()..=plot.top(), fy);
            pts.push(Pos2::new(x, y));

            mesh.colored_vertex(Pos2::new(x, y), fill_col);
            mesh.colored_vertex(Pos2::new(x, plot.bottom()), base_col);
        }
        for i in 0..255_u32 {
            let b = i * 2;
            mesh.add_triangle(b, b + 1, b + 2);
            mesh.add_triangle(b + 1, b + 3, b + 2);
        }
        painter.add(Shape::mesh(mesh));
        painter.add(Shape::line(pts, stroke));
    };

    draw_filled_channel(
        &scopes.r_bins,
        Color32::from_rgba_unmultiplied(235, 65, 65, 42),
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(240, 80, 80, 200)),
    );
    draw_filled_channel(
        &scopes.g_bins,
        Color32::from_rgba_unmultiplied(65, 220, 95, 38),
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(80, 230, 110, 200)),
    );
    draw_filled_channel(
        &scopes.b_bins,
        Color32::from_rgba_unmultiplied(75, 140, 250, 42),
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(90, 155, 255, 200)),
    );
    draw_filled_channel(
        &scopes.luma_bins,
        Color32::from_rgba_unmultiplied(225, 225, 235, 26),
        Stroke::new(1.3, Color32::from_rgba_unmultiplied(235, 235, 240, 215)),
    );

    // 3. Subtle Vertical Markers for Active Highlight Roll-off Ceiling & Zebra Threshold
    if let Some(roll_nits) = rolloff_ceiling_nits {
        let rx = egui::lerp(plot.left()..=plot.right(), nits_to_pq(roll_nits));
        let col = Color32::from_rgba_unmultiplied(245, 185, 70, 175);
        draw_dashed_vline(&painter, rx, plot.top() - 4.0, plot.bottom(), col);
        painter.text(
            Pos2::new(rx - 2.0, rect.top() + 3.0),
            Align2::RIGHT_TOP,
            "Roll",
            FontId::monospace(8.8),
            col,
        );
    }
    if let Some(zeb_nits) = zebra_threshold_nits {
        let zx = egui::lerp(plot.left()..=plot.right(), nits_to_pq(zeb_nits));
        let col = Color32::from_rgba_unmultiplied(245, 95, 95, 175);
        draw_dashed_vline(&painter, zx, plot.top() - 4.0, plot.bottom(), col);
        painter.text(
            Pos2::new(zx + 2.0, rect.top() + 3.0),
            Align2::LEFT_TOP,
            "Zeb",
            FontId::monospace(8.8),
            col,
        );
    }

    // 4. Lightroom-Style Clickable Clipping Triangles in Top-Left & Top-Right Corners
    let shadow_r = scopes.r_bins[0..=2].iter().sum::<u32>() > 0;
    let shadow_g = scopes.g_bins[0..=2].iter().sum::<u32>() > 0;
    let shadow_b = scopes.b_bins[0..=2].iter().sum::<u32>() > 0;

    let ceil_bin = ((nits_to_pq(clip_ceiling_nits) * 255.0).round() as usize).clamp(1, 255);
    let hi_r = scopes.r_bins[ceil_bin..=255].iter().sum::<u32>() > 0;
    let hi_g = scopes.g_bins[ceil_bin..=255].iter().sum::<u32>() > 0;
    let hi_b = scopes.b_bins[ceil_bin..=255].iter().sum::<u32>() > 0;

    let left_box =
        Rect::from_min_size(rect.left_top() + Vec2::new(3.0, 3.0), Vec2::new(15.0, 14.0));
    let right_box = Rect::from_min_size(
        Pos2::new(rect.right() - 18.0, rect.top() + 3.0),
        Vec2::new(15.0, 14.0),
    );

    let left_resp = ui
        .interact(
            left_box,
            ui.scope_id().with("hist_shadow_tri"),
            Sense::click(),
        )
        .on_hover_text("Toggle shadow crush overlay (J)");
    if left_resp.clicked() {
        *show_shadow_clip = !*show_shadow_clip;
    }

    let right_resp = ui
        .interact(right_box, ui.scope_id().with("hist_hi_tri"), Sense::click())
        .on_hover_text(format!(
            "Toggle highlight clipping overlay >= {:.0} nits (J)",
            clip_ceiling_nits
        ));
    if right_resp.clicked() {
        *show_highlight_clip = !*show_highlight_clip;
    }

    draw_clipping_triangle(
        &painter,
        left_box,
        shadow_r,
        shadow_g,
        shadow_b,
        *show_shadow_clip,
    );
    draw_clipping_triangle(&painter, right_box, hi_r, hi_g, hi_b, *show_highlight_clip);
}

fn draw_dashed_vline(painter: &egui::Painter, x: f32, y_top: f32, y_bot: f32, color: Color32) {
    let mut y = y_top;
    while y < y_bot {
        let y2 = (y + 4.0).min(y_bot);
        painter.line_segment([Pos2::new(x, y), Pos2::new(x, y2)], Stroke::new(1.1, color));
        y += 7.0;
    }
}

fn draw_clipping_triangle(
    painter: &egui::Painter,
    box_rect: Rect,
    r_clip: bool,
    g_clip: bool,
    b_clip: bool,
    active_overlay: bool,
) {
    if active_overlay {
        painter.rect_stroke(
            box_rect,
            CornerRadius::same(2),
            Stroke::new(1.0, Color32::from_gray(215)),
            egui::StrokeKind::Inside,
        );
    }

    let fill = if !r_clip && !g_clip && !b_clip {
        Color32::from_gray(52)
    } else {
        Color32::from_rgb(
            if r_clip { 238 } else { 42 },
            if g_clip { 228 } else { 42 },
            if b_clip { 245 } else { 42 },
        )
    };

    let cx = box_rect.center().x;
    let pts = vec![
        Pos2::new(cx, box_rect.top() + 2.5),
        Pos2::new(box_rect.right() - 2.5, box_rect.bottom() - 2.5),
        Pos2::new(box_rect.left() + 2.5, box_rect.bottom() - 2.5),
    ];
    painter.add(Shape::convex_polygon(
        pts,
        fill,
        Stroke::new(
            0.8,
            if active_overlay {
                Color32::WHITE
            } else {
                Color32::from_gray(24)
            },
        ),
    ));
}

#[derive(Clone, Copy)]
enum SliderGradient {
    Temp,
    Tint,
    Chroma,
    Tonal,
}

impl SliderGradient {
    fn sample(self, t: f32) -> Color32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Temp => eval_stops(
                t,
                &[
                    (0.00, [52, 122, 228]),
                    (0.50, [64, 68, 76]),
                    (1.00, [232, 158, 46]),
                ],
            ),
            Self::Tint => eval_stops(
                t,
                &[
                    (0.00, [46, 182, 94]),
                    (0.50, [64, 68, 76]),
                    (1.00, [206, 70, 180]),
                ],
            ),
            Self::Chroma => eval_stops(
                t,
                &[
                    (0.00, [62, 65, 70]),
                    (0.35, [68, 106, 148]),
                    (0.60, [64, 162, 114]),
                    (0.82, [212, 166, 54]),
                    (1.00, [218, 76, 88]),
                ],
            ),
            Self::Tonal => eval_stops(
                t,
                &[
                    (0.00, [22, 24, 28]),
                    (0.50, [64, 68, 76]),
                    (1.00, [164, 170, 180]),
                ],
            ),
        }
    }
}

fn eval_stops(t: f32, stops: &[(f32, [u8; 3])]) -> Color32 {
    for pair in stops.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            let local = ((t - t0) / (t1 - t0).max(1e-5)).clamp(0.0, 1.0);
            let r =
                (f32::from(c0[0]) + (f32::from(c1[0]) - f32::from(c0[0])) * local).round() as u8;
            let g =
                (f32::from(c0[1]) + (f32::from(c1[1]) - f32::from(c0[1])) * local).round() as u8;
            let b =
                (f32::from(c0[2]) + (f32::from(c1[2]) - f32::from(c0[2])) * local).round() as u8;
            return Color32::from_rgb(r, g, b);
        }
    }
    let last = stops.last().unwrap().1;
    Color32::from_rgb(last[0], last[1], last[2])
}

#[allow(clippy::too_many_arguments)]
fn section_header_with_bypass(
    ui: &mut egui::Ui,
    title: &str,
    id_salt: &str,
    has_active_adjustments: bool,
    tooltip: &str,
) -> bool {
    let mut is_held = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.push_id(id_salt, |ui| {
                let text_col = if has_active_adjustments {
                    Color32::from_gray(220)
                } else {
                    Color32::from_gray(125)
                };
                let btn =
                    egui::Button::new(RichText::new("Hold Bypass").size(11.0).color(text_col))
                        .small()
                        .sense(Sense::click_and_drag());
                let resp = ui.add(btn).on_hover_text(tooltip);
                is_held = resp.is_pointer_button_down_on();
                if is_held {
                    ui.painter().rect_stroke(
                        resp.rect,
                        CornerRadius::same(3),
                        Stroke::new(1.5, Color32::from_rgb(235, 180, 75)),
                        egui::StrokeKind::Inside,
                    );
                }
            });
        });
    });
    is_held
}

#[allow(clippy::too_many_arguments)]
fn gradient_grade_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: core::ops::RangeInclusive<f32>,
    default_val: f32,
    suffix: &str,
    display_mul: f32,
    gradient: SliderGradient,
) -> bool {
    let mut changed = false;
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-5);

    ui.horizontal(|ui| {
        let lbl = ui
            .add_sized(
                [74.0, 20.0],
                egui::Label::new(RichText::new(label).size(12.0)),
            )
            .on_hover_text("Double-click to reset");
        if lbl.double_clicked() {
            *value = default_val;
            changed = true;
        }

        let track_width = (ui.available_width() - 66.0).max(90.0);
        let (hit_rect, resp) =
            ui.allocate_exact_size(Vec2::new(track_width, 20.0), Sense::click_and_drag());

        if resp.double_clicked() {
            *value = default_val;
            changed = true;
        } else if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let pad = 6.0;
            let usable_left = hit_rect.left() + pad;
            let usable_right = hit_rect.right() - pad;
            let norm =
                ((pos.x - usable_left) / (usable_right - usable_left).max(1.0)).clamp(0.0, 1.0);
            let new_v = min_v + norm * span;
            if (new_v - *value).abs() > 1e-6 {
                *value = new_v;
                changed = true;
            }
        }

        let painter = ui.painter_at(hit_rect);
        let pad = 6.0;
        let bar_rect = Rect::from_min_max(
            Pos2::new(hit_rect.left() + pad, hit_rect.center().y - 4.0),
            Pos2::new(hit_rect.right() - pad, hit_rect.center().y + 4.0),
        );

        let mut mesh = Mesh::with_texture(TextureId::default());
        let segs = 16_usize;
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let x = egui::lerp(bar_rect.left()..=bar_rect.right(), t);
            let col = gradient.sample(t);
            mesh.colored_vertex(Pos2::new(x, bar_rect.top()), col);
            mesh.colored_vertex(Pos2::new(x, bar_rect.bottom()), col);
        }
        for i in 0..(segs as u32) {
            let b = i * 2;
            mesh.add_triangle(b, b + 1, b + 2);
            mesh.add_triangle(b + 1, b + 3, b + 2);
        }
        painter.add(Shape::mesh(mesh));
        painter.rect_stroke(
            bar_rect,
            CornerRadius::same(2),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(10, 11, 14, 210)),
            egui::StrokeKind::Outside,
        );

        let default_norm = (default_val - min_v) / span;
        if (0.05..=0.95).contains(&default_norm) {
            let cx = egui::lerp(bar_rect.left()..=bar_rect.right(), default_norm);
            painter.line_segment(
                [
                    Pos2::new(cx, bar_rect.top() - 2.0),
                    Pos2::new(cx, bar_rect.bottom() + 2.0),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 225, 235, 110)),
            );
        }

        let val_norm = ((*value - min_v) / span).clamp(0.0, 1.0);
        let thumb_x = egui::lerp(bar_rect.left()..=bar_rect.right(), val_norm);
        let thumb_center = Pos2::new(thumb_x, bar_rect.center().y);
        let thumb_radius = if resp.hovered() || resp.dragged() {
            6.5
        } else {
            5.5
        };
        painter.circle(
            thumb_center,
            thumb_radius,
            Color32::from_gray(238),
            Stroke::new(1.5, Color32::from_rgb(18, 20, 24)),
        );

        let decimals = if display_mul > 1.0 || suffix == " EV" {
            2
        } else {
            0
        };
        let speed = if suffix == " EV" { 0.02 } else { 0.5 };
        let mut disp = *value * display_mul;
        let disp_range = (min_v * display_mul)..=(max_v * display_mul);
        let dv_resp = ui.add_sized(
            [58.0, 18.0],
            egui::DragValue::new(&mut disp)
                .range(disp_range)
                .speed(speed)
                .fixed_decimals(decimals)
                .suffix(suffix),
        );
        if dv_resp.changed() {
            *value = disp / display_mul;
            changed = true;
        }
    });

    changed
}

fn compute_base_fit_size(avail: Rect, fw: u32, fh: u32) -> (f32, f32) {
    let video_aspect = fw.max(1) as f32 / fh.max(1) as f32;
    let avail_w = avail.width().max(1.0);
    let avail_h = avail.height().max(1.0);
    if (avail_w / avail_h) > video_aspect {
        (avail_h * video_aspect, avail_h)
    } else {
        (avail_w, avail_w / video_aspect)
    }
}

/// Computes the physical monitor-pixel scale factor at `ViewportZoom::Fit`
/// (e.g. `~0.53` = `53%` when fitting a `3840x2160` 4K video onto a `1440p` monitor viewport).
fn compute_fit_monitor_scale(avail: Rect, fw: u32, fh: u32, pixels_per_point: f32) -> f32 {
    let (fit_w, _) = compute_base_fit_size(avail, fw, fh);
    ((fit_w * pixels_per_point.max(0.5)) / (fw.max(1) as f32)).max(0.01)
}

fn resolve_monitor_scale(
    zoom: ViewportZoom,
    avail: Rect,
    fw: u32,
    fh: u32,
    pixels_per_point: f32,
) -> f32 {
    let fit_scale = compute_fit_monitor_scale(avail, fw, fh, pixels_per_point);
    match zoom {
        ViewportZoom::Fit => fit_scale,
        ViewportZoom::MonitorScale(s) => s.clamp(fit_scale.min(1.0), 16.0),
    }
}

fn clamp_pan_uv(
    pan_uv: &mut [f32; 2],
    avail: Rect,
    fw: u32,
    fh: u32,
    monitor_scale: f32,
    pixels_per_point: f32,
) {
    let ppp = pixels_per_point.max(0.5);
    let virt_w = ((fw.max(1) as f32) * monitor_scale / ppp).max(1.0);
    let virt_h = ((fh.max(1) as f32) * monitor_scale / ppp).max(1.0);
    let vis_w = virt_w.min(avail.width().max(1.0));
    let vis_h = virt_h.min(avail.height().max(1.0));
    let half_u = ((vis_w / virt_w) * 0.5).clamp(0.0, 0.5);
    let half_v = ((vis_h / virt_h) * 0.5).clamp(0.0, 0.5);
    pan_uv[0] = pan_uv[0].clamp(half_u, 1.0 - half_u);
    pan_uv[1] = pan_uv[1].clamp(half_v, 1.0 - half_v);
}

fn apply_cursor_centered_zoom(
    state: &mut HeadroomState,
    avail: Rect,
    fw: u32,
    fh: u32,
    pixels_per_point: f32,
    cursor_pos: Pos2,
    scroll_y: f32,
) {
    let ppp = pixels_per_point.max(0.5);
    let fit_scale = compute_fit_monitor_scale(avail, fw, fh, ppp);
    let min_scale = fit_scale.min(1.0);
    let max_scale = 16.0_f32;

    let old_scale = resolve_monitor_scale(state.zoom, avail, fw, fh, ppp);
    let factor = (scroll_y * 0.0035).exp();
    let new_scale = (old_scale * factor).clamp(min_scale, max_scale);
    if (new_scale - old_scale).abs() < 1e-4 {
        return;
    }

    // Current visible quad & cursor UV before zoom
    let old_virt_w = ((fw as f32) * old_scale / ppp).max(1.0);
    let old_virt_h = ((fh as f32) * old_scale / ppp).max(1.0);
    let old_vis_w = old_virt_w.min(avail.width().max(1.0));
    let old_vis_h = old_virt_h.min(avail.height().max(1.0));
    let old_rect = Rect::from_center_size(avail.center(), Vec2::new(old_vis_w, old_vis_h));
    let old_span_u = (old_vis_w / old_virt_w).clamp(0.0005, 1.0);
    let old_span_v = (old_vis_h / old_virt_h).clamp(0.0005, 1.0);

    let rel_x = ((cursor_pos.x - old_rect.left()) / old_vis_w.max(1.0)).clamp(0.0, 1.0);
    let rel_y = ((cursor_pos.y - old_rect.top()) / old_vis_h.max(1.0)).clamp(0.0, 1.0);
    let anchor_u = (state.pan_uv[0] - old_span_u * 0.5) + rel_x * old_span_u;
    let anchor_v = (state.pan_uv[1] - old_span_v * 0.5) + rel_y * old_span_v;

    // Snap back into automatic `ViewportZoom::Fit` when zoomed all the way out to Fit (for 4K on 1440p)
    if fit_scale <= 1.0 && new_scale <= fit_scale * 1.004 {
        state.reset_zoom();
        return;
    }

    let new_virt_w = ((fw as f32) * new_scale / ppp).max(1.0);
    let new_virt_h = ((fh as f32) * new_scale / ppp).max(1.0);
    let new_vis_w = new_virt_w.min(avail.width().max(1.0));
    let new_vis_h = new_virt_h.min(avail.height().max(1.0));
    let new_rect = Rect::from_center_size(avail.center(), Vec2::new(new_vis_w, new_vis_h));
    let new_span_u = (new_vis_w / new_virt_w).clamp(0.0005, 1.0);
    let new_span_v = (new_vis_h / new_virt_h).clamp(0.0005, 1.0);
    let new_rel_x = ((cursor_pos.x - new_rect.left()) / new_vis_w.max(1.0)).clamp(0.0, 1.0);
    let new_rel_y = ((cursor_pos.y - new_rect.top()) / new_vis_h.max(1.0)).clamp(0.0, 1.0);

    state.zoom = ViewportZoom::MonitorScale(new_scale);
    state.pan_uv[0] = anchor_u - (new_rel_x - 0.5) * new_span_u;
    state.pan_uv[1] = anchor_v - (new_rel_y - 0.5) * new_span_v;
    clamp_pan_uv(&mut state.pan_uv, avail, fw, fh, new_scale, ppp);
}

fn compute_zoomed_viewport_mapping(
    screen_rect: Rect,
    avail: Rect,
    frame_dims: Option<(u32, u32)>,
    zoom: ViewportZoom,
    pan_uv: &mut [f32; 2],
    pixels_per_point: f32,
) -> (Rect, [f32; 4], [f32; 4], bool, f32) {
    let Some((fw, fh)) = frame_dims else {
        return (Rect::NOTHING, [0.0; 4], [0.0, 0.0, 1.0, 1.0], false, 1.0);
    };
    if avail.width() <= 2.0 || avail.height() <= 2.0 || fw == 0 || fh == 0 {
        return (Rect::NOTHING, [0.0; 4], [0.0, 0.0, 1.0, 1.0], false, 1.0);
    }

    let ppp = pixels_per_point.max(0.5);
    let monitor_scale = resolve_monitor_scale(zoom, avail, fw, fh, ppp);
    let virt_w = ((fw as f32) * monitor_scale / ppp).max(1.0);
    let virt_h = ((fh as f32) * monitor_scale / ppp).max(1.0);

    let vis_w = virt_w.min(avail.width());
    let vis_h = virt_h.min(avail.height());
    let raw_rect = Rect::from_center_size(avail.center(), Vec2::new(vis_w, vis_h));

    // Snap quad corners to exact physical monitor pixel boundaries so 100% (1:1) has zero half-pixel blur
    let vis_rect = Rect::from_min_max(
        Pos2::new(
            (raw_rect.min.x * ppp).round() / ppp,
            (raw_rect.min.y * ppp).round() / ppp,
        ),
        Pos2::new(
            (raw_rect.max.x * ppp).round() / ppp,
            (raw_rect.max.y * ppp).round() / ppp,
        ),
    );

    let span_u = (vis_rect.width() / virt_w).clamp(0.0005, 1.0);
    let span_v = (vis_rect.height() / virt_h).clamp(0.0005, 1.0);
    let half_u = span_u * 0.5;
    let half_v = span_v * 0.5;

    pan_uv[0] = pan_uv[0].clamp(half_u, 1.0 - half_u);
    pan_uv[1] = pan_uv[1].clamp(half_v, 1.0 - half_v);

    let uv_rect = [
        pan_uv[0] - half_u,
        pan_uv[1] - half_v,
        pan_uv[0] + half_u,
        pan_uv[1] + half_v,
    ];

    let sw = screen_rect.width().max(1.0);
    let sh = screen_rect.height().max(1.0);
    let ndc_rect = [
        (vis_rect.left() / sw) * 2.0 - 1.0,
        1.0 - (vis_rect.bottom() / sh) * 2.0,
        (vis_rect.right() / sw) * 2.0 - 1.0,
        1.0 - (vis_rect.top() / sh) * 2.0,
    ];

    // Exact 1:1 texel load at 100% (`1.0`) and crisp square pixel grid at >= 200% (`>= 2.0`)
    let nearest_filter = (monitor_scale - 1.0).abs() < 0.005 || monitor_scale >= 2.0;

    (vis_rect, ndc_rect, uv_rect, nearest_filter, monitor_scale)
}

const MAX_LUT_FILENAME_CHARS: usize = 15;

/// Formats the LUT picker button label, truncating filenames longer than 15 characters.
fn format_lut_button_label(lut_path: Option<&std::path::Path>) -> String {
    match lut_path.and_then(|p| p.file_name()) {
        Some(name) => {
            let name = name.to_string_lossy();
            let display_name = if name.chars().count() > MAX_LUT_FILENAME_CHARS {
                let prefix: String = name
                    .chars()
                    .take(MAX_LUT_FILENAME_CHARS.saturating_sub(3))
                    .collect();
                std::borrow::Cow::Owned(format!("{prefix}..."))
            } else {
                name
            };
            format!("LUT: {display_name}")
        }
        None => "Select .cube LUT...".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_k_on_1440p_monitor_reports_sub_100_fit_and_zooms_in_at_100_pct() {
        // Simulate a 2560x1440 monitor (125% Windows DPI -> ppp = 1.25, logical screen 2048x1152)
        // with right dock + bottom bar leaving 1680x960 logical points (2100x1200 physical monitor px)
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(2048.0, 1152.0));
        let avail = Rect::from_min_size(Pos2::new(8.0, 40.0), Vec2::new(1680.0, 960.0));
        let ppp = 1.25_f32;
        let mut pan = [0.5, 0.5];

        // 1. At `Fit`: 3840x2160 fitted into 2100x1200 physical px -> 2100 x 1181.25 physical px => 54.7%
        let (_, _, uv_fit, _, fit_scale) = compute_zoomed_viewport_mapping(
            screen,
            avail,
            Some((3840, 2160)),
            ViewportZoom::Fit,
            &mut pan,
            ppp,
        );
        assert!(
            (fit_scale - (2100.0 / 3840.0)).abs() < 1e-3,
            "Expected ~54.7% Fit scale, got {}",
            fit_scale * 100.0
        );
        assert!((uv_fit[2] - uv_fit[0] - 1.0).abs() < 1e-3);

        // 2. At `100%` (`MonitorScale(1.0)`): 1 video pixel = 1 physical monitor pixel -> zoomed in!
        let (vis_100, _, uv_100, nearest_100, scale_100) = compute_zoomed_viewport_mapping(
            screen,
            avail,
            Some((3840, 2160)),
            ViewportZoom::MonitorScale(1.0),
            &mut pan,
            ppp,
        );
        assert!((scale_100 - 1.0).abs() < 1e-5);
        assert!(nearest_100, "100% 1:1 should use exact texel sampling");
        let uv_span_w = uv_100[2] - uv_100[0];
        let uv_span_h = uv_100[3] - uv_100[1];
        assert!(
            (uv_span_w - (2100.0 / 3840.0)).abs() < 1e-3,
            "At 100%, horizontal UV span should crop to 2100/3840 = 0.547, got {uv_span_w}"
        );
        assert!(
            (uv_span_h - (1200.0 / 2160.0)).abs() < 1e-3,
            "At 100%, vertical UV span should fill 1200/2160 = 0.556, got {uv_span_h}"
        );
        assert!((vis_100.width() * ppp - 2100.0).abs() < 1.0);
    }

    #[test]
    fn lut_button_label_truncates_long_filenames() {
        assert_eq!(format_lut_button_label(None), "Select .cube LUT...");

        let exact_15 = std::path::Path::new("/tmp/1234567890.cube");
        assert_eq!(
            format_lut_button_label(Some(exact_15)),
            "LUT: 1234567890.cube"
        );

        let long_ascii = std::path::Path::new("/luts/Canon_CLog3_to_HDR_PQ.cube");
        assert_eq!(
            format_lut_button_label(Some(long_ascii)),
            "LUT: Canon_CLog3_..."
        );

        let long_unicode = std::path::Path::new("/luts/äöüß_éèê_123456789.cube");
        assert_eq!(
            format_lut_button_label(Some(long_unicode)),
            "LUT: äöüß_éèê_123..."
        );
    }
}

fn format_timecode(sec: f64, fps: f64) -> String {
    let total = sec.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let secs = (total % 60.0).floor() as u32;
    let frame = ((total.fract()) * fps.max(1.0)).floor() as u32;
    format!("{mins:02}:{secs:02}:{frame:02}")
}
