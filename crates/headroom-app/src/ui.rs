use egui::{
    Color32, CornerRadius, FontId, Frame, Margin, Mesh, Pos2, Rect, RichText, Sense, Shape,
    Stroke, TextureId, Vec2,
};
use headroom_core::{
    GradeParams, InputColorProfile, MasteringDisplayPreset, PeakRolloff, nits_to_pq,
};
use headroom_gpu::{GpuGradingEngine, ScopeSnapshot};
use headroom_media::PlayerCommand;

use crate::state::{ClipExportState, HeadroomState};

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

/// Draws the entire Headroom UI and returns the normalized NDC rectangle `[min_x, min_y, max_x, max_y]`
/// where the HDR `scRGB` video frame should be rendered underneath the transparent central viewport.
pub fn draw_ui(
    root_ui: &mut egui::Ui,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) -> [f32; 4] {
    let ctx = root_ui.ctx().clone();
    handle_keyboard_shortcuts(&ctx, state, gpu);

    draw_top_toolbar(root_ui, state, gpu);
    draw_right_grading_dock(root_ui, state, gpu);
    draw_bottom_dock(root_ui, state, gpu);

    // Transparent CentralPanel lets `Rgba16Float` scRGB HDR video render directly into the swapchain!
    let mut viewport_rect = Rect::NOTHING;
    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(root_ui, |ui| {
            viewport_rect = ui.max_rect();
            if state.active_idx.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(
                            "Drop a Canon R6 II .MP4 clip or shoot folder here, or click Open Folder / Open Clip",
                        )
                        .size(16.0)
                        .color(Color32::from_gray(150)),
                    );
                });
            }
        });

    compute_letterboxed_ndc(
        ctx.content_rect(),
        viewport_rect.shrink(8.0),
        gpu.current_frame_dimensions(),
    )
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

                ui.checkbox(&mut state.show_zebras, "Zebras");
                if state.show_zebras {
                    ui.add(
                        egui::DragValue::new(&mut state.zebra_nits)
                            .speed(25.0)
                            .range(100.0..=10000.0)
                            .suffix(" nits"),
                    );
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
                ui.label(RichText::new("HDR PQ Histogram").strong());
                draw_pq_histogram(ui, &state.scopes);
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
                        let lut_btn_label = grade
                            .lut_path
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .map(|n| format!("LUT: {}", n.to_string_lossy()))
                            .unwrap_or_else(|| "Select .cube LUT...".to_owned());

                        if ui.button(lut_btn_label).clicked()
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
    let dock_height = if state.clips.len() > 1 { 150.0 } else { 68.0 };
    let panel_frame =
        Frame::side_top_panel(root_ui.style()).inner_margin(Margin::symmetric(14, 8));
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

            // 2. Folder Filmstrip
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
                                    Color32::from_rgb(52, 82, 130)
                                } else if clip.selected {
                                    Color32::from_rgb(38, 52, 74)
                                } else {
                                    Color32::from_rgb(28, 30, 35)
                                };
                                let border = if is_active {
                                    Stroke::new(1.5, Color32::from_rgb(235, 180, 75))
                                } else if clip.selected {
                                    Stroke::new(1.0, Color32::from_rgb(95, 145, 215))
                                } else {
                                    Stroke::new(1.0, Color32::from_gray(50))
                                };

                                let (rect, resp) =
                                    ui.allocate_exact_size(Vec2::new(155.0, 58.0), Sense::click());
                                let painter = ui.painter_at(rect);
                                painter.rect(
                                    rect,
                                    CornerRadius::same(5),
                                    bg,
                                    border,
                                    egui::StrokeKind::Inside,
                                );

                                painter.text(
                                    rect.left_top() + Vec2::new(8.0, 7.0),
                                    egui::Align2::LEFT_TOP,
                                    &clip.info.file_name,
                                    FontId::proportional(12.5),
                                    Color32::from_gray(235),
                                );

                                let prof_short = if clip.info.detected_profile.is_clog3() {
                                    "C-Log 3"
                                } else {
                                    "HDR PQ"
                                };
                                let mut badges = String::from(prof_short);
                                if clip.edit.grade.is_modified() {
                                    badges.push_str(" • Graded");
                                }
                                if clip.edit.has_trim(clip.info.duration_sec) {
                                    badges.push_str(" • Trim");
                                }
                                painter.text(
                                    rect.left_top() + Vec2::new(8.0, 25.0),
                                    egui::Align2::LEFT_TOP,
                                    badges,
                                    FontId::proportional(10.5),
                                    Color32::from_gray(165),
                                );

                                let (status_str, hover_detail) = match &clip.export_state {
                                    ClipExportState::Idle => ("", None),
                                    ClipExportState::Queued => ("Queued", None),
                                    ClipExportState::Done(p) => (
                                        "Exported",
                                        Some(format!("Exported to {}", p.display())),
                                    ),
                                    ClipExportState::Failed(err) => (
                                        "Failed",
                                        Some(format!("Export error: {err}")),
                                    ),
                                };
                                if !status_str.is_empty() {
                                    let col = match &clip.export_state {
                                        ClipExportState::Done(_) => Color32::from_rgb(115, 215, 135),
                                        ClipExportState::Failed(_) => Color32::from_rgb(235, 100, 100),
                                        _ => Color32::from_rgb(235, 195, 100),
                                    };
                                    painter.text(
                                        rect.left_bottom() + Vec2::new(8.0, -5.0),
                                        egui::Align2::LEFT_BOTTOM,
                                        status_str,
                                        FontId::proportional(10.5),
                                        col,
                                    );
                                }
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
            Pos2::new(egui::lerp(track.left()..=track.right(), out_f), track.bottom()),
        );
        painter.rect_filled(
            trim_rect,
            CornerRadius::same(2),
            Color32::from_rgb(70, 125, 195),
        );
        for boundary_f in [in_f, out_f] {
            let bx = egui::lerp(track.left()..=track.right(), boundary_f);
            painter.line_segment(
                [Pos2::new(bx, rect.top() + 1.0), Pos2::new(bx, rect.bottom() - 1.0)],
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

fn draw_pq_histogram(ui: &mut egui::Ui, scopes: &ScopeSnapshot) {
    let desired = Vec2::new(ui.available_width(), 125.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 13, 16));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_gray(42)),
        egui::StrokeKind::Inside,
    );

    let plot = rect.shrink2(Vec2::new(4.0, 14.0));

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
            [Pos2::new(x, rect.top() + 2.0), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 130, 150, 55)),
        );
        let align = if nits >= 9000.0 {
            egui::Align2::RIGHT_BOTTOM
        } else {
            egui::Align2::CENTER_BOTTOM
        };
        painter.text(
            Pos2::new(x, rect.bottom() - 1.0),
            align,
            label,
            FontId::monospace(9.5),
            Color32::from_gray(135),
        );
    }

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

    let draw_curve = |bins: &[u32; 256], stroke: Stroke| {
        let mut pts = Vec::with_capacity(256);
        for (i, &c) in bins.iter().enumerate() {
            let fx = i as f32 / 255.0;
            let fy = (((1.0 + c as f32).ln()) / log_denom).clamp(0.0, 1.0);
            pts.push(Pos2::new(
                egui::lerp(plot.left()..=plot.right(), fx),
                egui::lerp(plot.bottom()..=plot.top(), fy),
            ));
        }
        painter.add(Shape::line(pts, stroke));
    };

    draw_curve(
        &scopes.r_bins,
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(235, 75, 75, 190)),
    );
    draw_curve(
        &scopes.g_bins,
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(75, 225, 105, 190)),
    );
    draw_curve(
        &scopes.b_bins,
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(85, 145, 250, 190)),
    );
    draw_curve(
        &scopes.luma_bins,
        Stroke::new(1.3, Color32::from_rgba_unmultiplied(230, 230, 235, 210)),
    );
}

#[derive(Clone, Copy)]
enum SliderGradient {
    /// Cool Kelvin Blue -> Neutral Slate -> Warm Amber Gold
    Temp,
    /// Emerald Green -> Neutral Slate -> Vivid Magenta
    Tint,
    /// Desaturated Grey -> Multi-stop Vivid Spectrum (Vibrance / Saturation)
    Chroma,
    /// Subtle Dark Shadow -> Neutral Midtone -> Soft Silver Highlight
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
            let r = (f32::from(c0[0]) + (f32::from(c1[0]) - f32::from(c0[0])) * local).round() as u8;
            let g = (f32::from(c0[1]) + (f32::from(c1[1]) - f32::from(c0[1])) * local).round() as u8;
            let b = (f32::from(c0[2]) + (f32::from(c1[2]) - f32::from(c0[2])) * local).round() as u8;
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
                let btn = egui::Button::new(RichText::new("Hold Bypass").size(11.0).color(text_col))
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
            .add_sized([74.0, 20.0], egui::Label::new(RichText::new(label).size(12.0)))
            .on_hover_text("Double-click to reset");
        if lbl.double_clicked() {
            *value = default_val;
            changed = true;
        }

        // Custom painted Lightroom-style gradient slider track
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
            let norm = ((pos.x - usable_left) / (usable_right - usable_left).max(1.0)).clamp(0.0, 1.0);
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

        // Multi-segment vertex-colored gradient mesh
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

        // Subtle center tick mark when `default_val` lies strictly inside the slider range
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

        // Thumb handle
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

        // Numeric DragValue box on the right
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

fn compute_letterboxed_ndc(
    screen_rect: Rect,
    viewport_rect: Rect,
    frame_dims: Option<(u32, u32)>,
) -> [f32; 4] {
    let Some((fw, fh)) = frame_dims else {
        return [0.0, 0.0, 0.0, 0.0];
    };
    if viewport_rect.width() <= 2.0 || viewport_rect.height() <= 2.0 || fw == 0 || fh == 0 {
        return [0.0, 0.0, 0.0, 0.0];
    }

    let video_aspect = fw as f32 / fh as f32;
    let avail_w = viewport_rect.width();
    let avail_h = viewport_rect.height();
    let avail_aspect = avail_w / avail_h;

    let (fit_w, fit_h) = if avail_aspect > video_aspect {
        (avail_h * video_aspect, avail_h)
    } else {
        (avail_w, avail_w / video_aspect)
    };

    let center = viewport_rect.center();
    let fitted = Rect::from_center_size(center, Vec2::new(fit_w, fit_h));

    let sw = screen_rect.width().max(1.0);
    let sh = screen_rect.height().max(1.0);

    let min_x = (fitted.left() / sw) * 2.0 - 1.0;
    let max_x = (fitted.right() / sw) * 2.0 - 1.0;
    let min_y = 1.0 - (fitted.bottom() / sh) * 2.0;
    let max_y = 1.0 - (fitted.top() / sh) * 2.0;

    [min_x, min_y, max_x, max_y]
}

fn format_timecode(sec: f64, fps: f64) -> String {
    let total = sec.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let secs = (total % 60.0).floor() as u32;
    let frame = ((total.fract()) * fps.max(1.0)).floor() as u32;
    format!("{mins:02}:{secs:02}:{frame:02}")
}
