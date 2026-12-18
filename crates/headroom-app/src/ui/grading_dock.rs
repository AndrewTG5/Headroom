use egui::{Color32, CornerRadius, Frame, Margin, RichText};
use headroom_core::{InputColorProfile, MasteringDisplayPreset, PeakRolloff};
use headroom_gpu::GpuGradingEngine;

use crate::state::{ClipExportState, HeadroomState};
use crate::ui::histogram::draw_pq_histogram;
use crate::ui::widgets::{SliderGradient, gradient_grade_slider, section_header_with_bypass};

pub fn draw_right_grading_dock(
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
                                ui.label(
                                    RichText::new(format!(
                                        "Clip MaxCLL: {} | MaxFALL: {}",
                                        m.max_cll, m.max_fall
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
                            let mut btn = ui.add(egui::Button::new("Measure Now").small());
                            if state.export_banner.running {
                                btn = btn.on_hover_text(
                                    "Measure clip MaxCLL/MaxFALL (runs next after active export)",
                                );
                            }
                            if btn.clicked() {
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

                    held_bypass_lut = section_header_with_bypass(
                        ui,
                        "Color Space & LUT",
                        "hold_bypass_lut",
                        grade.has_active_lut(),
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
                    held_bypass_pre = section_header_with_bypass(
                        ui,
                        "Pre-LUT (Scene Linear)",
                        "hold_bypass_pre",
                        grade.has_pre_lut_adjustments(),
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
                    held_bypass_post = section_header_with_bypass(
                        ui,
                        "Post-LUT (HDR BT.2020)",
                        "hold_bypass_post",
                        grade.has_post_lut_adjustments(),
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

                ui.add_space(6.0);
                state.sync_exported_states();

                let active_is_queued_or_running = matches!(
                    state.clips[active_idx].export_state,
                    ClipExportState::Queued { .. } | ClipExportState::InProgress { .. }
                );
                let (primary_label, primary_tip) = if active_is_queued_or_running {
                    (
                        "Re-queue Clip",
                        "Cancel this clip's current/queued export and add a fresh export to the back of the queue",
                    )
                } else if state.export_banner.running {
                    (
                        "Add to Queue",
                        "Add current clip to the back of the export queue",
                    )
                } else {
                    (
                        "Export Current Clip",
                        "Export current clip with current grade and trim",
                    )
                };

                let selected = state.selected_indices();
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new(primary_label).strong())
                                .fill(Color32::from_rgb(48, 105, 185)),
                        )
                        .on_hover_text(primary_tip)
                        .clicked()
                    {
                        state.enqueue_export_indices(vec![active_idx]);
                    }

                    if state.clips.len() > 1 {
                        if selected.len() > 1 {
                            let batch_label = if state.export_banner.running {
                                format!("Queue Selected ({})", selected.len())
                            } else {
                                format!("Export Selected ({})", selected.len())
                            };
                            if ui.button(batch_label).clicked() {
                                state.enqueue_export_indices(selected);
                            }
                        } else {
                            let unexported = state.unexported_indices();
                            let batch_label = if state.export_banner.running {
                                format!("Queue Unexported ({})", unexported.len())
                            } else {
                                format!("Export Unexported ({})", unexported.len())
                            };
                            if ui
                                .add_enabled(!unexported.is_empty(), egui::Button::new(batch_label))
                                .on_hover_text(
                                    "Queue all clips that are not Exported, Queued, or In Progress",
                                )
                                .clicked()
                            {
                                state.enqueue_export_indices(unexported);
                            }
                        }
                    }
                });

                if state.export_banner.running {
                    ui.add_space(6.0);
                    let b = &state.export_banner;
                    ui.horizontal(|ui| {
                        let title = if b.clip_name.is_empty() {
                            "Starting export...".to_owned()
                        } else {
                            format!("{} — {}", b.clip_name, b.phase)
                        };
                        ui.add(egui::Label::new(RichText::new(title).size(11.5)).truncate());
                        let queue_badge = match (b.pending_exports, b.pending_measures) {
                            (0, 0) => None,
                            (e, 0) => Some(format!("{e} queued")),
                            (0, _) => Some("measure queued".to_owned()),
                            (e, _) => Some(format!("{e} queued · +measure")),
                        };
                        if let Some(badge) = queue_badge {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    Frame::NONE
                                        .fill(Color32::from_rgb(38, 44, 56))
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(badge)
                                                    .size(10.5)
                                                    .color(Color32::from_rgb(235, 195, 100)),
                                            );
                                        });
                                },
                            );
                        }
                    });
                    let bar_text = if b.fps > 0.1 {
                        format!("{:>3.0}% ({:.1} fps)", b.fraction * 100.0, b.fps)
                    } else {
                        format!("{:>3.0}%", b.fraction * 100.0)
                    };
                    ui.add(egui::ProgressBar::new(b.fraction).text(bar_text));
                    let has_pending = b.pending_exports + b.pending_measures > 0;
                    ui.horizontal(|ui| {
                        if ui.button("Cancel Current").clicked() {
                            state.cancel_current_export();
                        }
                        if has_pending && ui.button("Cancel All").clicked() {
                            state.cancel_all_exports();
                        }
                    });
                }
            });
        });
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
