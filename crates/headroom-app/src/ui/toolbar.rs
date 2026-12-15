use egui::{Color32, Frame, Margin, RichText};
use headroom_core::GradeParams;
use headroom_gpu::GpuGradingEngine;

use crate::state::{HeadroomState, ViewportZoom};

pub fn draw_top_toolbar(
    root_ui: &mut egui::Ui,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) {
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

                let comp = state.companion.status();
                if comp.connected || state.status_message.is_some() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if comp.connected {
                            let label = match comp.frame_dims.or(comp.display_dims) {
                                Some((w, h)) => format!("● HDR Monitor {w}×{h}"),
                                None => "● HDR Monitor".to_owned(),
                            };
                            let mut tip = String::from("Android HDR companion connected");
                            if let Some(peer) = comp.peer {
                                tip.push_str(&format!("\nPeer: {peer}"));
                            }
                            if let Some((dw, dh)) = comp.display_dims {
                                tip.push_str(&format!("\nDisplay: {dw}×{dh}"));
                            }
                            if let Some((fw, fh)) = comp.frame_dims {
                                tip.push_str(&format!("\nStream: {fw}×{fh} RGB10A2 PQ"));
                            }
                            if let Some(ms) = comp.last_send_ms {
                                tip.push_str(&format!("\nLast transfer: {ms:.1} ms"));
                            }
                            ui.label(
                                RichText::new(label)
                                    .monospace()
                                    .size(11.5)
                                    .color(Color32::from_rgb(120, 220, 145)),
                            )
                            .on_hover_text(tip);
                        }
                        if let Some(msg) = &state.status_message {
                            if comp.connected {
                                ui.separator();
                            }
                            ui.label(RichText::new(msg).size(12.0).color(Color32::from_gray(175)));
                        }
                    });
                }
            });
        });
}
