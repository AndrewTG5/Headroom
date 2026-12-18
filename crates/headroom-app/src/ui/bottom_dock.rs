use egui::{Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use headroom_gpu::GpuGradingEngine;
use headroom_media::ClipQueueStatus;

use crate::state::{ClipExportState, HeadroomState};

pub fn draw_bottom_dock(
    root_ui: &mut egui::Ui,
    state: &mut HeadroomState,
    gpu: &mut GpuGradingEngine,
) {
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
                        state.step_frame(-1);
                    }
                    if ui
                        .small_button(">|")
                        .on_hover_text("Next frame (Right)")
                        .clicked()
                    {
                        state.step_frame(1);
                    }

                    ui.separator();

                    if ui
                        .small_button("[ Set In")
                        .on_hover_text("Mark Trim In (I)")
                        .clicked()
                    {
                        state.set_trim_in();
                    }
                    if ui
                        .small_button("Set Out ]")
                        .on_hover_text("Mark Trim Out (O)")
                        .clicked()
                    {
                        state.set_trim_out();
                    }
                    if (tin.is_some() || tout.is_some()) && ui.small_button("Clear Trim").clicked()
                    {
                        state.clear_trim();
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
                let mut cancelled_clip_idx: Option<usize> = None;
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

                                // Top-right export status badge (+ per-clip cancel `×` button when Queued or In Progress)
                                let (status_str, status_col, hover_detail, cancel_tip): (
                                    String,
                                    Color32,
                                    Option<String>,
                                    Option<&'static str>,
                                ) = match &clip.export_state {
                                    ClipExportState::Idle => {
                                        (String::new(), Color32::TRANSPARENT, None, None)
                                    }
                                    ClipExportState::Queued { .. } => {
                                        let label = match state
                                            .exporter
                                            .clip_queue_status(&clip.info.path)
                                        {
                                            Some(ClipQueueStatus::Queued { position, .. }) => {
                                                format!("Queued #{position}")
                                            }
                                            _ => "Queued".to_owned(),
                                        };
                                        (
                                            label,
                                            Color32::from_rgb(235, 195, 100),
                                            None,
                                            Some("Remove from export queue"),
                                        )
                                    }
                                    ClipExportState::InProgress { .. } => (
                                        "In Progress".to_owned(),
                                        Color32::from_rgb(100, 185, 245),
                                        None,
                                        Some("Cancel active export"),
                                    ),
                                    ClipExportState::Done { output_path, .. } => (
                                        "Exported".to_owned(),
                                        Color32::from_rgb(115, 225, 140),
                                        Some(format!("Exported to {}", output_path.display())),
                                        None,
                                    ),
                                    ClipExportState::Failed(err) => (
                                        "Failed".to_owned(),
                                        Color32::from_rgb(240, 95, 95),
                                        Some(format!("Export error: {err}")),
                                        None,
                                    ),
                                };
                                let mut cancel_clicked = false;
                                let mut cancel_hovered = false;
                                let badge_right_offset = if cancel_tip.is_some() { 18.0 } else { 0.0 };
                                if !status_str.is_empty() {
                                    let font = FontId::proportional(9.5);
                                    let text_w = painter
                                        .layout_no_wrap(
                                            status_str.clone(),
                                            font.clone(),
                                            status_col,
                                        )
                                        .size()
                                        .x;
                                    let pill_w = (text_w + 10.0).max(44.0);
                                    let st_rect = Rect::from_min_size(
                                        Pos2::new(
                                            rect.right() - 5.0 - badge_right_offset - pill_w,
                                            rect.top() + 5.0,
                                        ),
                                        Vec2::new(pill_w, 15.0),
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
                                        font,
                                        status_col,
                                    );
                                }
                                if let Some(tip) = cancel_tip {
                                    let cancel_rect = Rect::from_min_size(
                                        Pos2::new(rect.right() - 5.0 - 15.0, rect.top() + 5.0),
                                        Vec2::new(15.0, 15.0),
                                    );
                                    let cancel_resp = ui
                                        .interact(
                                            cancel_rect,
                                            ui.make_persistent_id(("filmstrip_cancel", i)),
                                            Sense::click(),
                                        )
                                        .on_hover_text(tip);
                                    cancel_hovered = cancel_resp.hovered();
                                    cancel_clicked = cancel_resp.clicked();
                                    let bg_col = if cancel_hovered {
                                        Color32::from_rgba_unmultiplied(165, 45, 45, 235)
                                    } else {
                                        Color32::from_rgba_unmultiplied(12, 13, 16, 210)
                                    };
                                    let fg_col = if cancel_hovered {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_gray(205)
                                    };
                                    painter.rect_filled(
                                        cancel_rect,
                                        CornerRadius::same(3),
                                        bg_col,
                                    );
                                    painter.text(
                                        cancel_rect.center(),
                                        Align2::CENTER_CENTER,
                                        "×",
                                        FontId::proportional(11.0),
                                        fg_col,
                                    );
                                    if cancel_clicked {
                                        cancelled_clip_idx = Some(i);
                                    }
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

                                if resp.clicked() && !cancel_clicked && !cancel_hovered {
                                    let mods = ui.input(|inp| inp.modifiers);
                                    clicked_clip = Some((i, mods.ctrl, mods.shift));
                                }
                            }
                        });
                    });

                if let Some(idx) = cancelled_clip_idx {
                    state.cancel_clip_export(idx);
                }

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

fn format_timecode(sec: f64, fps: f64) -> String {
    let total = sec.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let secs = (total % 60.0).floor() as u32;
    let frame = ((total.fract()) * fps.max(1.0)).floor() as u32;
    format!("{mins:02}:{secs:02}:{frame:02}")
}
