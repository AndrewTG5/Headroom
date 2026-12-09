use egui::{Color32, CornerRadius, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, TextureId, Vec2};

#[derive(Clone, Copy)]
pub enum SliderGradient {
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
pub fn section_header_with_bypass(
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
pub fn gradient_grade_slider(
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
