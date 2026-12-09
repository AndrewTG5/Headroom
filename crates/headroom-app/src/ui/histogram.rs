use egui::{Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, Sense, Shape, Stroke, TextureId, Vec2};
use headroom_core::nits_to_pq;
use headroom_gpu::ScopeSnapshot;

pub fn draw_pq_histogram(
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
