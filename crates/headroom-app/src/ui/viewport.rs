use egui::{Area, Color32, CornerRadius, Frame, Id, Margin, Order, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use headroom_core::{GamutTier, PixelLoupeInfo};

use crate::state::{HeadroomState, ViewportZoom};

pub fn draw_floating_pixel_loupe(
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

pub fn draw_false_color_legend(ctx: &egui::Context, viewport_rect: Rect, ceiling_nits: f32) {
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

pub fn resolve_monitor_scale(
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

pub fn clamp_pan_uv(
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

pub fn apply_cursor_centered_zoom(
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

pub fn compute_zoomed_viewport_mapping(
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
}
