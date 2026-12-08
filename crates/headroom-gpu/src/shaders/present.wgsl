// Presents graded linear BT.2020 nits onto Windows 11 DX12 Rgba16Float scRGB swapchain
// (`1.0 scRGB == 80.0 nits`, preserving negative wide-gamut BT.2020 values & up to 10,000 nits = 125.0)
// Supports Zoom/Pan UV sub-rects, nearest-neighbor pixel peeping, HDR False Color Nit Heatmap,
// Lightroom-style Shadow/Highlight clipping overlays, Zebras, and SDR-white-scaled UI compositing.

struct PresentUniforms {
    bt2020_to_scrgb_col0: vec4<f32>,
    bt2020_to_scrgb_col1: vec4<f32>,
    bt2020_to_scrgb_col2: vec4<f32>,
    // Normalized NDC viewport rect: (min_x, min_y, max_x, max_y) in [-1, 1]
    ndc_rect: vec4<f32>,
    // Zoom/Pan UV sub-rect: (u_min, v_min, u_max, v_max) in [0, 1]
    uv_rect: vec4<f32>,

    sdr_white_scale: f32,
    show_zebras: u32,
    zebra_nits: f32,
    frame_index: u32,

    show_false_color: u32,
    show_shadow_clip: u32,
    show_highlight_clip: u32,
    nearest_filter: u32,

    clip_ceiling_nits: f32,
    shadow_crush_nits: f32,
    tex_width: u32,
    tex_height: u32,
}

@group(0) @binding(0) var<uniform> u: PresentUniforms;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_video(@builtin(vertex_index) vid: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(1.0, 0.0),
    );
    let c = corners[vid];
    let x = mix(u.ndc_rect.x, u.ndc_rect.z, c.x);
    let y = mix(u.ndc_rect.y, u.ndc_rect.w, 1.0 - c.y);

    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(
        mix(u.uv_rect.x, u.uv_rect.z, c.x),
        mix(u.uv_rect.y, u.uv_rect.w, c.y),
    );
    return out;
}

// Banded HDR False Color palette returned in linear sRGB [0..1] (subsequently scaled by sdr_white_scale)
fn eval_hdr_false_color(nits: vec3<f32>) -> vec3<f32> {
    let clean = max(nits, vec3<f32>(0.0));
    let luma = 0.2627 * clean.x + 0.6780 * clean.y + 0.0593 * clean.z;
    let peak = max(clean.x, max(clean.y, clean.z));
    let ceiling = max(u.clip_ceiling_nits, 100.0);

    // Above active Mastering Display / Highlight Roll-off ceiling -> Vivid Red
    if peak >= ceiling {
        return vec3<f32>(0.88, 0.03, 0.03);
    }
    // Black crush (< 0.02 nits) -> Deep Purple
    if luma < 0.02 {
        return vec3<f32>(0.24, 0.02, 0.48);
    }
    // Deep shadows (0.02 .. 5 nits) -> Cool Blue
    if luma < 5.0 {
        let t = clamp(luma / 5.0, 0.0, 1.0);
        return mix(vec3<f32>(0.02, 0.08, 0.45), vec3<f32>(0.06, 0.24, 0.72), t);
    }
    // Lower midtones (5 .. 25 nits) -> Dark Neutral Grey
    if luma < 25.0 {
        let g = mix(0.05, 0.14, (luma - 5.0) / 20.0);
        return vec3<f32>(g);
    }
    // 18% HDR diffuse grey zone (25 .. 50 nits, centered at 36.5 nits) -> Emerald Green
    if luma < 50.0 {
        return vec3<f32>(0.04, 0.48, 0.10);
    }
    // Lit HDR skin-tone zone (50 .. 90 nits, ~70 nits) -> Salmon Pink
    if luma < 90.0 {
        return vec3<f32>(0.68, 0.22, 0.36);
    }
    // Upper diffuse range (90 .. 175 nits) -> Mid Grey
    if luma < 175.0 {
        let g = mix(0.22, 0.42, (luma - 90.0) / 85.0);
        return vec3<f32>(g);
    }
    // ITU-R BT.2408 SDR reference diffuse white zone (175 .. 240 nits, 203 nits) -> Cyan
    if luma < 240.0 {
        return vec3<f32>(0.05, 0.62, 0.75);
    }

    // Specular HDR zones: Yellow up to 1000 nits (or 75% of ceiling when ceiling == 1000), Orange above
    let orange_start = select(1000.0, 750.0, ceiling <= 1050.0);
    if peak < orange_start && luma < orange_start {
        return vec3<f32>(0.85, 0.72, 0.04);
    }
    return vec3<f32>(0.90, 0.26, 0.02);
}

@fragment
fn fs_video(in: VsOut) -> @location(0) vec4<f32> {
    var nits: vec3<f32>;
    if u.nearest_filter == 1u && u.tex_width > 0u && u.tex_height > 0u {
        let px = clamp(i32(floor(in.uv.x * f32(u.tex_width))), 0, i32(u.tex_width) - 1);
        let py = clamp(i32(floor(in.uv.y * f32(u.tex_height))), 0, i32(u.tex_height) - 1);
        nits = textureLoad(graded_tex, vec2<i32>(px, py), 0).xyz;
    } else {
        nits = textureSampleLevel(graded_tex, linear_sampler, in.uv, 0.0).xyz;
    }

    if u.show_false_color == 1u {
        let fc_lin = eval_hdr_false_color(nits);
        // Scale false-color diagnostic palette to 75% of Windows SDR white so it stays comfortable on HDR OLEDs
        return vec4<f32>(fc_lin * (u.sdr_white_scale * 0.75), 1.0);
    }

    let m = mat3x3<f32>(
        u.bt2020_to_scrgb_col0.xyz,
        u.bt2020_to_scrgb_col1.xyz,
        u.bt2020_to_scrgb_col2.xyz,
    );
    var scrgb = (m * nits) / 80.0;

    let peak = max(nits.x, max(nits.y, nits.z));
    let darkest = min(nits.x, min(nits.y, nits.z));

    // Lightroom-style solid Blue shadow-crush & solid Red highlight-clipping overlays
    if u.show_highlight_clip == 1u && peak >= u.clip_ceiling_nits {
        scrgb = vec3<f32>(0.92, 0.04, 0.04) * u.sdr_white_scale;
    } else if u.show_shadow_clip == 1u && darkest <= u.shadow_crush_nits {
        scrgb = vec3<f32>(0.04, 0.18, 0.96) * u.sdr_white_scale;
    } else if u.show_zebras == 1u && peak >= u.zebra_nits {
        let stripe = (u32(in.pos.x + in.pos.y) + u.frame_index / 4u) % 12u;
        if stripe < 6u {
            scrgb = vec3<f32>(u.sdr_white_scale, 0.05 * u.sdr_white_scale, 0.05 * u.sdr_white_scale);
        }
    }

    return vec4<f32>(scrgb, 1.0);
}

// --- UI Composite Pass ---
@group(0) @binding(0) var<uniform> ui_u: PresentUniforms;
@group(0) @binding(1) var ui_srgb_tex: texture_2d<f32>;
@group(0) @binding(2) var ui_sampler: sampler;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_ui_composite(in: VsOut) -> @location(0) vec4<f32> {
    let gamma_rgba = textureSampleLevel(ui_srgb_tex, ui_sampler, in.uv, 0.0);
    let a = clamp(gamma_rgba.a, 0.0, 1.0);
    if a <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let unpremult_srgb = clamp(gamma_rgba.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = unpremult_srgb / 12.92;
    let hi = pow((unpremult_srgb + 0.055) / 1.055, vec3<f32>(2.4));
    let lin_rgb = select(hi, lo, unpremult_srgb <= vec3<f32>(0.04045));
    return vec4<f32>(lin_rgb * a * ui_u.sdr_white_scale, a);
}
