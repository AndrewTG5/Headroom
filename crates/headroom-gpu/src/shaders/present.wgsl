// Presents graded linear BT.2020 nits onto Windows 11 DX12 Rgba16Float scRGB swapchain
// (`1.0 scRGB == 80.0 nits`, preserving negative wide-gamut BT.2020 values & up to 10,000 nits = 125.0)
// Plus fullscreen UI composite pass scaling egui's sRGB texture to Windows SDR white level.

struct PresentUniforms {
    bt2020_to_scrgb_col0: vec4<f32>,
    bt2020_to_scrgb_col1: vec4<f32>,
    bt2020_to_scrgb_col2: vec4<f32>,
    // Normalized NDC viewport rect: (min_x, min_y, max_x, max_y) in [-1, 1]
    ndc_rect: vec4<f32>,
    sdr_white_scale: f32,
    show_zebras: u32,
    zebra_nits: f32,
    frame_index: u32,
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
    // 6-vertex quad covering u.ndc_rect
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
    out.uv = c;
    return out;
}

@fragment
fn fs_video(in: VsOut) -> @location(0) vec4<f32> {
    let nits = textureSampleLevel(graded_tex, linear_sampler, in.uv, 0.0).xyz;
    let m = mat3x3<f32>(
        u.bt2020_to_scrgb_col0.xyz,
        u.bt2020_to_scrgb_col1.xyz,
        u.bt2020_to_scrgb_col2.xyz,
    );
    var scrgb = (m * nits) / 80.0;

    if u.show_zebras == 1u {
        let peak = max(nits.x, max(nits.y, nits.z));
        if peak >= u.zebra_nits {
            let stripe = (u32(in.pos.x + in.pos.y) + u.frame_index / 4u) % 12u;
            if stripe < 6u {
                scrgb = vec3<f32>(u.sdr_white_scale, 0.05 * u.sdr_white_scale, 0.05 * u.sdr_white_scale);
            }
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
    // `ui_srgb_tex` is bound as `Rgba8UnormSrgb`, so hardware already linearized premultiplied sRGB -> linear
    // Wait: egui outputs premultiplied alpha in gamma space! Let's un-premultiply in sRGB or decode properly:
    // Actually when `ui_srgb_tex` is `Rgba8Unorm` (raw gamma bytes from egui_wgpu), decoding sRGB manually
    // after unpremultiplying (or directly on premultiplied channels) avoids edge fringing on semi-transparent shadows!
    let gamma_rgba = textureSampleLevel(ui_srgb_tex, ui_sampler, in.uv, 0.0);
    let a = clamp(gamma_rgba.a, 0.0, 1.0);
    if a <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let unpremult_srgb = clamp(gamma_rgba.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = unpremult_srgb / 12.92;
    let hi = pow((unpremult_srgb + 0.055) / 1.055, vec3<f32>(2.4));
    let lin_rgb = select(hi, lo, unpremult_srgb <= vec3<f32>(0.04045));
    // Re-premultiply in linear scRGB space scaled to Windows SDR white level!
    return vec4<f32>(lin_rgb * a * ui_u.sdr_white_scale, a);
}
