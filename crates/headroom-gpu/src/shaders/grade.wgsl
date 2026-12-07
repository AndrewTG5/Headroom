// 10-bit YUV -> Pre-LUT WB/Exposure -> Tetrahedral 3D .cube LUT -> Post-LUT HDR BT.2020 Trim

struct GradeUniforms {
    width: u32,
    height: u32,
    // 0 = Yuv422P10Le, 1 = Yuv420P10Le, 2 = P210Le (4:2:2 <<6), 3 = P010Le (4:2:0 <<6), 4 = Yuv420P8
    pix_fmt: u32,
    // 0 = Limited/Narrow range, 1 = Full range
    full_range: u32,

    // 0 = HdrPqBt2020, 1 = CLog3CinemaGamut, 2 = CLog3Bt2020, 3 = CLog3Bt709
    resolved_profile: u32,
    has_lut: u32,
    lut_size: u32,
    lut_strength: f32,

    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,

    wb_col0: vec4<f32>,
    wb_col1: vec4<f32>,
    wb_col2: vec4<f32>,

    exposure_ev: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,

    blacks: f32,
    vibrance: f32,
    saturation: f32,
    // <= 0.0 means Off; otherwise soft-knee ceiling in nits (1000, 2000, 4000)
    peak_rolloff_nits: f32,
}

@group(0) @binding(0) var<uniform> u: GradeUniforms;
@group(0) @binding(1) var y_tex: texture_2d<u32>;
@group(0) @binding(2) var u_tex: texture_2d<u32>;
@group(0) @binding(3) var v_tex: texture_2d<u32>;
@group(0) @binding(4) var<storage, read> lut_buf: array<vec4<f32>>;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

const CLOG3_CUT_LIN: f32 = 0.014;
const CLOG3_K: f32 = 0.42889912;
const CLOG3_SCALE: f32 = 14.98325;
const CLOG3_SLOPE: f32 = 2.3069815;
const CLOG3_ZERO: f32 = 0.073059361;
const CLOG3_POS_CV: f32 = 0.105357102;
const CLOG3_NEG_CV: f32 = 0.040761620;
const CLOG3_POS_OFF: f32 = 0.06988663;
const CLOG3_NEG_OFF: f32 = 0.07623209;
const INV_LN10: f32 = 0.4342944819;

fn pq_to_nits(pq: f32) -> f32 {
    if pq <= 0.0 {
        return 0.0;
    }
    let ep = pow(min(pq, 1.0), 1.0 / PQ_M2);
    let num = max(ep - PQ_C1, 0.0);
    let den = max(PQ_C2 - PQ_C3 * ep, 1e-8);
    return 10000.0 * pow(num / den, 1.0 / PQ_M1);
}

fn nits_to_pq(nits: f32) -> f32 {
    if nits <= 0.0 {
        return 0.0;
    }
    let y = clamp(nits / 10000.0, 0.0, 1.0);
    let ym = pow(y, PQ_M1);
    return pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
}

fn linear_to_clog3(x: f32) -> f32 {
    if x > CLOG3_CUT_LIN {
        return CLOG3_K * (log(CLOG3_SCALE * x + 1.0) * INV_LN10) + CLOG3_POS_OFF;
    } else if x < -CLOG3_CUT_LIN {
        return -CLOG3_K * (log(-CLOG3_SCALE * x + 1.0) * INV_LN10) + CLOG3_NEG_OFF;
    } else {
        return CLOG3_SLOPE * x + CLOG3_ZERO;
    }
}

fn clog3_to_linear(cv: f32) -> f32 {
    if cv > CLOG3_POS_CV {
        return (pow(10.0, (cv - CLOG3_POS_OFF) / CLOG3_K) - 1.0) / CLOG3_SCALE;
    } else if cv < CLOG3_NEG_CV {
        return -(pow(10.0, (CLOG3_NEG_OFF - cv) / CLOG3_K) - 1.0) / CLOG3_SCALE;
    } else {
        return (cv - CLOG3_ZERO) / CLOG3_SLOPE;
    }
}

fn srgb_eotf(v: vec3<f32>) -> vec3<f32> {
    let c = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn load_chroma_pair_raw(cx: i32, cy: i32, cw: i32, ch: i32) -> vec2<f32> {
    let x = clamp(cx, 0, cw - 1);
    let y = clamp(cy, 0, ch - 1);
    let coord = vec2<i32>(x, y);
    if u.pix_fmt == 2u || u.pix_fmt == 3u {
        // Semi-planar P210 / P010: u_tex is Rg16Uint with 10-bit sample in upper 10 bits
        let uv = textureLoad(u_tex, coord, 0).xy;
        return vec2<f32>(f32(uv.x >> 6u), f32(uv.y >> 6u));
    } else {
        let cb = f32(textureLoad(u_tex, coord, 0).x);
        let cr = f32(textureLoad(v_tex, coord, 0).x);
        return vec2<f32>(cb, cr);
    }
}

fn sample_yuv_10bit(px: u32, py: u32) -> vec3<f32> {
    let y_raw_u = textureLoad(y_tex, vec2<i32>(i32(px), i32(py)), 0).x;
    var y_10: f32;
    if u.pix_fmt == 2u || u.pix_fmt == 3u {
        y_10 = f32(y_raw_u >> 6u);
    } else if u.pix_fmt == 4u {
        y_10 = f32(y_raw_u) * 4.0;
    } else {
        y_10 = f32(y_raw_u);
    }

    let cw = max(i32(u.width / 2u), 1);
    let is_422 = (u.pix_fmt == 0u || u.pix_fmt == 2u);
    let ch = select(max(i32(u.height / 2u), 1), i32(u.height), is_422);

    // Top-left chroma siting (`chromaloc=topleft`): chroma sample i sits at luma x = 2*i
    let fx = f32(px) * 0.5;
    let cx0 = i32(floor(fx));
    let tx = fx - f32(cx0);

    var uv_10: vec2<f32>;
    if is_422 {
        let c0 = load_chroma_pair_raw(cx0, i32(py), cw, ch);
        let c1 = load_chroma_pair_raw(cx0 + 1, i32(py), cw, ch);
        uv_10 = mix(c0, c1, tx);
    } else {
        let fy = f32(py) * 0.5;
        let cy0 = i32(floor(fy));
        let ty = fy - f32(cy0);
        let c00 = load_chroma_pair_raw(cx0, cy0, cw, ch);
        let c10 = load_chroma_pair_raw(cx0 + 1, cy0, cw, ch);
        let c01 = load_chroma_pair_raw(cx0, cy0 + 1, cw, ch);
        let c11 = load_chroma_pair_raw(cx0 + 1, cy0 + 1, cw, ch);
        uv_10 = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
    }

    if u.pix_fmt == 4u {
        uv_10 = uv_10 * 4.0;
    }

    var y_norm: f32;
    var cb_norm: f32;
    var cr_norm: f32;
    if u.full_range == 1u {
        y_norm = y_10 / 1023.0;
        cb_norm = (uv_10.x - 512.0) / 1023.0;
        cr_norm = (uv_10.y - 512.0) / 1023.0;
    } else {
        y_norm = (y_10 - 64.0) / 876.0;
        cb_norm = (uv_10.x - 512.0) / 896.0;
        cr_norm = (uv_10.y - 512.0) / 896.0;
    }

    // YCbCr -> RGB matrix (BT.709 when C-Log 3 BT.709, otherwise BT.2020nc)
    if u.resolved_profile == 3u {
        let r = y_norm + 1.5748 * cr_norm;
        let g = y_norm - 0.187324 * cb_norm - 0.468124 * cr_norm;
        let b = y_norm + 1.8556 * cb_norm;
        return vec3<f32>(r, g, b);
    } else {
        let r = y_norm + 1.4746 * cr_norm;
        let g = y_norm - 0.164553 * cb_norm - 0.571353 * cr_norm;
        let b = y_norm + 1.8814 * cb_norm;
        return vec3<f32>(r, g, b);
    }
}

fn lut_fetch(ri: u32, gi: u32, bi: u32) -> vec3<f32> {
    let n = u.lut_size;
    let idx = ri + gi * n + bi * n * n;
    return lut_buf[idx].xyz;
}

fn sample_lut_tetrahedral(rgb: vec3<f32>) -> vec3<f32> {
    let n = u.lut_size;
    let max_idx = f32(n - 1u);
    let dmin = u.lut_domain_min.xyz;
    let dmax = u.lut_domain_max.xyz;
    let norm = clamp((rgb - dmin) / (dmax - dmin), vec3<f32>(0.0), vec3<f32>(1.0)) * max_idx;

    let r0 = min(u32(floor(norm.x)), n - 1u);
    let g0 = min(u32(floor(norm.y)), n - 1u);
    let b0 = min(u32(floor(norm.z)), n - 1u);

    let r1 = min(r0 + 1u, n - 1u);
    let g1 = min(g0 + 1u, n - 1u);
    let b1 = min(b0 + 1u, n - 1u);

    let dr = norm.x - f32(r0);
    let dg = norm.y - f32(g0);
    let db = norm.z - f32(b0);

    let c000 = lut_fetch(r0, g0, b0);
    let c111 = lut_fetch(r1, g1, b1);

    if dr >= dg {
        if dg >= db {
            let c100 = lut_fetch(r1, g0, b0);
            let c110 = lut_fetch(r1, g1, b0);
            return (1.0 - dr) * c000 + (dr - dg) * c100 + (dg - db) * c110 + db * c111;
        } else if dr >= db {
            let c100 = lut_fetch(r1, g0, b0);
            let c101 = lut_fetch(r1, g0, b1);
            return (1.0 - dr) * c000 + (dr - db) * c100 + (db - dg) * c101 + dg * c111;
        } else {
            let c001 = lut_fetch(r0, g0, b1);
            let c101 = lut_fetch(r1, g0, b1);
            return (1.0 - db) * c000 + (db - dr) * c001 + (dr - dg) * c101 + dg * c111;
        }
    } else {
        if db > dg {
            let c001 = lut_fetch(r0, g0, b1);
            let c011 = lut_fetch(r0, g1, b1);
            return (1.0 - db) * c000 + (db - dg) * c001 + (dg - dr) * c011 + dr * c111;
        } else if db > dr {
            let c010 = lut_fetch(r0, g1, b0);
            let c011 = lut_fetch(r0, g1, b1);
            return (1.0 - dg) * c000 + (dg - db) * c010 + (db - dr) * c011 + dr * c111;
        } else {
            let c010 = lut_fetch(r0, g1, b0);
            let c110 = lut_fetch(r1, g1, b0);
            return (1.0 - dg) * c000 + (dg - dr) * c010 + (dr - db) * c110 + db * c111;
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.width || gid.y >= u.height {
        return;
    }

    let cam_rgb = sample_yuv_10bit(gid.x, gid.y);
    let wb_mat = mat3x3<f32>(u.wb_col0.xyz, u.wb_col1.xyz, u.wb_col2.xyz);
    let exp_gain = exp2(u.exposure_ev);
    let is_clog3 = u.resolved_profile != 0u;

    // 1. Pre-LUT scene-linear Exposure & White Balance
    var pre_lut_encoded: vec3<f32>;
    var pq_nits: vec3<f32>;

    if is_clog3 {
        let lin = vec3<f32>(
            clog3_to_linear(cam_rgb.x),
            clog3_to_linear(cam_rgb.y),
            clog3_to_linear(cam_rgb.z),
        );
        let adapted = (wb_mat * lin) * exp_gain;
        pre_lut_encoded = vec3<f32>(
            linear_to_clog3(adapted.x),
            linear_to_clog3(adapted.y),
            linear_to_clog3(adapted.z),
        );

        // Strict C-Log 3 behavior: show raw flat log (mapped into 203-nit SDR diffuse white) until a LUT is picked
        if u.has_lut == 0u {
            let flat_nits = srgb_eotf(pre_lut_encoded) * 203.0;
            textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(flat_nits, 0.0));
            return;
        }

        let lut_pq = mix(pre_lut_encoded, sample_lut_tetrahedral(pre_lut_encoded), u.lut_strength);
        pq_nits = vec3<f32>(
            pq_to_nits(lut_pq.x),
            pq_to_nits(lut_pq.y),
            pq_to_nits(lut_pq.z),
        );
    } else {
        // HDR PQ BT.2020 input
        let nits_in = vec3<f32>(
            pq_to_nits(cam_rgb.x),
            pq_to_nits(cam_rgb.y),
            pq_to_nits(cam_rgb.z),
        );
        let adapted_nits = max((wb_mat * nits_in) * exp_gain, vec3<f32>(0.0));

        if u.has_lut == 1u {
            pre_lut_encoded = vec3<f32>(
                nits_to_pq(adapted_nits.x),
                nits_to_pq(adapted_nits.y),
                nits_to_pq(adapted_nits.z),
            );
            let lut_pq = mix(pre_lut_encoded, sample_lut_tetrahedral(pre_lut_encoded), u.lut_strength);
            pq_nits = vec3<f32>(
                pq_to_nits(lut_pq.x),
                pq_to_nits(lut_pq.y),
                pq_to_nits(lut_pq.z),
            );
        } else {
            pq_nits = adapted_nits;
        }
    }

    // 2. Post-LUT HDR Trim Stage in BT.2020 space
    var pq = vec3<f32>(
        nits_to_pq(max(pq_nits.x, 0.0)),
        nits_to_pq(max(pq_nits.y, 0.0)),
        nits_to_pq(max(pq_nits.z, 0.0)),
    );

    let luma_nits = 0.2627 * max(pq_nits.x, 0.0) + 0.6780 * max(pq_nits.y, 0.0) + 0.0593 * max(pq_nits.z, 0.0);
    let luma_pq = nits_to_pq(luma_nits);

    if abs(u.contrast) > 1e-4 {
        let pivot = 0.395;
        let c_factor = exp2((u.contrast / 100.0) * 0.65);
        pq = clamp((pq - vec3<f32>(pivot)) * c_factor + vec3<f32>(pivot), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if abs(u.blacks) > 1e-4 || abs(u.shadows) > 1e-4 || abs(u.highlights) > 1e-4 {
        let bw0 = 1.0 - smoothstep(0.0, 0.22, luma_pq);
        let black_w = bw0 * bw0;
        let shadow_w = (1.0 - smoothstep(0.10, 0.52, luma_pq)) * smoothstep(0.0, 0.14, luma_pq + 0.04);
        let highlight_w = smoothstep(0.42, 0.82, luma_pq);

        let delta = (u.blacks / 100.0) * 0.06 * black_w
            + (u.shadows / 100.0) * 0.12 * shadow_w
            + (u.highlights / 100.0) * 0.14 * highlight_w;

        pq = clamp(pq + vec3<f32>(delta), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    var out_nits = vec3<f32>(
        pq_to_nits(pq.x),
        pq_to_nits(pq.y),
        pq_to_nits(pq.z),
    );

    if abs(u.saturation) > 1e-4 || abs(u.vibrance) > 1e-4 {
        let y = 0.2627 * out_nits.x + 0.6780 * out_nits.y + 0.0593 * out_nits.z;
        let max_c = max(out_nits.x, max(out_nits.y, out_nits.z));
        let min_c = min(out_nits.x, min(out_nits.y, out_nits.z));
        let cur_sat = select(0.0, clamp((max_c - min_c) / max_c, 0.0, 1.0), max_c > 1e-4);

        let sat_gain = max(1.0 + u.saturation / 100.0, 0.0);
        let vib_gain = 1.0 + (u.vibrance / 100.0) * (1.0 - cur_sat);
        let total_chroma = max(sat_gain * vib_gain, 0.0);

        out_nits = max(vec3<f32>(y) + (out_nits - vec3<f32>(y)) * total_chroma, vec3<f32>(0.0));
    }

    if u.peak_rolloff_nits > 0.0 {
        let peak = max(out_nits.x, max(out_nits.y, out_nits.z));
        let knee = u.peak_rolloff_nits * 0.60;
        if peak > knee {
            let excess = peak - knee;
            let headroom = max(u.peak_rolloff_nits - knee, 1.0);
            let compressed = knee + headroom * (excess / (excess + headroom));
            out_nits = out_nits * (compressed / peak);
        }
    }

    out_nits = clamp(out_nits, vec3<f32>(0.0), vec3<f32>(10000.0));
    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_nits, 1.0));
}
