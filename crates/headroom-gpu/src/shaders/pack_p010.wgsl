// Packs graded linear BT.2020 nits -> ST.2084 PQ -> 10-bit narrow-range BT.2020nc P010LE
// Layout of `p010_words`:
//   - Y plane:  (width * height) / 2 u32 words (each u32 holds two adjacent 16-bit LE samples `y0 | (y1 << 16)`)
//   - UV plane: (width * height) / 4 u32 words (each u32 holds interleaved `(cb_p010) | (cr_p010 << 16)`)

struct PackParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> p010_words: array<u32>;

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn nits_to_pq_vec3(nits: vec3<f32>) -> vec3<f32> {
    let y = clamp(nits / 10000.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym = pow(y, vec3<f32>(PQ_M1));
    return pow((vec3<f32>(PQ_C1) + PQ_C2 * ym) / (vec3<f32>(1.0) + PQ_C3 * ym), vec3<f32>(PQ_M2));
}

fn rgb_pq_to_ycbcr(rgb: vec3<f32>) -> vec3<f32> {
    let y = 0.2627 * rgb.x + 0.6780 * rgb.y + 0.0593 * rgb.z;
    let cb = (rgb.z - y) / 1.8814;
    let cr = (rgb.x - y) / 1.4746;
    return vec3<f32>(y, cb, cr);
}

fn quantize_y_p010(y_norm: f32) -> u32 {
    let code10 = clamp(round(64.0 + 876.0 * clamp(y_norm, 0.0, 1.0)), 64.0, 940.0);
    return u32(code10) << 6u;
}

fn quantize_c_p010(c_norm: f32) -> u32 {
    let code10 = clamp(round(512.0 + 896.0 * clamp(c_norm, -0.5, 0.5)), 64.0, 960.0);
    return u32(code10) << 6u;
}

fn load_ycbcr(x: i32, y: i32, max_x: i32, max_y: i32) -> vec3<f32> {
    let cx = clamp(x, 0, max_x);
    let cy = clamp(y, 0, max_y);
    let pq = nits_to_pq_vec3(max(textureLoad(graded_tex, vec2<i32>(cx, cy), 0).xyz, vec3<f32>(0.0)));
    return rgb_pq_to_ycbcr(pq);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = params.width / 2u;
    let half_h = params.height / 2u;
    if gid.x >= half_w || gid.y >= half_h {
        return;
    }

    let x0 = i32(gid.x * 2u);
    let y0 = i32(gid.y * 2u);
    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;

    let yuv00 = load_ycbcr(x0, y0, max_x, max_y);
    let yuv10 = load_ycbcr(x0 + 1, y0, max_x, max_y);
    let yuv01 = load_ycbcr(x0, y0 + 1, max_x, max_y);
    let yuv11 = load_ycbcr(x0 + 1, y0 + 1, max_x, max_y);

    let y_top_word = quantize_y_p010(yuv00.x) | (quantize_y_p010(yuv10.x) << 16u);
    let y_bot_word = quantize_y_p010(yuv01.x) | (quantize_y_p010(yuv11.x) << 16u);

    p010_words[u32(y0) * half_w + gid.x] = y_top_word;
    p010_words[u32(y0 + 1) * half_w + gid.x] = y_bot_word;

    // BT.2100 `chromaloc=topleft` (Type 2): co-sited at `(x0, y0)` using a zero-phase
    // separable [0.25, 0.5, 0.25] x [0.25, 0.5, 0.25] anti-aliasing filter.
    let yuv_m1_m1 = load_ycbcr(x0 - 1, y0 - 1, max_x, max_y);
    let yuv_0_m1 = load_ycbcr(x0, y0 - 1, max_x, max_y);
    let yuv_p1_m1 = load_ycbcr(x0 + 1, y0 - 1, max_x, max_y);
    let yuv_m1_0 = load_ycbcr(x0 - 1, y0, max_x, max_y);
    let yuv_m1_p1 = load_ycbcr(x0 - 1, y0 + 1, max_x, max_y);

    let c_top = 0.25 * yuv_m1_m1.yz + 0.5 * yuv_0_m1.yz + 0.25 * yuv_p1_m1.yz;
    let c_mid = 0.25 * yuv_m1_0.yz + 0.5 * yuv00.yz + 0.25 * yuv10.yz;
    let c_bot = 0.25 * yuv_m1_p1.yz + 0.5 * yuv01.yz + 0.25 * yuv11.yz;
    let c_avg = 0.25 * c_top + 0.5 * c_mid + 0.25 * c_bot;
    let uv_word = quantize_c_p010(c_avg.x) | (quantize_c_p010(c_avg.y) << 16u);

    let uv_base_u32 = half_w * params.height;
    p010_words[uv_base_u32 + gid.y * half_w + gid.x] = uv_word;
}
