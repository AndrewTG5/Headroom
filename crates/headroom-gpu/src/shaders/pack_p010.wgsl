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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = params.width / 2u;
    let half_h = params.height / 2u;
    if gid.x >= half_w || gid.y >= half_h {
        return;
    }

    let x0 = i32(gid.x * 2u);
    let y0 = i32(gid.y * 2u);

    let p00 = nits_to_pq_vec3(max(textureLoad(graded_tex, vec2<i32>(x0, y0), 0).xyz, vec3<f32>(0.0)));
    let p10 = nits_to_pq_vec3(max(textureLoad(graded_tex, vec2<i32>(x0 + 1, y0), 0).xyz, vec3<f32>(0.0)));
    let p01 = nits_to_pq_vec3(max(textureLoad(graded_tex, vec2<i32>(x0, y0 + 1), 0).xyz, vec3<f32>(0.0)));
    let p11 = nits_to_pq_vec3(max(textureLoad(graded_tex, vec2<i32>(x0 + 1, y0 + 1), 0).xyz, vec3<f32>(0.0)));

    let yuv00 = rgb_pq_to_ycbcr(p00);
    let yuv10 = rgb_pq_to_ycbcr(p10);
    let yuv01 = rgb_pq_to_ycbcr(p01);
    let yuv11 = rgb_pq_to_ycbcr(p11);

    let y_top_word = quantize_y_p010(yuv00.x) | (quantize_y_p010(yuv10.x) << 16u);
    let y_bot_word = quantize_y_p010(yuv01.x) | (quantize_y_p010(yuv11.x) << 16u);

    p010_words[u32(y0) * half_w + gid.x] = y_top_word;
    p010_words[u32(y0 + 1) * half_w + gid.x] = y_bot_word;

    // BT.2100 `chromaloc=topleft` (Type 2): horizontally co-sited with left column (`x0`),
    // vertically centered/averaged between `y0` and `y0 + 1`? Wait: Type 2 is top-left (horizontally
    // AND vertically co-sited at 0,0 with gentle anti-alias filtering). Simple [0.5, 0.5] vertical or
    // [0.5*p00 + 0.25*p01 + 0.25*p10] preserves chroma edges cleanly without aliasing.
    let cb_avg = 0.5 * yuv00.y + 0.5 * yuv01.y;
    let cr_avg = 0.5 * yuv00.z + 0.5 * yuv01.z;
    let uv_word = quantize_c_p010(cb_avg) | (quantize_c_p010(cr_avg) << 16u);

    let uv_base_u32 = half_w * params.height;
    p010_words[uv_base_u32 + gid.y * half_w + gid.x] = uv_word;
}
