// Downscales graded linear BT.2020 nits -> ST.2084 PQ -> packed 32-bit RGB10A2 (little-endian u32)
// Layout of each output u32 pixel (matches OpenGL ES 3.0 GL_RGBA + GL_UNSIGNED_INT_2_10_10_10_REV):
//   - bits [9:0]   = R (10-bit PQ, 0..1023)
//   - bits [19:10] = G (10-bit PQ, 0..1023)
//   - bits [29:20] = B (10-bit PQ, 0..1023)
//   - bits [31:30] = A (2-bit, always 3u = 1.0)

struct CompanionPackParams {
    out_w: u32,
    out_h: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: CompanionPackParams;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> out_pixels: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.out_w || gid.y >= params.out_h {
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5))
        / vec2<f32>(f32(params.out_w), f32(params.out_h));
    let nits = max(textureSampleLevel(graded_tex, linear_sampler, uv, 0.0).xyz, vec3<f32>(0.0));
    let pq = clamp(nits_to_pq_vec3(nits), vec3<f32>(0.0), vec3<f32>(1.0));

    let r10 = u32(round(pq.x * 1023.0));
    let g10 = u32(round(pq.y * 1023.0));
    let b10 = u32(round(pq.z * 1023.0));

    out_pixels[gid.y * params.out_w + gid.x] = r10 | (g10 << 10u) | (b10 << 20u) | (3u << 30u);
}
