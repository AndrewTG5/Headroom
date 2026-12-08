// 1-invocation GPU texel reader for the Live Cursor Pixel Loupe (16-byte readback, <0.03 ms)

struct ProbeParams {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

@group(0) @binding(0) var<uniform> params: ProbeParams;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> probe_out: array<vec4<f32>, 1>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    if params.width == 0u || params.height == 0u {
        probe_out[0] = vec4<f32>(0.0);
        return;
    }
    let px = i32(min(params.x, params.width - 1u));
    let py = i32(min(params.y, params.height - 1u));
    probe_out[0] = textureLoad(graded_tex, vec2<i32>(px, py), 0);
}
