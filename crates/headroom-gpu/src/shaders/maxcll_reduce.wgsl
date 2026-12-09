// Two-pass CTA-861.3 per-frame MaxCLL (Peak MaxRGB) & MaxFALL (Mean MaxRGB) reduction

struct ReduceParams {
    width: u32,
    height: u32,
    num_workgroups: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> partial_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> final_out: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> accum_out: array<vec2<f32>>;

var<workgroup> wg_max: array<f32, 256>;
var<workgroup> wg_sum: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn reduce_workgroups(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Each thread processes a 2x2 pixel block
    let base_x = gid.x * 2u;
    let base_y = gid.y * 2u;

    var local_max = 0.0;
    var local_sum = 0.0;

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let py = base_y + dy;
        if py < params.height {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let px = base_x + dx;
                if px < params.width {
                    let rgb = clamp(
                        textureLoad(graded_tex, vec2<i32>(i32(px), i32(py)), 0).xyz,
                        vec3<f32>(0.0),
                        vec3<f32>(10000.0),
                    );
                    let m = max(rgb.x, max(rgb.y, rgb.z));
                    local_max = max(local_max, m);
                    local_sum = local_sum + m;
                }
            }
        }
    }

    wg_max[lid] = local_max;
    wg_sum[lid] = local_sum;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            wg_max[lid] = max(wg_max[lid], wg_max[lid + stride]);
            wg_sum[lid] = wg_sum[lid] + wg_sum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let flat_wg = wgid.x + wgid.y * nwg.x;
        partial_out[flat_wg] = vec2<f32>(wg_max[0], wg_sum[0]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn reduce_final(@builtin(local_invocation_index) lid: u32) {
    var m = 0.0;
    var s = 0.0;

    var idx = lid;
    loop {
        if idx >= params.num_workgroups {
            break;
        }
        let item = partial_out[idx];
        m = max(m, item.x);
        s = s + item.y;
        idx = idx + 256u;
    }

    wg_max[lid] = m;
    wg_sum[lid] = s;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            wg_max[lid] = max(wg_max[lid], wg_max[lid + stride]);
            wg_sum[lid] = wg_sum[lid] + wg_sum[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let total_pixels = max(f32(params.width) * f32(params.height), 1.0);
        let frame_peak = wg_max[0];
        let frame_avg = wg_sum[0] / total_pixels;
        final_out[0] = vec2<f32>(frame_peak, frame_avg);
        let prev = accum_out[0];
        accum_out[0] = vec2<f32>(max(prev.x, frame_peak), max(prev.y, frame_avg));
    }
}
