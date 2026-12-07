// 256-bin ST.2084 PQ RGB + BT.2100 Luminance Histogram Compute Shader
// Layout of `hist_out` (1024 x u32):
//   [0..256]   = Red bins
//   [256..512] = Green bins
//   [512..768] = Blue bins
//   [768..1024]= Luminance bins

struct HistParams {
    width: u32,
    height: u32,
    stride: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: HistParams;
@group(0) @binding(1) var graded_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> hist_out: array<atomic<u32>, 1024>;

var<workgroup> local_bins: array<atomic<u32>, 1024>;

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn nits_to_pq_bin(nits: f32) -> u32 {
    if nits <= 0.0 {
        return 0u;
    }
    let y = clamp(nits / 10000.0, 0.0, 1.0);
    let ym = pow(y, PQ_M1);
    let pq = pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
    return min(u32(round(clamp(pq, 0.0, 1.0) * 255.0)), 255u);
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // Clear shared workgroup histogram (256 threads clear 4 entries each = 1024)
    for (var i = 0u; i < 4u; i = i + 1u) {
        atomicStore(&local_bins[lid + i * 256u], 0u);
    }
    workgroupBarrier();

    let px = gid.x * params.stride;
    let py = gid.y * params.stride;
    if px < params.width && py < params.height {
        let nits = max(textureLoad(graded_tex, vec2<i32>(i32(px), i32(py)), 0).xyz, vec3<f32>(0.0));
        let luma = 0.2627 * nits.x + 0.6780 * nits.y + 0.0593 * nits.z;

        let rb = nits_to_pq_bin(nits.x);
        let gb = nits_to_pq_bin(nits.y);
        let bb = nits_to_pq_bin(nits.z);
        let yb = nits_to_pq_bin(luma);

        atomicAdd(&local_bins[rb], 1u);
        atomicAdd(&local_bins[256u + gb], 1u);
        atomicAdd(&local_bins[512u + bb], 1u);
        atomicAdd(&local_bins[768u + yb], 1u);
    }
    workgroupBarrier();

    for (var i = 0u; i < 4u; i = i + 1u) {
        let idx = lid + i * 256u;
        let val = atomicLoad(&local_bins[idx]);
        if val > 0u {
            atomicAdd(&hist_out[idx], val);
        }
    }
}
