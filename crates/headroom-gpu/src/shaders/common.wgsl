// Shared HDR color science constants & transfer functions prepended to Headroom WGSL shaders.

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

const BT2100_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.6780, 0.0593);

const CLOG3_CUT_LIN: f32 = 0.014;
const CLOG3_K: f32 = 0.4288991;
const CLOG3_SCALE: f32 = 14.98325;
const CLOG3_SLOPE: f32 = 2.3069815;
const CLOG3_ZERO: f32 = 0.07305936;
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

fn pq_to_nits_vec3(pq: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pq_to_nits(pq.x), pq_to_nits(pq.y), pq_to_nits(pq.z));
}

fn nits_to_pq(nits: f32) -> f32 {
    if nits <= 0.0 {
        return 0.0;
    }
    let y = clamp(nits / 10000.0, 0.0, 1.0);
    let ym = pow(y, PQ_M1);
    return pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
}

fn nits_to_pq_vec3(nits: vec3<f32>) -> vec3<f32> {
    let y = clamp(nits / 10000.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym = pow(max(y, vec3<f32>(1e-12)), vec3<f32>(PQ_M1));
    let pq = pow(
        (vec3<f32>(PQ_C1) + PQ_C2 * ym) / (vec3<f32>(1.0) + PQ_C3 * ym),
        vec3<f32>(PQ_M2),
    );
    return select(vec3<f32>(0.0), pq, nits > vec3<f32>(0.0));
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
