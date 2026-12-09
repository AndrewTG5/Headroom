//! HDR color science: SMPTE ST.2084 (PQ), Canon Log 3, Bradford chromatic adaptation,
//! Canon Cinema Gamut / BT.2020 / BT.709 / scRGB matrices, and CPU reference grading.

use std::sync::LazyLock;

#[cfg(any(test, feature = "test-ref"))]
use crate::grade::GradeParams;
use crate::grade::ResolvedColorProfile;

// SMPTE ST.2084 (PQ) constants
const PQ_M1: f32 = 2610.0 / 16384.0; // 0.1593017578125
const PQ_M2: f32 = 2523.0 / 32.0;    // 78.84375
const PQ_C1: f32 = 3424.0 / 4096.0;  // 0.8359375
const PQ_C2: f32 = 2413.0 / 128.0;   // 18.8515625
const PQ_C3: f32 = 2392.0 / 128.0;   // 18.6875

/// Decodes SMPTE ST.2084 PQ code value `[0.0, 1.0]` to absolute luminance in nits `[0.0, 10000.0]`.
#[inline]
pub fn pq_to_nits(pq: f32) -> f32 {
    if pq <= 0.0 {
        return 0.0;
    }
    let ep = pq.min(1.0).powf(1.0 / PQ_M2);
    let num = (ep - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * ep;
    10000.0 * (num / den.max(1e-8)).powf(1.0 / PQ_M1)
}

/// Encodes absolute luminance in nits `[0.0, 10000.0]` to SMPTE ST.2084 PQ `[0.0, 1.0]`.
#[inline]
pub fn nits_to_pq(nits: f32) -> f32 {
    if nits <= 0.0 {
        return 0.0;
    }
    let y = (nits / 10000.0).clamp(0.0, 1.0);
    let ym = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym)).powf(PQ_M2)
}

// Canon Log 3 piecewise constants (normalized [0, 1] code value <-> scene linear reflection)
const CLOG3_CUT_LIN: f32 = 0.014;
const CLOG3_K: f32 = 0.428_899_1;
const CLOG3_SCALE: f32 = 14.98325;
const CLOG3_SLOPE: f32 = 2.3069815;
const CLOG3_ZERO: f32 = 0.073_059_36;
const CLOG3_POS_CV: f32 = CLOG3_SLOPE * CLOG3_CUT_LIN + CLOG3_ZERO; // 0.105357102
const CLOG3_NEG_CV: f32 = -CLOG3_SLOPE * CLOG3_CUT_LIN + CLOG3_ZERO; // 0.040761620
const CLOG3_POS_OFF: f32 = 0.06988663;
const CLOG3_NEG_OFF: f32 = 0.07623209;

/// Encodes scene-linear reflection `x` (`0.18` = 18% grey) into normalized Canon Log 3 `[0.0, 1.0]`.
#[inline]
pub fn linear_to_clog3(x: f32) -> f32 {
    if x > CLOG3_CUT_LIN {
        CLOG3_K * (CLOG3_SCALE * x + 1.0).log10() + CLOG3_POS_OFF
    } else if x < -CLOG3_CUT_LIN {
        -CLOG3_K * (-CLOG3_SCALE * x + 1.0).log10() + CLOG3_NEG_OFF
    } else {
        CLOG3_SLOPE * x + CLOG3_ZERO
    }
}

/// Decodes normalized Canon Log 3 code value `[0.0, 1.0]` back to scene-linear reflection.
#[inline]
pub fn clog3_to_linear(cv: f32) -> f32 {
    if cv > CLOG3_POS_CV {
        (10.0_f32.powf((cv - CLOG3_POS_OFF) / CLOG3_K) - 1.0) / CLOG3_SCALE
    } else if cv < CLOG3_NEG_CV {
        -(10.0_f32.powf((CLOG3_NEG_OFF - cv) / CLOG3_K) - 1.0) / CLOG3_SCALE
    } else {
        (cv - CLOG3_ZERO) / CLOG3_SLOPE
    }
}

/// 3x3 row-major matrix (`out[i] = sum_j m[i][j] * v[j]`).
pub type Mat3 = [[f32; 3]; 3];

pub const MAT3_IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
pub fn mat3_mul_vec(m: Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat3_inv(m: Mat3) -> Mat3 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;

    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

/// Builds an RGB -> CIE XYZ (D65) 3x3 matrix from CIE xy primaries and white point.
pub fn rgb_to_xyz_matrix(r_xy: [f32; 2], g_xy: [f32; 2], b_xy: [f32; 2], w_xy: [f32; 2]) -> Mat3 {
    let to_xyz = |[x, y]: [f32; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let r = to_xyz(r_xy);
    let g = to_xyz(g_xy);
    let b = to_xyz(b_xy);
    let w = to_xyz(w_xy);

    let prim = [
        [r[0], g[0], b[0]],
        [r[1], g[1], b[1]],
        [r[2], g[2], b[2]],
    ];
    let s = mat3_mul_vec(mat3_inv(prim), w);
    [
        [prim[0][0] * s[0], prim[0][1] * s[1], prim[0][2] * s[2]],
        [prim[1][0] * s[0], prim[1][1] * s[1], prim[1][2] * s[2]],
        [prim[2][0] * s[0], prim[2][1] * s[1], prim[2][2] * s[2]],
    ]
}

const D65_XY: [f32; 2] = [0.3127, 0.3290];

static BT2020_TO_XYZ: LazyLock<Mat3> =
    LazyLock::new(|| rgb_to_xyz_matrix([0.708, 0.292], [0.170, 0.797], [0.131, 0.046], D65_XY));
static BT709_TO_XYZ: LazyLock<Mat3> =
    LazyLock::new(|| rgb_to_xyz_matrix([0.640, 0.330], [0.300, 0.600], [0.150, 0.060], D65_XY));
static CINEMA_GAMUT_TO_XYZ: LazyLock<Mat3> =
    LazyLock::new(|| rgb_to_xyz_matrix([0.740, 0.270], [0.170, 1.140], [0.080, -0.100], D65_XY));
static DCI_P3_D65_TO_XYZ: LazyLock<Mat3> =
    LazyLock::new(|| rgb_to_xyz_matrix([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], D65_XY));
static BT2020_TO_SCRGB: LazyLock<Mat3> =
    LazyLock::new(|| mat3_mul(mat3_inv(*BT709_TO_XYZ), *BT2020_TO_XYZ));
static BT2020_TO_P3_D65: LazyLock<Mat3> =
    LazyLock::new(|| mat3_mul(mat3_inv(*DCI_P3_D65_TO_XYZ), *BT2020_TO_XYZ));
static CINEMA_GAMUT_TO_BT2020: LazyLock<Mat3> =
    LazyLock::new(|| mat3_mul(mat3_inv(*BT2020_TO_XYZ), *CINEMA_GAMUT_TO_XYZ));
static BT709_TO_BT2020: LazyLock<Mat3> =
    LazyLock::new(|| mat3_mul(mat3_inv(*BT2020_TO_XYZ), *BT709_TO_XYZ));
static BRADFORD_INV: LazyLock<Mat3> = LazyLock::new(|| mat3_inv(BRADFORD));

/// ITU-R BT.2020 RGB -> XYZ (D65)
pub fn bt2020_to_xyz() -> Mat3 {
    *BT2020_TO_XYZ
}

/// ITU-R BT.709 / sRGB RGB -> XYZ (D65)
pub fn bt709_to_xyz() -> Mat3 {
    *BT709_TO_XYZ
}

/// Canon Cinema Gamut RGB -> XYZ (D65)
pub fn cinema_gamut_to_xyz() -> Mat3 {
    *CINEMA_GAMUT_TO_XYZ
}

/// Display P3 / DCI-P3 D65 RGB -> XYZ (D65)
pub fn dci_p3_d65_to_xyz() -> Mat3 {
    *DCI_P3_D65_TO_XYZ
}

/// Linear BT.2020 -> Linear BT.709 / sRGB (used for Windows scRGB swapchain output, preserving negative wide-gamut excursions).
pub fn bt2020_to_scrgb_matrix() -> Mat3 {
    *BT2020_TO_SCRGB
}

/// Linear BT.2020 -> Linear Display P3 (D65) for gamut-tier classification.
pub fn bt2020_to_p3_d65_matrix() -> Mat3 {
    *BT2020_TO_P3_D65
}

/// Linear Canon Cinema Gamut -> Linear BT.2020.
pub fn cinema_gamut_to_bt2020_matrix() -> Mat3 {
    *CINEMA_GAMUT_TO_BT2020
}

/// Linear BT.709 -> Linear BT.2020.
pub fn bt709_to_bt2020_matrix() -> Mat3 {
    *BT709_TO_BT2020
}

/// Smallest standard color gamut enclosing a linear BT.2020 RGB sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamutTier {
    Rec709,
    DciP3,
    Bt2020,
}

impl GamutTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rec709 => "Rec.709",
            Self::DciP3 => "P3",
            Self::Bt2020 => "BT.2020",
        }
    }
}

/// Classifies a linear BT.2020 RGB triplet (in nits) into `Rec.709`, `P3`, or `BT.2020`.
pub fn classify_gamut_tier(bt2020_nits: [f32; 3]) -> GamutTier {
    let r = bt2020_nits[0].max(0.0);
    let g = bt2020_nits[1].max(0.0);
    let b = bt2020_nits[2].max(0.0);
    let peak = r.max(g).max(b);
    if peak < 0.02 {
        return GamutTier::Rec709;
    }

    let norm = [r / peak, g / peak, b / peak];
    let rgb_709 = mat3_mul_vec(bt2020_to_scrgb_matrix(), norm);
    // Tolerance of -0.0015 (~1.3 10-bit LSBs) avoids neutral-grey YCbCr rounding noise without swallowing subtle P3 colors
    if rgb_709[0] >= -0.0015 && rgb_709[1] >= -0.0015 && rgb_709[2] >= -0.0015 {
        return GamutTier::Rec709;
    }

    let rgb_p3 = mat3_mul_vec(bt2020_to_p3_d65_matrix(), norm);
    if rgb_p3[0] >= -0.0015 && rgb_p3[1] >= -0.0015 && rgb_p3[2] >= -0.0015 {
        return GamutTier::DciP3;
    }

    GamutTier::Bt2020
}

/// Complete HDR colorist inspection metrics for a single graded pixel under the cursor.
#[derive(Debug, Clone, Copy)]
pub struct PixelLoupeInfo {
    pub x: u32,
    pub y: u32,
    pub luma_nits: f32,
    pub rgb_nits: [f32; 3],
    /// Narrow-range 10-bit PQ video code values (`64..=940`).
    pub rgb_pq_cv10: [u16; 3],
    /// Exposure stops relative to 18% HDR diffuse grey (`36.5 nits` = `0.18 * 203 nits`).
    pub stops_vs_18pct_grey: f32,
    pub gamut_tier: GamutTier,
    /// Softly tone-mapped sRGB 8-bit preview swatch `[R, G, B]`.
    pub srgb_swatch: [u8; 3],
}

pub const HDR_18PCT_GREY_NITS: f32 = 36.5;

impl PixelLoupeInfo {
    pub fn from_bt2020_nits(x: u32, y: u32, raw_nits: [f32; 3]) -> Self {
        let rgb_nits = [
            raw_nits[0].clamp(0.0, 10000.0),
            raw_nits[1].clamp(0.0, 10000.0),
            raw_nits[2].clamp(0.0, 10000.0),
        ];
        let luma_nits = 0.2627 * rgb_nits[0] + 0.6780 * rgb_nits[1] + 0.0593 * rgb_nits[2];
        let to_cv10 = |n: f32| -> u16 {
            (64.0 + 876.0 * nits_to_pq(n)).round().clamp(64.0, 940.0) as u16
        };
        let rgb_pq_cv10 = [
            to_cv10(rgb_nits[0]),
            to_cv10(rgb_nits[1]),
            to_cv10(rgb_nits[2]),
        ];
        let stops_vs_18pct_grey = (luma_nits.max(0.0001) / HDR_18PCT_GREY_NITS).log2();
        let gamut_tier = classify_gamut_tier(rgb_nits);
        let srgb_swatch = tonemap_bt2020_nits_to_srgb8(rgb_nits);

        Self {
            x,
            y,
            luma_nits,
            rgb_nits,
            rgb_pq_cv10,
            stops_vs_18pct_grey,
            gamut_tier,
            srgb_swatch,
        }
    }
}

/// Lightweight Reinhard HDR BT.2020 nits -> sRGB 8-bit tone-mapper used for UI swatches and filmstrip thumbnails.
#[inline]
pub fn tonemap_bt2020_nits_to_srgb8(bt2020_nits: [f32; 3]) -> [u8; 3] {
    // Normalize 203-nit HDR diffuse white to 1.0, apply luminance-preserving Reinhard shoulder, convert to sRGB
    let norm = [
        (bt2020_nits[0].max(0.0)) / 203.0,
        (bt2020_nits[1].max(0.0)) / 203.0,
        (bt2020_nits[2].max(0.0)) / 203.0,
    ];
    let peak = norm[0].max(norm[1]).max(norm[2]);
    let mapped_scale = if peak > 1e-5 {
        let compressed = peak / (1.0 + 0.35 * peak);
        (compressed * 1.35) / peak
    } else {
        1.0
    };
    let bt2020_tm = [
        norm[0] * mapped_scale,
        norm[1] * mapped_scale,
        norm[2] * mapped_scale,
    ];
    let lin_709 = mat3_mul_vec(bt2020_to_scrgb_matrix(), bt2020_tm);
    let to_srgb8 = |c: f32| -> u8 {
        let v = c.clamp(0.0, 1.0);
        let g = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (g.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [
        to_srgb8(lin_709[0]),
        to_srgb8(lin_709[1]),
        to_srgb8(lin_709[2]),
    ]
}

const BRADFORD: Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Computes a 3x3 scene-linear white balance matrix in the given input profile's native RGB gamut
/// using Bradford LMS chromatic adaptation. `temp` and `tint` in `[-100.0, 100.0]`.
/// Guaranteed exact identity at `(0.0, 0.0)`.
pub fn white_balance_matrix(profile: ResolvedColorProfile, temp: f32, tint: f32) -> Mat3 {
    if temp.abs() < 1e-5 && tint.abs() < 1e-5 {
        return MAT3_IDENTITY;
    }

    let cam_to_xyz = match profile {
        ResolvedColorProfile::HdrPqBt2020 | ResolvedColorProfile::CLog3Bt2020 => bt2020_to_xyz(),
        ResolvedColorProfile::CLog3CinemaGamut => cinema_gamut_to_xyz(),
        ResolvedColorProfile::CLog3Bt709 => bt709_to_xyz(),
    };
    let xyz_to_cam = mat3_inv(cam_to_xyz);
    let bradford_inv = *BRADFORD_INV;

    // Smooth perceptual LMS cone gain shifts:
    // +temp warms image (boosts L, attenuates S); +tint shifts magenta (attenuates M, boosts L/S)
    let t = (temp / 100.0).clamp(-1.5, 1.5);
    let m = (tint / 100.0).clamp(-1.5, 1.5);

    let l_gain = (0.32 * t + 0.16 * m).exp();
    let m_gain = (-0.28 * m).exp();
    let s_gain = (-0.52 * t + 0.16 * m).exp();

    // Normalize luminance on D65 neutral [1, 1, 1] so WB preserves overall exposure
    let d65_xyz = mat3_mul_vec(cam_to_xyz, [1.0, 1.0, 1.0]);
    let lms_d65 = mat3_mul_vec(BRADFORD, d65_xyz);
    let adapted_lms_d65 = [
        lms_d65[0] * l_gain,
        lms_d65[1] * m_gain,
        lms_d65[2] * s_gain,
    ];
    let adapted_xyz_d65 = mat3_mul_vec(bradford_inv, adapted_lms_d65);
    let y_norm = (d65_xyz[1] / adapted_xyz_d65[1].max(1e-6)).clamp(0.25, 4.0);

    let diag = [
        [l_gain * y_norm, 0.0, 0.0],
        [0.0, m_gain * y_norm, 0.0],
        [0.0, 0.0, s_gain * y_norm],
    ];

    let xyz_adapt = mat3_mul(bradford_inv, mat3_mul(diag, BRADFORD));
    mat3_mul(xyz_to_cam, mat3_mul(xyz_adapt, cam_to_xyz))
}

/// Packs a row-major `Mat3` into three 16-byte-aligned column vectors (`mat3x3<f32>` layout in WGSL uniforms).
pub fn mat3_to_wgsl_cols(m: Mat3) -> [[f32; 4]; 3] {
    [
        [m[0][0], m[1][0], m[2][0], 0.0],
        [m[0][1], m[1][1], m[2][1], 0.0],
        [m[0][2], m[1][2], m[2][2], 0.0],
    ]
}

/// Applies post-LUT HDR trim adjustments in linear BT.2020 nits (CPU reference matching `grade.wgsl`).
#[cfg(any(test, feature = "test-ref"))]
pub fn apply_post_lut_hdr_trim(nits_rgb: [f32; 3], params: &GradeParams) -> [f32; 3] {
    // Convert each channel into perceptual PQ [0, 1] for tonal zone shaping
    let mut pq = [
        nits_to_pq(nits_rgb[0].max(0.0)),
        nits_to_pq(nits_rgb[1].max(0.0)),
        nits_to_pq(nits_rgb[2].max(0.0)),
    ];

    let luma_nits =
        0.2627 * nits_rgb[0].max(0.0) + 0.6780 * nits_rgb[1].max(0.0) + 0.0593 * nits_rgb[2].max(0.0);
    let luma_pq = nits_to_pq(luma_nits);

    // 1. Pivoted contrast in PQ domain around 18% HDR diffuse grey (~36.5 nits, PQ ~ 0.395)
    if params.contrast.abs() > 1e-4 {
        let pivot = 0.395_f32;
        let c_factor = 2.0_f32.powf((params.contrast / 100.0) * 0.65);
        for ch in &mut pq {
            *ch = ((*ch - pivot) * c_factor + pivot).clamp(0.0, 1.0);
        }
    }

    // 2. Blacks, Shadows, Highlights tonal zone offsets in PQ domain
    if params.blacks.abs() > 1e-4 || params.shadows.abs() > 1e-4 || params.highlights.abs() > 1e-4 {
        let black_w = (1.0 - smoothstep(0.0, 0.22, luma_pq)).powi(2);
        let shadow_w = (1.0 - smoothstep(0.10, 0.52, luma_pq)) * smoothstep(0.0, 0.14, luma_pq + 0.04);
        let highlight_w = smoothstep(0.42, 0.82, luma_pq);

        let delta = (params.blacks / 100.0) * 0.06 * black_w
            + (params.shadows / 100.0) * 0.12 * shadow_w
            + (params.highlights / 100.0) * 0.14 * highlight_w;

        for ch in &mut pq {
            *ch = (*ch + delta).clamp(0.0, 1.0);
        }
    }

    let mut out_nits = [pq_to_nits(pq[0]), pq_to_nits(pq[1]), pq_to_nits(pq[2])];

    // 3. Hue-preserving saturation & vibrance in linear BT.2020 relative to BT.2100 luma
    if params.saturation.abs() > 1e-4 || params.vibrance.abs() > 1e-4 {
        let y = 0.2627 * out_nits[0] + 0.6780 * out_nits[1] + 0.0593 * out_nits[2];
        let max_c = out_nits[0].max(out_nits[1]).max(out_nits[2]);
        let min_c = out_nits[0].min(out_nits[1]).min(out_nits[2]);
        let cur_sat = if max_c > 1e-4 {
            ((max_c - min_c) / max_c).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let sat_gain = (1.0 + params.saturation / 100.0).max(0.0);
        let vib_gain = 1.0 + (params.vibrance / 100.0) * (1.0 - cur_sat);
        let total_chroma = (sat_gain * vib_gain).max(0.0);

        for ch in &mut out_nits {
            *ch = (y + (*ch - y) * total_chroma).max(0.0);
        }
    }

    // 4. Optional soft-knee highlight peak roll-off (preserves RGB ratios / hue)
    if let Some(ceiling) = params.peak_rolloff.ceiling_nits() {
        let peak = out_nits[0].max(out_nits[1]).max(out_nits[2]);
        let knee = ceiling * 0.60;
        if peak > knee {
            let excess = peak - knee;
            let headroom = (ceiling - knee).max(1.0);
            let compressed = knee + headroom * (excess / (excess + headroom));
            let scale = compressed / peak;
            for ch in &mut out_nits {
                *ch *= scale;
            }
        }
    }

    out_nits
}

#[cfg(any(test, feature = "test-ref"))]
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_roundtrip_accuracy() {
        for &nits in &[0.0_f32, 0.005, 1.0, 36.5, 100.0, 203.0, 1000.0, 4000.0, 10000.0] {
            let pq = nits_to_pq(nits);
            let back = pq_to_nits(pq);
            let tol = (nits * 2e-4).max(1e-4);
            assert!(
                (back - nits).abs() <= tol,
                "PQ roundtrip mismatch at {nits} nits: got {back} (pq={pq})"
            );
        }
    }

    #[test]
    fn clog3_roundtrip_and_continuity() {
        for &lin in &[-0.05_f32, -0.014, -0.005, 0.0, 0.005, 0.014, 0.18, 1.0, 8.0] {
            let cv = linear_to_clog3(lin);
            let back = clog3_to_linear(cv);
            assert!(
                (back - lin).abs() < 1e-5,
                "C-Log 3 roundtrip mismatch at {lin}: cv={cv}, back={back}"
            );
        }
        // Check C0 continuity across +/-0.014 splice points
        let left_pos = linear_to_clog3(0.014 - 1e-6);
        let right_pos = linear_to_clog3(0.014 + 1e-6);
        assert!((left_pos - right_pos).abs() < 1e-5);
    }

    #[test]
    fn white_balance_identity_and_neutral_shift() {
        let id = white_balance_matrix(ResolvedColorProfile::CLog3CinemaGamut, 0.0, 0.0);
        assert_eq!(id, MAT3_IDENTITY);

        let warm = white_balance_matrix(ResolvedColorProfile::HdrPqBt2020, 40.0, 0.0);
        let rgb = mat3_mul_vec(warm, [1.0, 1.0, 1.0]);
        assert!(rgb[0] > rgb[2], "Positive temperature must warm R relative to B: {rgb:?}");
    }

    #[test]
    fn gamut_tier_and_loupe_metrics_classify_accurately() {
        // Pure BT.2020 Green primary [0, 200, 0] lies strictly outside both Rec.709 and DCI-P3
        assert_eq!(classify_gamut_tier([0.0, 200.0, 0.0]), GamutTier::Bt2020);

        // Pure DCI-P3 Red converted into BT.2020 lies outside Rec.709 but inside P3
        let p3_to_bt2020 = mat3_mul(mat3_inv(bt2020_to_xyz()), dci_p3_d65_to_xyz());
        let p3_red_in_2020 = mat3_mul_vec(p3_to_bt2020, [200.0, 0.0, 0.0]);
        assert_eq!(classify_gamut_tier(p3_red_in_2020), GamutTier::DciP3);

        // Pure Rec.709 Red converted into BT.2020 lies inside Rec.709
        let r709_to_bt2020 = mat3_mul(mat3_inv(bt2020_to_xyz()), bt709_to_xyz());
        let r709_red_in_2020 = mat3_mul_vec(r709_to_bt2020, [200.0, 0.0, 0.0]);
        assert_eq!(classify_gamut_tier(r709_red_in_2020), GamutTier::Rec709);

        // 18% grey (36.5 nits) must read 0.00 EV stops
        let loupe = PixelLoupeInfo::from_bt2020_nits(100, 200, [36.5, 36.5, 36.5]);
        assert!(loupe.stops_vs_18pct_grey.abs() < 1e-4);
        assert_eq!(loupe.gamut_tier, GamutTier::Rec709);
    }
}
