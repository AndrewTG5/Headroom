use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::hdr_meta::Hdr10Measurement;

/// Concrete camera color space + transfer curve resolved from metadata or user override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ResolvedColorProfile {
    #[default]
    HdrPqBt2020,
    CLog3CinemaGamut,
    CLog3Bt2020,
    CLog3Bt709,
}

impl ResolvedColorProfile {
    pub fn is_clog3(self) -> bool {
        !matches!(self, Self::HdrPqBt2020)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HdrPqBt2020 => "HDR PQ (BT.2020)",
            Self::CLog3CinemaGamut => "C-Log 3 (Cinema Gamut)",
            Self::CLog3Bt2020 => "C-Log 3 (BT.2020)",
            Self::CLog3Bt709 => "C-Log 3 (BT.709)",
        }
    }
}

/// User-facing input profile selection in the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum InputColorProfile {
    #[default]
    Auto,
    HdrPqBt2020,
    CLog3CinemaGamut,
    CLog3Bt2020,
    CLog3Bt709,
}

impl InputColorProfile {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::HdrPqBt2020,
        Self::CLog3CinemaGamut,
        Self::CLog3Bt2020,
        Self::CLog3Bt709,
    ];

    pub fn fixed(self) -> Option<ResolvedColorProfile> {
        match self {
            Self::Auto => None,
            Self::HdrPqBt2020 => Some(ResolvedColorProfile::HdrPqBt2020),
            Self::CLog3CinemaGamut => Some(ResolvedColorProfile::CLog3CinemaGamut),
            Self::CLog3Bt2020 => Some(ResolvedColorProfile::CLog3Bt2020),
            Self::CLog3Bt709 => Some(ResolvedColorProfile::CLog3Bt709),
        }
    }

    pub fn resolve(self, detected: ResolvedColorProfile) -> ResolvedColorProfile {
        self.fixed().unwrap_or(detected)
    }

    pub fn label(self, detected: Option<ResolvedColorProfile>) -> String {
        match self.fixed() {
            Some(profile) => profile.label().to_owned(),
            None => match detected {
                Some(det) => format!("Auto ({})", det.label()),
                None => "Auto".to_owned(),
            },
        }
    }
}

/// Soft-knee highlight roll-off ceiling in nits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PeakRolloff {
    #[default]
    Off,
    Nits1000,
    Nits2000,
    Nits4000,
}

impl PeakRolloff {
    pub const ALL: [Self; 4] = [Self::Off, Self::Nits1000, Self::Nits2000, Self::Nits4000];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off (Unclamped PQ)",
            Self::Nits1000 => "1000 nits (Soft Knee)",
            Self::Nits2000 => "2000 nits (Soft Knee)",
            Self::Nits4000 => "4000 nits (Soft Knee)",
        }
    }

    pub fn ceiling_nits(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::Nits1000 => Some(1000.0),
            Self::Nits2000 => Some(2000.0),
            Self::Nits4000 => Some(4000.0),
        }
    }
}

/// Complete in-memory color grading parameters for a clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradeParams {
    pub input_profile: InputColorProfile,
    /// Pre-LUT Bradford white balance temperature (-100.0 cool .. +100.0 warm).
    pub wb_temp: f32,
    /// Pre-LUT Bradford white balance tint (-100.0 green .. +100.0 magenta).
    pub wb_tint: f32,
    /// Pre-LUT scene-linear exposure adjustment in EV stops (-5.0 .. +5.0).
    pub exposure_ev: f32,
    /// Optional path to a `.cube` 3D LUT file.
    pub lut_path: Option<PathBuf>,
    /// Blend strength of the `.cube` LUT (0.0 .. 1.0).
    pub lut_strength: f32,
    /// Post-LUT contrast (-100.0 .. +100.0), pivoted at HDR mid-grey.
    pub contrast: f32,
    /// Post-LUT highlight recovery/boost (-100.0 .. +100.0).
    pub highlights: f32,
    /// Post-LUT shadow lift/deepen (-100.0 .. +100.0).
    pub shadows: f32,
    /// Post-LUT black floor offset (-100.0 .. +100.0).
    pub blacks: f32,
    /// Post-LUT skin/mid-saturation selective vibrance (-100.0 .. +100.0).
    pub vibrance: f32,
    /// Post-LUT global chroma saturation (-100.0 .. +100.0).
    pub saturation: f32,
    /// Post-LUT soft-knee highlight ceiling.
    pub peak_rolloff: PeakRolloff,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            input_profile: InputColorProfile::Auto,
            wb_temp: 0.0,
            wb_tint: 0.0,
            exposure_ev: 0.0,
            lut_path: None,
            lut_strength: 1.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            blacks: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            peak_rolloff: PeakRolloff::Off,
        }
    }
}

impl GradeParams {
    pub fn has_active_lut(&self) -> bool {
        self.lut_path.is_some() && self.lut_strength > 1e-5
    }

    pub fn has_pre_lut_adjustments(&self) -> bool {
        self.wb_temp.abs() > 1e-4 || self.wb_tint.abs() > 1e-4 || self.exposure_ev.abs() > 1e-4
    }

    pub fn has_tonal_zone_adjustments(&self) -> bool {
        self.contrast.abs() > 1e-4
            || self.highlights.abs() > 1e-4
            || self.shadows.abs() > 1e-4
            || self.blacks.abs() > 1e-4
    }

    pub fn has_post_lut_adjustments(&self) -> bool {
        self.has_tonal_zone_adjustments()
            || self.vibrance.abs() > 1e-4
            || self.saturation.abs() > 1e-4
            || self.peak_rolloff != PeakRolloff::Off
    }

    /// Returns a copy with selected pipeline stages reset to neutral (for Hold-to-Bypass preview).
    pub fn bypassed(&self, pre: bool, lut: bool, post: bool) -> Self {
        let mut g = self.clone();
        if pre {
            g.wb_temp = 0.0;
            g.wb_tint = 0.0;
            g.exposure_ev = 0.0;
        }
        if lut {
            g.lut_path = None;
            g.lut_strength = 0.0;
        }
        if post {
            g.contrast = 0.0;
            g.highlights = 0.0;
            g.shadows = 0.0;
            g.blacks = 0.0;
            g.vibrance = 0.0;
            g.saturation = 0.0;
            g.peak_rolloff = PeakRolloff::Off;
        }
        g
    }

    /// Returns true if no pixel-modifying adjustments or LUTs are active on an HDR PQ source,
    /// enabling the zero-copy `NVEncC64.exe --avhw` VRAM fast path when untrimmed.
    pub fn is_identity_for(&self, detected: ResolvedColorProfile) -> bool {
        let resolved = self.input_profile.resolve(detected);
        if resolved != ResolvedColorProfile::HdrPqBt2020 {
            return false;
        }
        !self.has_active_lut()
            && !self.has_pre_lut_adjustments()
            && !self.has_post_lut_adjustments()
    }

    /// Returns true if any grading parameter differs from default.
    pub fn is_modified(&self) -> bool {
        *self != Self::default()
    }

    /// Computes a deterministic hash of grade parameters + trim bounds to validate cached MaxCLL/MaxFALL.
    pub fn compute_state_hash(
        &self,
        detected: ResolvedColorProfile,
        trim_in_ms: Option<u64>,
        trim_out_ms: Option<u64>,
    ) -> u64 {
        let mut h = DefaultHasher::new();
        self.input_profile.resolve(detected).hash(&mut h);
        self.wb_temp.to_bits().hash(&mut h);
        self.wb_tint.to_bits().hash(&mut h);
        self.exposure_ev.to_bits().hash(&mut h);
        self.lut_path.hash(&mut h);
        self.lut_strength.to_bits().hash(&mut h);
        self.contrast.to_bits().hash(&mut h);
        self.highlights.to_bits().hash(&mut h);
        self.shadows.to_bits().hash(&mut h);
        self.blacks.to_bits().hash(&mut h);
        self.vibrance.to_bits().hash(&mut h);
        self.saturation.to_bits().hash(&mut h);
        self.peak_rolloff.hash(&mut h);
        trim_in_ms.hash(&mut h);
        trim_out_ms.hash(&mut h);
        h.finish()
    }
}

/// In-RAM per-clip grading, trim, and measured HDR10 metadata state.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClipEditState {
    pub grade: GradeParams,
    pub trim_in_sec: Option<f64>,
    pub trim_out_sec: Option<f64>,
    pub cached_hdr10: Option<Hdr10Measurement>,
}

impl ClipEditState {
    pub fn has_trim(&self, duration_sec: f64) -> bool {
        let in_trimmed = self.trim_in_sec.is_some_and(|t| t > 0.005);
        let out_trimmed = self
            .trim_out_sec
            .is_some_and(|t| duration_sec > 0.0 && (duration_sec - t) > 0.005);
        in_trimmed || out_trimmed
    }

    /// Computes the deterministic state hash covering grade parameters and active trim bounds.
    pub fn measurement_hash(&self, duration_sec: f64, detected: ResolvedColorProfile) -> u64 {
        let has_trim = self.has_trim(duration_sec);
        let trim_in_ms = has_trim
            .then(|| (self.trim_in_sec.unwrap_or(0.0).max(0.0) * 1000.0).round() as u64);
        let trim_out_ms = has_trim.then(|| {
            (self
                .trim_out_sec
                .unwrap_or(duration_sec)
                .min(duration_sec.max(0.001))
                * 1000.0)
                .round() as u64
        });
        self.grade
            .compute_state_hash(detected, trim_in_ms, trim_out_ms)
    }
}
