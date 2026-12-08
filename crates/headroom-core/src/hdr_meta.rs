use serde::{Deserialize, Serialize};

/// Mastering Display Color Volume (SMPTE ST.2086) presets for HDR10 metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MasteringDisplayPreset {
    /// Rec.2020 primaries, D65 white point, 1000 cd/m² max, 0.0050 cd/m² min.
    /// Matches user's reference workflow: G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)
    #[default]
    Rec2020D65_1000_0005,
    /// Rec.2020 primaries, D65 white point, 1000 cd/m² max, 0.0001 cd/m² min.
    Rec2020D65_1000_0001,
    /// Rec.2020 primaries, D65 white point, 4000 cd/m² max, 0.0050 cd/m² min.
    Rec2020D65_4000_0005,
    /// DCI-P3 primaries, D65 white point, 1000 cd/m² max, 0.0050 cd/m² min.
    DciP3D65_1000_0005,
}

impl MasteringDisplayPreset {
    pub const ALL: [Self; 4] = [
        Self::Rec2020D65_1000_0005,
        Self::Rec2020D65_1000_0001,
        Self::Rec2020D65_4000_0005,
        Self::DciP3D65_1000_0005,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rec2020D65_1000_0005 => "Rec.2020 D65 (1000 / 0.005 nits)",
            Self::Rec2020D65_1000_0001 => "Rec.2020 D65 (1000 / 0.0001 nits)",
            Self::Rec2020D65_4000_0005 => "Rec.2020 D65 (4000 / 0.005 nits)",
            Self::DciP3D65_1000_0005 => "DCI-P3 D65 (1000 / 0.005 nits)",
        }
    }

    pub fn to_nvencc_arg(self) -> &'static str {
        match self {
            Self::Rec2020D65_1000_0005 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)"
            }
            Self::Rec2020D65_1000_0001 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)"
            }
            Self::Rec2020D65_4000_0005 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(40000000,50)"
            }
            Self::DciP3D65_1000_0005 => {
                "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)"
            }
        }
    }

    pub fn max_luminance_nits(self) -> f32 {
        match self {
            Self::Rec2020D65_4000_0005 => 4000.0,
            Self::Rec2020D65_1000_0005
            | Self::Rec2020D65_1000_0001
            | Self::DciP3D65_1000_0005 => 1000.0,
        }
    }

    pub fn min_luminance_nits(self) -> f32 {
        match self {
            Self::Rec2020D65_1000_0001 => 0.0001,
            _ => 0.005,
        }
    }
}

/// Measured CTA-861.3 Content Light Level Information for a clip under a specific grade & trim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hdr10Measurement {
    /// Maximum Content Light Level in cd/m² (nits), 1..=10000.
    pub max_cll: u16,
    /// Maximum Frame-Average Light Level in cd/m² (nits), 1..=10000.
    pub max_fall: u16,
    /// Hash of `GradeParams` + trim frame range used when this measurement was computed.
    pub state_hash: u64,
    /// Whether this measurement was stride-sampled (`true`) or full-frame exact (`false`).
    pub sampled: bool,
}

impl Hdr10Measurement {
    pub fn to_nvencc_arg(self) -> String {
        format!("{},{}", self.max_cll.max(1), self.max_fall.max(1))
    }
}
