use serde::{Deserialize, Serialize};

/// Mastering Display Color Volume (SMPTE ST.2086) presets for HDR10 metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MasteringDisplayPreset {
    /// Rec.2020 primaries, D65 white point, 500 cd/m² max, 0.0001 cd/m² min.
    Rec2020D65_500_0001,
    /// Rec.2020 primaries, D65 white point, 1000 cd/m² max, 0.0001 cd/m² min.
    Rec2020D65_1000_0001,
    /// Rec.2020 primaries, D65 white point, 3300 cd/m² max, 0.0001 cd/m² min.
    Rec2020D65_3300_0001,
    /// Rec.2020 primaries, D65 white point, 4000 cd/m² max, 0.0001 cd/m² min.
    #[default]
    Rec2020D65_4000_0001,
}

impl MasteringDisplayPreset {
    pub const ALL: [Self; 4] = [
        Self::Rec2020D65_500_0001,
        Self::Rec2020D65_1000_0001,
        Self::Rec2020D65_3300_0001,
        Self::Rec2020D65_4000_0001,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rec2020D65_500_0001 => "Rec.2020 D65 (500 / 0.0001 nits)",
            Self::Rec2020D65_1000_0001 => "Rec.2020 D65 (1000 / 0.0001 nits)",
            Self::Rec2020D65_3300_0001 => "Rec.2020 D65 (3300 / 0.0001 nits)",
            Self::Rec2020D65_4000_0001 => "Rec.2020 D65 (4000 / 0.0001 nits)",
        }
    }

    pub fn to_nvencc_arg(self) -> &'static str {
        match self {
            Self::Rec2020D65_500_0001 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(5000000,1)"
            }
            Self::Rec2020D65_1000_0001 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)"
            }
            Self::Rec2020D65_3300_0001 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(33000000,1)"
            }
            Self::Rec2020D65_4000_0001 => {
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(40000000,1)"
            }
        }
    }

    pub fn max_luminance_nits(self) -> f32 {
        match self {
            Self::Rec2020D65_500_0001 => 500.0,
            Self::Rec2020D65_1000_0001 => 1000.0,
            Self::Rec2020D65_3300_0001 => 3300.0,
            Self::Rec2020D65_4000_0001 => 4000.0,
        }
    }

    pub fn min_luminance_nits(self) -> f32 {
        0.0001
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
}

impl Hdr10Measurement {
    pub fn to_nvencc_arg(self) -> String {
        format!("{},{}", self.max_cll.max(1), self.max_fall.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mastering_display_presets_match_expected_rec2020_d65_values() {
        assert_eq!(
            MasteringDisplayPreset::default(),
            MasteringDisplayPreset::Rec2020D65_4000_0001
        );
        assert_eq!(MasteringDisplayPreset::ALL.len(), 4);

        let expected = [
            (
                MasteringDisplayPreset::Rec2020D65_500_0001,
                500.0,
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(5000000,1)",
            ),
            (
                MasteringDisplayPreset::Rec2020D65_1000_0001,
                1000.0,
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)",
            ),
            (
                MasteringDisplayPreset::Rec2020D65_3300_0001,
                3300.0,
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(33000000,1)",
            ),
            (
                MasteringDisplayPreset::Rec2020D65_4000_0001,
                4000.0,
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(40000000,1)",
            ),
        ];

        for (preset, max_nits, nvencc) in expected {
            assert!(MasteringDisplayPreset::ALL.contains(&preset));
            assert_eq!(preset.max_luminance_nits(), max_nits);
            assert_eq!(preset.min_luminance_nits(), 0.0001);
            assert_eq!(preset.to_nvencc_arg(), nvencc);
        }
    }
}
