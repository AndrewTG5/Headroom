use std::path::Path;

use crate::grade::ResolvedColorProfile;
use crate::hdr_meta::{Hdr10Measurement, MasteringDisplayPreset};

pub const DEFAULT_EXPORT_DIR: &str = r"D:\Lightroom Export";

/// Parameters describing how `NVEncC64.exe` should be invoked for a single clip export.
#[derive(Debug, Clone)]
pub struct NvencExportJob {
    pub source_video: std::path::PathBuf,
    pub output_video: std::path::PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub detected_profile: ResolvedColorProfile,
    pub source_full_range: bool,
    pub use_avhw_fast_path: bool,
    /// For graded/trimmed pipe path: either the original MP4 (when untrimmed) or a temp trimmed WAV.
    pub audio_source_path: Option<std::path::PathBuf>,
    /// Global container metadata tags extracted from the source MP4 (`key`, `value`).
    pub metadata_tags: Vec<(String, String)>,
    pub mastering_display: MasteringDisplayPreset,
    pub hdr10_cll: Hdr10Measurement,
}

impl NvencExportJob {
    /// Builds the exact `NVEncC64.exe` CLI argument vector, hardcoding the user's AV1 P7 UHQ QVBR-24
    /// 2pass-full and 320 kbps `libopus` settings.
    pub fn build_nvencc_args(&self) -> Vec<String> {
        let mut args = Vec::with_capacity(40);

        if self.use_avhw_fast_path {
            args.push("--avhw".into());
            args.push("-i".into());
            args.push(self.source_video.to_string_lossy().into_owned());
        } else {
            args.push("--raw".into());
            args.push("--input-csp".into());
            args.push("p010".into());
            args.push("--input-res".into());
            args.push(format!("{}x{}", self.width, self.height));
            args.push("--fps".into());
            args.push(format!("{}/{}", self.fps_num.max(1), self.fps_den.max(1)));
            args.push("-i".into());
            args.push("-".into());
        }

        // Hardcoded AV1 Blackwell UHQ encoding settings
        args.extend([
            "--codec".into(),
            "av1".into(),
            "--output-depth".into(),
            "10".into(),
            "--preset".into(),
            "p7".into(),
            "--tune".into(),
            "uhq".into(),
            "--qvbr".into(),
            "24".into(),
            "--multipass".into(),
            "2pass-full".into(),
            "--aq".into(),
            "--lookahead".into(),
            "32".into(),
            "--colorprim".into(),
            "bt2020".into(),
            "--transfer".into(),
            "smpte2084".into(),
            "--colormatrix".into(),
            "bt2020nc".into(),
            "--chromaloc".into(),
            "topleft".into(),
            "--colorrange".into(),
            "limited".into(),
            "--master-display".into(),
            self.mastering_display.to_nvencc_arg().into(),
            "--max-cll".into(),
            self.hdr10_cll.to_nvencc_arg(),
        ]);

        if self.use_avhw_fast_path && self.source_full_range {
            args.push("--vpp-colorspace".into());
            args.push("range=full:limited".into());
        }

        if self.use_avhw_fast_path {
            args.extend([
                "--audio-codec".into(),
                "libopus".into(),
                "--audio-bitrate".into(),
                "320".into(),
                "--metadata".into(),
                "copy".into(),
            ]);
        } else {
            if let Some(audio_src) = &self.audio_source_path {
                // NVEncC `--audio-source` uses `;` parameter separators; quote path safely if needed
                args.push("--audio-source".into());
                args.push(format!(
                    "{}:codec=libopus;bitrate=320",
                    audio_src.to_string_lossy()
                ));
            }
            for (k, v) in &self.metadata_tags {
                if !k.is_empty() && !v.is_empty() && !is_conflicting_mp4_tag(k) {
                    args.push("--metadata".into());
                    args.push(format!("{k}={v}"));
                }
            }
        }

        args.push("-o".into());
        args.push(self.output_video.to_string_lossy().into_owned());
        args
    }

    pub fn output_path_for(export_dir: &Path, source_video: &Path) -> std::path::PathBuf {
        let file_name = source_video
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("output.MP4"));
        export_dir.join(file_name)
    }
}

fn is_conflicting_mp4_tag(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "major_brand" | "minor_version" | "compatible_brands" | "encoder"
    )
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn builds_exact_avhw_fast_path_args() {
        let job = NvencExportJob {
            source_video: PathBuf::from(r"D:\Footage\MVI_0001.MP4"),
            output_video: NvencExportJob::output_path_for(
                Path::new(DEFAULT_EXPORT_DIR),
                Path::new(r"D:\Footage\MVI_0001.MP4"),
            ),
            width: 3840,
            height: 2160,
            fps_num: 60000,
            fps_den: 1001,
            detected_profile: ResolvedColorProfile::HdrPqBt2020,
            source_full_range: true,
            use_avhw_fast_path: true,
            audio_source_path: None,
            metadata_tags: vec![],
            mastering_display: MasteringDisplayPreset::default(),
            hdr10_cll: Hdr10Measurement {
                max_cll: 942,
                max_fall: 187,
                state_hash: 42,
                sampled: false,
            },
        };
        let args = job.build_nvencc_args();
        assert!(args.windows(2).any(|w| w == ["--codec", "av1"]));
        assert!(args.windows(2).any(|w| w == ["--preset", "p7"]));
        assert!(args.windows(2).any(|w| w == ["--tune", "uhq"]));
        assert!(args.windows(2).any(|w| w == ["--qvbr", "24"]));
        assert!(args.windows(2).any(|w| w == ["--multipass", "2pass-full"]));
        assert!(args.windows(2).any(|w| w == ["--audio-codec", "libopus"]));
        assert!(args.windows(2).any(|w| w == ["--audio-bitrate", "320"]));
        assert!(args.windows(2).any(|w| w == ["--metadata", "copy"]));
        assert!(args.windows(2).any(|w| w
            == [
                "--master-display",
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)"
            ]));
        assert!(args.windows(2).any(|w| w == ["--max-cll", "942,187"]));
        assert!(args.windows(2).any(|w| w == ["--colorrange", "limited"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--vpp-colorspace", "range=full:limited"])
        );
    }

    #[test]
    fn avhw_limited_source_omits_vpp_colorspace() {
        let job = NvencExportJob {
            source_video: PathBuf::from(r"D:\Footage\MVI_0001.MP4"),
            output_video: NvencExportJob::output_path_for(
                Path::new(DEFAULT_EXPORT_DIR),
                Path::new(r"D:\Footage\MVI_0001.MP4"),
            ),
            width: 3840,
            height: 2160,
            fps_num: 60000,
            fps_den: 1001,
            detected_profile: ResolvedColorProfile::HdrPqBt2020,
            source_full_range: false,
            use_avhw_fast_path: true,
            audio_source_path: None,
            metadata_tags: vec![],
            mastering_display: MasteringDisplayPreset::default(),
            hdr10_cll: Hdr10Measurement {
                max_cll: 942,
                max_fall: 187,
                state_hash: 42,
                sampled: false,
            },
        };
        let args = job.build_nvencc_args();
        assert!(args.windows(2).any(|w| w == ["--colorrange", "limited"]));
        assert!(!args.iter().any(|a| a == "--vpp-colorspace"));
    }

    #[test]
    fn builds_raw_p010_pipe_args_with_opus_and_metadata() {
        let job = NvencExportJob {
            source_video: PathBuf::from(r"D:\Footage\MVI_0002.MP4"),
            output_video: PathBuf::from(r"D:\Lightroom Export\MVI_0002.MP4"),
            width: 3840,
            height: 2160,
            fps_num: 24000,
            fps_den: 1001,
            detected_profile: ResolvedColorProfile::CLog3CinemaGamut,
            source_full_range: true,
            use_avhw_fast_path: false,
            audio_source_path: Some(PathBuf::from(r"C:\Temp\trim_audio.wav")),
            metadata_tags: vec![
                ("creation_time".into(), "2026-12-06T09:00:00Z".into()),
                ("encoder".into(), "Lavf".into()), // should be filtered
            ],
            mastering_display: MasteringDisplayPreset::Rec2020D65_4000_0005,
            hdr10_cll: Hdr10Measurement {
                max_cll: 1450,
                max_fall: 310,
                state_hash: 99,
                sampled: false,
            },
        };
        let args = job.build_nvencc_args();
        assert!(args.contains(&"--raw".to_owned()));
        assert!(args.windows(2).any(|w| w == ["--input-csp", "p010"]));
        assert!(args.windows(2).any(|w| w
            == [
                "--audio-source",
                r"C:\Temp\trim_audio.wav:codec=libopus;bitrate=320"
            ]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--metadata", "creation_time=2026-12-06T09:00:00Z"])
        );
        assert!(!args.iter().any(|a| a.starts_with("encoder=")));
        assert!(args.windows(2).any(|w| w == ["--colorrange", "limited"]));
        assert!(!args.iter().any(|a| a == "--vpp-colorspace"));
    }
}
