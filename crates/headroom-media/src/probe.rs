use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, bail};
use ffmpeg_next as ffmpeg;
use headroom_core::ResolvedColorProfile;
use memchr::memmem::Finder;

use crate::ensure_ffmpeg_init;

/// Probed technical metadata for a source video clip.
#[derive(Debug, Clone)]
pub struct MediaClipInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration_sec: f64,
    pub full_range: bool,
    pub has_audio: bool,
    pub detected_profile: ResolvedColorProfile,
    pub global_metadata: Vec<(String, String)>,
}

impl MediaClipInfo {
    pub fn fps(&self) -> f64 {
        f64::from(self.fps_num.max(1)) / f64::from(self.fps_den.max(1))
    }
}

/// Probes an MP4/MOV video file using `libavformat` and inspects Canon MakerNote/UUID atoms
/// to distinguish HDR PQ vs Canon Log 3 (Cinema Gamut / BT.2020 / BT.709).
pub fn probe_media_clip(path: &Path) -> anyhow::Result<MediaClipInfo> {
    ensure_ffmpeg_init();

    let ictx = ffmpeg::format::input(path)
        .with_context(|| format!("Failed to open video file {}", path.display()))?;

    let video_stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .context("No video stream found in file")?;

    let has_audio = ictx.streams().best(ffmpeg::media::Type::Audio).is_some();

    let codec_par = video_stream.parameters();
    let ctx_decoder = ffmpeg::codec::context::Context::from_parameters(codec_par)
        .context("Failed to read video codec parameters")?;
    let video_dec = ctx_decoder
        .decoder()
        .video()
        .context("Failed to inspect video decoder parameters")?;

    let width = video_dec.width();
    let height = video_dec.height();
    if width == 0 || height == 0 {
        bail!("Invalid video dimensions {}x{}", width, height);
    }

    let rate = video_stream.avg_frame_rate();
    let (fps_num, fps_den) = if rate.numerator() > 0 && rate.denominator() > 0 {
        (rate.numerator() as u32, rate.denominator() as u32)
    } else {
        let r = video_stream.rate();
        (r.numerator().max(30) as u32, r.denominator().max(1) as u32)
    };

    let duration_sec = if ictx.duration() > 0 {
        ictx.duration() as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE)
    } else {
        let tb = video_stream.time_base();
        if video_stream.duration() > 0 && tb.denominator() > 0 {
            video_stream.duration() as f64 * f64::from(tb.numerator())
                / f64::from(tb.denominator())
        } else {
            0.0
        }
    };

    let pix_fmt = video_dec.format();
    let full_range = matches!(
        video_dec.color_range(),
        ffmpeg::util::color::Range::JPEG
    ) || matches!(
        pix_fmt,
        ffmpeg::format::Pixel::YUVJ420P
            | ffmpeg::format::Pixel::YUVJ422P
            | ffmpeg::format::Pixel::YUVJ444P
    );

    let mut global_metadata = Vec::new();
    for (k, v) in ictx.metadata().iter() {
        global_metadata.push((k.to_owned(), v.to_owned()));
    }

    let detected_profile = detect_canon_color_profile(
        path,
        video_dec.color_transfer_characteristic(),
        video_dec.color_primaries(),
        pix_fmt,
        &global_metadata,
    );

    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "clip.MP4".to_owned());

    Ok(MediaClipInfo {
        path: path.to_path_buf(),
        file_name,
        width,
        height,
        fps_num,
        fps_den,
        duration_sec,
        full_range,
        has_audio,
        detected_profile,
        global_metadata,
    })
}

fn detect_canon_color_profile(
    path: &Path,
    trc: ffmpeg::util::color::TransferCharacteristic,
    primaries: ffmpeg::util::color::Primaries,
    pix_fmt: ffmpeg::format::Pixel,
    metadata: &[(String, String)],
) -> ResolvedColorProfile {
    // 1. Explicit SMPTE ST.2084 PQ transfer tag -> HDR PQ BT.2020
    if trc == ffmpeg::util::color::TransferCharacteristic::SMPTE2084 {
        return ResolvedColorProfile::HdrPqBt2020;
    }

    // 2. Check container metadata & Canon UUID/MakerNote header/footer bytes
    let canon_hint = scan_canon_mp4_markers(path, metadata);
    if canon_hint.saw_pq {
        return ResolvedColorProfile::HdrPqBt2020;
    }
    if canon_hint.saw_clog3 {
        if canon_hint.saw_cinema_gamut {
            return ResolvedColorProfile::CLog3CinemaGamut;
        }
        if canon_hint.saw_bt709 || primaries == ffmpeg::util::color::Primaries::BT709 {
            return ResolvedColorProfile::CLog3Bt709;
        }
        if canon_hint.saw_bt2020 || primaries == ffmpeg::util::color::Primaries::BT2020 {
            return ResolvedColorProfile::CLog3Bt2020;
        }
        return ResolvedColorProfile::CLog3CinemaGamut;
    }

    // 3. Heuristic for Canon R6 II 10-bit 4:2:2 clips when VUI transfer is Unspecified:
    // Canon R6 II HDR PQ always tags SMPTE2084; untagged 10-bit 4:2:2 is almost always C-Log 3.
    let is_10bit_422 = matches!(
        pix_fmt,
        ffmpeg::format::Pixel::YUV422P10LE | ffmpeg::format::Pixel::P210LE
    );
    if is_10bit_422
        && matches!(
            trc,
            ffmpeg::util::color::TransferCharacteristic::Unspecified
                | ffmpeg::util::color::TransferCharacteristic::Reserved
                | ffmpeg::util::color::TransferCharacteristic::Reserved0
        )
    {
        return match primaries {
            ffmpeg::util::color::Primaries::BT2020 => ResolvedColorProfile::CLog3Bt2020,
            ffmpeg::util::color::Primaries::BT709 => ResolvedColorProfile::CLog3Bt709,
            _ => ResolvedColorProfile::CLog3CinemaGamut,
        };
    }

    ResolvedColorProfile::HdrPqBt2020
}

#[derive(Default)]
struct CanonMarkerHints {
    saw_clog3: bool,
    saw_pq: bool,
    saw_cinema_gamut: bool,
    saw_bt2020: bool,
    saw_bt709: bool,
}

struct CanonFinders {
    clog3: [Finder<'static>; 3],
    cinema_gamut: [Finder<'static>; 2],
    pq: [Finder<'static>; 2],
    bt2020: [Finder<'static>; 2],
    bt709: [Finder<'static>; 2],
}

static CANON_FINDERS: LazyLock<CanonFinders> = LazyLock::new(|| CanonFinders {
    clog3: [
        Finder::new(b"canonlog3"),
        Finder::new(b"c-log3"),
        Finder::new(b"clog3"),
    ],
    cinema_gamut: [Finder::new(b"cinemagamut"), Finder::new(b"cinema gamut")],
    pq: [Finder::new(b"smpte2084"), Finder::new(b"hdr pq")],
    bt2020: [Finder::new(b"bt.2020"), Finder::new(b"bt2020")],
    bt709: [Finder::new(b"bt.709"), Finder::new(b"bt709")],
});

fn any_found(finders: &[Finder<'static>], haystack_lower: &[u8]) -> bool {
    finders.iter().any(|f| f.find(haystack_lower).is_some())
}

fn scan_lowered_bytes(buf: &[u8], hints: &mut CanonMarkerHints) {
    let f = &*CANON_FINDERS;
    if !hints.saw_pq && any_found(&f.pq, buf) {
        hints.saw_pq = true;
        return;
    }
    if !hints.saw_clog3 && any_found(&f.clog3, buf) {
        hints.saw_clog3 = true;
    }
    if !hints.saw_cinema_gamut && any_found(&f.cinema_gamut, buf) {
        hints.saw_cinema_gamut = true;
    }
    if !hints.saw_bt2020 && any_found(&f.bt2020, buf) {
        hints.saw_bt2020 = true;
    }
    if !hints.saw_bt709 && any_found(&f.bt709, buf) {
        hints.saw_bt709 = true;
    }
}

fn scan_canon_mp4_markers(path: &Path, metadata: &[(String, String)]) -> CanonMarkerHints {
    let mut hints = CanonMarkerHints::default();

    let mut meta_lower = Vec::new();
    for (k, v) in metadata {
        meta_lower.clear();
        meta_lower.extend_from_slice(k.as_bytes());
        meta_lower.make_ascii_lowercase();
        scan_lowered_bytes(&meta_lower, &mut hints);

        meta_lower.clear();
        meta_lower.extend_from_slice(v.as_bytes());
        meta_lower.make_ascii_lowercase();
        scan_lowered_bytes(&meta_lower, &mut hints);

        if hints.saw_pq {
            return hints;
        }
    }

    // Scan first 1 MiB and last 1 MiB of MP4 where `moov`/`udta`/`uuid` Canon CNTH box resides
    if let Ok(mut f) = File::open(path) {
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let chunk = 1024 * 1024;
        let mut buf = vec![0_u8; chunk.min(len as usize)];
        if !buf.is_empty() && f.read_exact(&mut buf).is_ok() {
            buf.make_ascii_lowercase();
            scan_lowered_bytes(&buf, &mut hints);
            if hints.saw_pq {
                return hints;
            }
        }
        if len > chunk as u64 {
            let tail_pos = len - chunk as u64;
            if f.seek(SeekFrom::Start(tail_pos)).is_ok() && f.read_exact(&mut buf).is_ok() {
                buf.make_ascii_lowercase();
                scan_lowered_bytes(&buf, &mut hints);
            }
        }
    }

    hints
}
