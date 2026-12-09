//! Decoded YUV frame representations for zero-CPU-RGB-conversion upload to `wgpu`.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YuvPixelFormat {
    /// Planar 10-bit 4:2:2 little-endian (`0..1023` in `u16`).
    Yuv422P10Le = 0,
    /// Planar 10-bit 4:2:0 little-endian (`0..1023` in `u16`).
    Yuv420P10Le = 1,
    /// Semi-planar 10-bit 4:2:2 (`val << 6` in `u16`, interleaved `UV`).
    P210Le = 2,
    /// Semi-planar 10-bit 4:2:0 (`val << 6` in `u16`, interleaved `UV`).
    P010Le = 3,
    /// Planar 8-bit 4:2:0 (`0..255` widened to `u16` on upload).
    Yuv420P8 = 4,
}

impl YuvPixelFormat {
    pub fn is_semi_planar(self) -> bool {
        matches!(self, Self::P210Le | Self::P010Le)
    }

    pub fn is_422(self) -> bool {
        matches!(self, Self::Yuv422P10Le | Self::P210Le)
    }

    pub fn chroma_dimensions(self, width: u32, height: u32) -> (u32, u32) {
        let cw = (width / 2).max(1);
        let ch = if self.is_422() {
            height.max(1)
        } else {
            (height / 2).max(1)
        };
        (cw, ch)
    }
}

/// Backing storage for decoded 16-bit YUV planes (e.g. a zero-copy FFmpeg software `AVFrame`
/// or an owned tightly packed buffer for 8-bit conversions and tests).
pub trait PlaneStorage: Send + 'static {
    /// Returns `(bytes, stride_in_bytes)` for plane `idx` (`0` = Y, `1` = U or interleaved UV, `2` = V).
    fn plane(&self, idx: usize) -> (&[u8], usize);
}

struct TightPlaneStorage {
    planes: [Vec<u8>; 3],
    strides: [usize; 3],
}

impl PlaneStorage for TightPlaneStorage {
    fn plane(&self, idx: usize) -> (&[u8], usize) {
        match self.planes.get(idx) {
            Some(buf) => (buf.as_slice(), self.strides[idx]),
            None => (&[], 0),
        }
    }
}

/// Decoded 16-bit YUV frame ready for direct strided `wgpu::Queue::write_texture` upload.
pub struct DecodedYuvFrame {
    pub width: u32,
    pub height: u32,
    pub pts_sec: f64,
    pub format: YuvPixelFormat,
    pub full_range: bool,
    storage: Box<dyn PlaneStorage>,
}

impl DecodedYuvFrame {
    pub fn new(
        width: u32,
        height: u32,
        pts_sec: f64,
        format: YuvPixelFormat,
        full_range: bool,
        storage: Box<dyn PlaneStorage>,
    ) -> Self {
        Self {
            width,
            height,
            pts_sec,
            format,
            full_range,
            storage,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_tight_planes(
        width: u32,
        height: u32,
        pts_sec: f64,
        format: YuvPixelFormat,
        full_range: bool,
        y_plane: Vec<u8>,
        u_plane: Vec<u8>,
        v_plane: Vec<u8>,
    ) -> Self {
        let (cw, _) = format.chroma_dimensions(width, height);
        let y_stride = (width as usize) * 2;
        let u_stride = (cw as usize) * if format.is_semi_planar() { 4 } else { 2 };
        let v_stride = if format.is_semi_planar() {
            0
        } else {
            (cw as usize) * 2
        };
        Self::new(
            width,
            height,
            pts_sec,
            format,
            full_range,
            Box::new(TightPlaneStorage {
                planes: [y_plane, u_plane, v_plane],
                strides: [y_stride, u_stride, v_stride],
            }),
        )
    }

    pub fn plane(&self, idx: usize) -> (&[u8], usize) {
        self.storage.plane(idx)
    }
}

impl fmt::Debug for DecodedYuvFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodedYuvFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pts_sec", &self.pts_sec)
            .field("format", &self.format)
            .field("full_range", &self.full_range)
            .finish()
    }
}

/// Live histogram + frame light-level snapshot returned to the UI.
#[derive(Debug, Clone)]
pub struct ScopeSnapshot {
    pub r_bins: [u32; 256],
    pub g_bins: [u32; 256],
    pub b_bins: [u32; 256],
    pub luma_bins: [u32; 256],
    pub frame_peak_nits: f32,
    pub frame_avg_nits: f32,
}

impl Default for ScopeSnapshot {
    fn default() -> Self {
        Self {
            r_bins: [0; 256],
            g_bins: [0; 256],
            b_bins: [0; 256],
            luma_bins: [0; 256],
            frame_peak_nits: 0.0,
            frame_avg_nits: 0.0,
        }
    }
}
