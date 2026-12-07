//! Decoded YUV frame representations for zero-CPU-RGB-conversion upload to `wgpu`.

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

/// Tightly row-packed 16-bit YUV frame ready for `wgpu::Queue::write_texture`.
#[derive(Debug, Clone)]
pub struct DecodedYuvFrame {
    pub width: u32,
    pub height: u32,
    pub pts_sec: f64,
    pub format: YuvPixelFormat,
    pub full_range: bool,
    /// Tightly packed `width * height * 2` bytes (`R16Uint`).
    pub y_plane: Vec<u8>,
    /// For planar formats: `cw * ch * 2` bytes (`R16Uint`).
    /// For semi-planar (`P210Le`/`P010Le`): `cw * ch * 4` bytes (`Rg16Uint` interleaved `U, V`).
    pub u_plane: Vec<u8>,
    /// For planar formats: `cw * ch * 2` bytes (`R16Uint`). Empty for semi-planar.
    pub v_plane: Vec<u8>,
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
