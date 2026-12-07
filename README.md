# Headroom

**Lightroom for HDR video** — a fast, project-free 10-bit HDR color grading and hardware AV1 HDR10 mastering desktop app for Windows 11, written in Rust.

![Headroom — HDR Video Grading](Screenshot.png)

## Overview

Headroom is built for photography-style grading of **HDR PQ** and **Log** camera footage (tested with my **Canon R6 Mark II**) without timeline clutter, media databases, or NLE project files. Drop in a clip or an entire shoot folder, tweak exposure and white balance in scene-linear light, apply a `.cube` LUT, measure true **MaxCLL** and **MaxFALL**, and batch-export hardware-encoded **10-bit AV1 HDR10** `.MP4` files with preserved capture timestamps.

While `ffmpeg`'s hardware `av1_nvenc` wrapper struggles to emit HDR10 static metadata OBUs on NVIDIA GPUs, Headroom pairs a custom **DirectX 12 (`wgpu`)** compute pipeline with [rigaya's `NVEncC`](https://github.com/rigaya/NVEnc) to embed accurate SMPTE ST.2086 Mastering Display and CTA-861.3 Content Light Level metadata at full hardware speed.

---

## Features

- **True Windows 11 HDR Viewport (`scRGB`)**
  - Renders directly to a DirectX 12 `Rgba16Float` (`ExtendedSrgbLinear` / `scRGB`) swapchain, preserving wide-gamut `BT.2020` primaries (negative sRGB excursions) and specular highlights up to `10,000 nits`.
  - Queries Windows 11 DWM (`DISPLAYCONFIG_SDR_WHITE_LEVEL`) so surrounding UI panels match your Windows *"SDR content brightness"* slider rather than glowing at peak HDR white.
- **Native 10-bit 4:2:2 HEVC Hardware Playback & Trimming**
  - Uses NVIDIA RTX 50-series (Blackwell) 6th-gen NVDEC / D3D11VA hardware decoding (`YUV422P10LE` / `P210LE` / `P010LE`) uploaded directly to 16-bit GPU integer textures with zero CPU RGB conversion.
  - Independent `libswresample` + WASAPI (`cpal`) audio engine supporting camera Linear PCM (`ipcm` / `pcm_s16be`) and AAC tracks, plus sample-accurate `[ Set In` / `Set Out ]` clip trimming.
- **Unified WGSL HDR Color Pipeline**
  - **Auto Profile Detection**: Inspects MP4 VUI color tags and Canon MakerNote/UUID atoms to detect `HDR PQ (BT.2020)` vs `C-Log 3` (`Cinema Gamut`, `BT.2020`, `BT.709`), with manual override.
  - **Pre-LUT Scene-Linear Stage**: Applies Bradford LMS chromatic adaptation (`Temp` & `Tint`) and scene-linear `Exposure (EV)` *before* LUT evaluation so full highlight headroom is preserved.
  - **Tetrahedral `.cube` LUT Engine**: Supports 1D and 3D `.cube` LUTs (`17³`, `33³`, `65³`, etc.) with 4-point tetrahedral GPU interpolation and a `0–100%` strength blend.
  - **Post-LUT HDR BT.2020 Trim**: Perceptual PQ-domain `Contrast`, `Highlights`, `Shadows`, and `Blacks`, hue-preserving `Vibrance` and `Saturation`, and a soft-knee `Highlight Roll-off` limiter (`1000 / 2000 / 4000 nits`).
- **Real-Time HDR PQ Scopes & Zebras**
  - GPU-computed 256-bin **ST.2084 PQ RGB + Luminance Histogram** with vertical nit reference markers (`100`, `203` SDR diffuse white, `1k`, `4k`, `10k` nits).
  - Live per-frame `Peak` and `FALL` nit readouts, plus toggleable animated highlight clipping zebras with a customizable nit threshold.
- **GPU `MaxCLL` / `MaxFALL` Analysis & Hardware AV1 UHQ Batch Export**
  - Parallel GPU workgroup reduction computes exact CTA-861.3 `MaxCLL` and `MaxFALL` across all frames in the trimmed range (`~8 bytes/frame` readback), with an optional fast-sampled scan for long clips.
  - Encodes **10-bit AV1** (`--preset p7 --tune uhq --qvbr 24 --multipass 2pass-full`) + **320 kbps Opus** audio via `NVEncC64.exe`:
    - **Graded / Trimmed Path**: GPU packs 10-bit `BT.2020nc` `P010LE` frames (`chromaloc=topleft`) into double-buffered staging memory and streams raw `P010` directly to `NVEncC64.exe`, forwarding source MP4 global metadata tags.
    - **Untouched HDR PQ Fast Path**: Ungraded, untrimmed HDR PQ clips in a batch still receive exact GPU-measured `--max-cll` metadata and then encode VRAM-to-VRAM via `NVEncC64.exe --avhw`.
  - Automatically syncs Windows `CreationTime` and `LastWriteTime` from the original camera `.MP4` onto each exported `.MP4` so photo/video libraries sort exports at their exact capture time.

---

## Controls & Shortcuts

| Action | Shortcut / Gesture |
| :--- | :--- |
| **Open Clip / Folder / `.cube` LUT** | Drag & drop onto window, or toolbar buttons |
| **Play / Pause** | `Space` |
| **Step Backward / Forward 1 Frame** | `Left` / `Right` |
| **Mark Trim In / Out** | `I` / `O` |
| **Reset Any Slider to Default** | Double-click slider track or slider label |
| **Copy Grade from Current Clip** | `Ctrl + C` |
| **Paste Grade to Selected Clips** | `Ctrl + V` |
| **Multi-Select Clips in Filmstrip** | `Ctrl + Click`, `Shift + Click`, or `Ctrl + A` |

---

## System Requirements

- **OS**: Windows 11 (24H2 / 26H2+) with **Use HDR** enabled in Windows Display Settings.
- **GPU**: NVIDIA GeForce RTX 50-series (Blackwell) for native hardware 10-bit 4:2:2 HEVC decode and AV1 UHQ encode (RTX 40-series also supports hardware AV1 10-bit 4:2:0 encode with CPU 4:2:2 decode fallback).
- **CPU**: Default cross-compilation profile targets **AMD Zen 5 (`znver5` / AVX-512)**. To build for older Intel/AMD CPUs, change `target-cpu=znver5` (e.g. to `x86-64-v3`) in [`.cargo/config.toml`](.cargo/config.toml).

---

## Architecture

```text
Headroom/
├── crates/
│   ├── headroom-core/   # Pure-Rust color math (PQ, C-Log 3, Bradford WB), .cube parser & tetrahedral sampler, NVEncC CLI spec
│   ├── headroom-gpu/    # DirectX 12 wgpu pipelines: grade.wgsl, histogram.wgsl, maxcll_reduce.wgsl, pack_p010.wgsl, present.wgsl
│   ├── headroom-media/  # FFmpeg NVDEC/D3D11VA decoder, Canon MP4 probe, swr_convert + cpal audio thread, NVEncC batch queue
│   └── headroom-app/    # winit + egui_wgpu scRGB HDR window shell, Win32 SDR white-level query, grading & filmstrip UI
└── scripts/
    └── package-windows.sh
```

---

## Building from Source (Linux -> Windows Cross-Compile)

Headroom is configured out of the box to cross-compile a self-contained portable Windows x64 bundle from Linux using `mingw-w64`.

### Prerequisites (Linux Host)
- Rust `1.95+` with the `x86_64-pc-windows-gnu` target:
  ```bash
  rustup target add x86_64-pc-windows-gnu
  ```
- `mingw-w64-gcc`, `clang` / `libclang` (for `bindgen`), `pkg-config`, `curl`, `unzip`, `7z`, and `bsdtar`.

### Build Portable Windows Bundle
```bash
./scripts/package-windows.sh
```
This script automatically downloads and caches official Windows MinGW FFmpeg shared libraries and `NVEncC64.exe` into `.cache/win64-deps/`, compiles `headroom.exe` with ThinLTO, and outputs a ready-to-run archive at `dist/headroom-win64.zip`.

### Run Automated Tests (Color Math, WGSL Shaders & Audio Resampler)
```bash
cargo test -p headroom-core -p headroom-gpu -p headroom-media
```
