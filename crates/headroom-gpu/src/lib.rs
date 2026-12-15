pub mod frame;
pub mod pipeline;

pub use frame::*;
pub use pipeline::*;

use anyhow::Context;

/// Creates a headless `GpuGradingEngine` for background export analysis or automated tests.
/// Prefers DX12 on Windows 11 and Vulkan on Linux test hosts.
pub async fn create_headless_engine() -> anyhow::Result<GpuGradingEngine> {
    let backends = if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN | wgpu::Backends::DX12
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })
        .await
        .context("Failed to acquire high-performance GPU adapter")?;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("headroom_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: 8192,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        })
        .await
        .context("Failed to request wgpu device")?;

    Ok(GpuGradingEngine::new(device, queue, None))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use headroom_core::{
        CubeLut, GradeParams, InputColorProfile, PeakRolloff, ResolvedColorProfile,
        apply_post_lut_hdr_trim, linear_to_clog3, mat3_mul_vec, nits_to_pq, pq_to_nits,
        white_balance_matrix,
    };

    use super::*;

    fn make_neutral_yuv422p10_frame(
        width: u32,
        height: u32,
        top_half_cv01: f32,
        bottom_half_cv01: f32,
    ) -> DecodedYuvFrame {
        let y_top = (64.0 + 876.0 * top_half_cv01).round().clamp(64.0, 940.0) as u16;
        let y_bot = (64.0 + 876.0 * bottom_half_cv01).round().clamp(64.0, 940.0) as u16;
        let cw = width / 2;

        let mut y_u16 = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            let yv = if row < height / 2 { y_top } else { y_bot };
            y_u16.extend(std::iter::repeat_n(yv, width as usize));
        }
        let u_u16 = vec![512_u16; (cw * height) as usize];
        let v_u16 = vec![512_u16; (cw * height) as usize];

        DecodedYuvFrame::from_tight_planes(
            width,
            height,
            0.0,
            YuvPixelFormat::Yuv422P10Le,
            false,
            bytemuck::cast_slice(&y_u16).to_vec(),
            bytemuck::cast_slice(&u_u16).to_vec(),
            bytemuck::cast_slice(&v_u16).to_vec(),
        )
    }

    #[test]
    fn gpu_hdr_pq_maxcll_histogram_and_p010_roundtrip() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");

        // Top half = 1000 nits, bottom half = 203 nits -> exact MaxCLL = 1000, MaxFALL = 601.5
        let pq_1000 = nits_to_pq(1000.0);
        let pq_203 = nits_to_pq(203.0);
        let frame = make_neutral_yuv422p10_frame(64, 64, pq_1000, pq_203);
        engine.upload_frame(&frame);

        let params = GradeParams::default();
        let mut enc = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine
            .encode_grade_pass(&mut enc, &params, ResolvedColorProfile::HdrPqBt2020, false)
            .unwrap();
        engine.encode_scopes_and_light_levels(&mut enc, 1).unwrap();
        let expected_p010_bytes = engine.encode_pack_p010(&mut enc, 0).unwrap();
        engine.queue.submit([enc.finish()]);

        let snap = engine.read_scope_snapshot().expect("read scopes");
        assert!(
            (snap.frame_peak_nits - 1000.0).abs() < 6.0,
            "Expected ~1000 nits MaxCLL, got {}",
            snap.frame_peak_nits
        );
        assert!(
            (snap.frame_avg_nits - 601.5).abs() < 5.0,
            "Expected ~601.5 nits FALL, got {}",
            snap.frame_avg_nits
        );

        let bin_1000 = (pq_1000 * 255.0).round() as usize;
        let bin_203 = (pq_203 * 255.0).round() as usize;
        let count_1000: u32 = snap.luma_bins[bin_1000.saturating_sub(1)..=(bin_1000 + 1).min(255)]
            .iter()
            .sum();
        let count_203: u32 = snap.luma_bins[bin_203.saturating_sub(1)..=(bin_203 + 1).min(255)]
            .iter()
            .sum();
        assert_eq!(count_1000, 64 * 32);
        assert_eq!(count_203, 64 * 32);

        // Verify packed P010LE output decodes back to 1000 nits (top) and 203 nits (bottom)
        let mut p010_raw = Vec::new();
        engine
            .read_packed_p010_into(0, |bytes| {
                p010_raw.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(p010_raw.len(), expected_p010_bytes);
        let words16: &[u16] = bytemuck::cast_slice(&p010_raw);
        let y_top_code10 = (words16[0] >> 6) as f32;
        let y_top_pq = (y_top_code10 - 64.0) / 876.0;
        let recovered_top_nits = pq_to_nits(y_top_pq);
        assert!(
            (recovered_top_nits - 1000.0).abs() < 8.0,
            "Recovered P010 top nits mismatch: {recovered_top_nits}"
        );

        // Verify 1-pixel cursor probe returns ~1000 nits in top half and ~203 nits in bottom half
        let top_px = engine.probe_graded_pixel_nits(10, 10).expect("probe top");
        let bot_px = engine.probe_graded_pixel_nits(10, 48).expect("probe bottom");
        assert!((top_px[0] - 1000.0).abs() < 6.0);
        assert!((bot_px[1] - 203.0).abs() < 4.0);
    }

    #[test]
    fn clog3_stays_flat_until_cube_lut_applied() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");

        // Bright C-Log 3 highlight reflection (x = 4.0 -> ~800 nits after LUT, but <= 203 nits when un-LUT'd)
        let clog_cv = linear_to_clog3(4.0);
        let frame = make_neutral_yuv422p10_frame(32, 32, clog_cv, clog_cv);
        engine.upload_frame(&frame);

        let mut params = GradeParams {
            input_profile: InputColorProfile::CLog3CinemaGamut,
            ..Default::default()
        };

        // 1. Without LUT: must remain in flat SDR diffuse range (<= 203 nits)
        let mut enc = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine
            .encode_grade_pass(
                &mut enc,
                &params,
                ResolvedColorProfile::CLog3CinemaGamut,
                false,
            )
            .unwrap();
        engine.encode_light_level_reduction_only(&mut enc).unwrap();
        engine.queue.submit([enc.finish()]);
        let (unlut_peak, _) = engine.read_frame_light_levels().unwrap();
        assert!(
            unlut_peak <= 203.5,
            "Un-LUT'd C-Log 3 must stay flat (<= 203 nits), got {unlut_peak}"
        );

        // 2. Load a synthetic C-Log 3 -> PQ .cube LUT mapping 18% grey -> 36 nits, 4.0 -> 800 nits
        let n = 17_u32;
        let mut table_rgba = Vec::with_capacity((n as usize).pow(3));
        for bi in 0..n {
            let b_cv = bi as f32 / (n - 1) as f32;
            let b_pq = nits_to_pq((headroom_core::clog3_to_linear(b_cv).max(0.0)) * 200.0);
            for gi in 0..n {
                let g_cv = gi as f32 / (n - 1) as f32;
                let g_pq = nits_to_pq((headroom_core::clog3_to_linear(g_cv).max(0.0)) * 200.0);
                for ri in 0..n {
                    let r_cv = ri as f32 / (n - 1) as f32;
                    let r_pq = nits_to_pq((headroom_core::clog3_to_linear(r_cv).max(0.0)) * 200.0);
                    table_rgba.push([r_pq, g_pq, b_pq, 1.0]);
                }
            }
        }
        let lut = CubeLut {
            title: Some("Test CLog3->PQ".into()),
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table_rgba,
        };
        engine.set_lut(Some(&lut));
        params.lut_path = Some(PathBuf::from("test_clog3_to_pq.cube"));

        let mut enc2 = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine
            .encode_grade_pass(
                &mut enc2,
                &params,
                ResolvedColorProfile::CLog3CinemaGamut,
                false,
            )
            .unwrap();
        engine.encode_light_level_reduction_only(&mut enc2).unwrap();
        engine.queue.submit([enc2.finish()]);
        let (lut_peak, _) = engine.read_frame_light_levels().unwrap();
        assert!(
            (lut_peak - 800.0).abs() < 25.0,
            "Expected ~800 nits after C-Log 3 -> PQ LUT, got {lut_peak}"
        );
    }

    #[test]
    fn present_wgsl_compiles_for_rgba16float_scrgb_swapchain() {
        let headless = pollster::block_on(create_headless_engine()).expect("headless gpu");
        let _windowed = GpuGradingEngine::new(
            headless.device,
            headless.queue,
            Some(wgpu::TextureFormat::Rgba16Float),
        );
    }

    #[test]
    fn p010_chroma_uses_topleft_siting() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");

        let width = 64_u32;
        let height = 64_u32;
        let half_w = (width / 2) as usize;
        let half_h = (height / 2) as usize;

        let y_u16 = vec![420_u16; (width * height) as usize];
        let mut u_u16 = vec![512_u16; half_w * height as usize];
        let v_u16 = vec![512_u16; half_w * height as usize];

        for cx in 0..half_w {
            // Even-row impulse at y = 8 (co-sited with cy = 4)
            u_u16[8 * half_w + cx] = 612;
            // Odd-row impulse at y = 25 (midway between cy = 12 at y = 24 and cy = 13 at y = 26)
            u_u16[25 * half_w + cx] = 612;
        }

        let frame = DecodedYuvFrame::from_tight_planes(
            width,
            height,
            0.0,
            YuvPixelFormat::Yuv422P10Le,
            false,
            bytemuck::cast_slice(&y_u16).to_vec(),
            bytemuck::cast_slice(&u_u16).to_vec(),
            bytemuck::cast_slice(&v_u16).to_vec(),
        );
        engine.upload_frame(&frame);

        let params = GradeParams::default();
        let mut enc = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine
            .encode_grade_pass(&mut enc, &params, ResolvedColorProfile::HdrPqBt2020, false)
            .unwrap();
        let expected_p010_bytes = engine.encode_pack_p010(&mut enc, 0).unwrap();
        engine.queue.submit([enc.finish()]);

        let mut p010_raw = Vec::new();
        engine
            .read_packed_p010_into(0, |bytes| {
                p010_raw.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(p010_raw.len(), expected_p010_bytes);

        let words16: &[u16] = bytemuck::cast_slice(&p010_raw);
        let uv_base = (width * height) as usize;
        let sample_uv = |cx: usize, cy: usize| -> (i32, i32) {
            assert!(cy < half_h);
            let idx = uv_base + (cy * half_w + cx) * 2;
            let cb10 = (words16[idx] >> 6) as i32;
            let cr10 = (words16[idx + 1] >> 6) as i32;
            (cb10, cr10)
        };

        let cx = 16;

        // Even-row impulse at y = 8 -> centered at cy = 4 (~512 + 50 = 562), neighbors unaffected
        let (cb_3, cr_3) = sample_uv(cx, 3);
        let (cb_4, cr_4) = sample_uv(cx, 4);
        let (cb_5, cr_5) = sample_uv(cx, 5);
        assert!((cb_3 - 512).abs() <= 1, "expected neutral cb at cy=3, got {cb_3}");
        assert!((cb_4 - 562).abs() <= 2, "expected ~562 cb at cy=4, got {cb_4}");
        assert!((cb_5 - 512).abs() <= 1, "expected neutral cb at cy=5, got {cb_5}");

        // Odd-row impulse at y = 25 -> split evenly between cy = 12 and cy = 13 (~512 + 25 = 537)
        let (cb_11, cr_11) = sample_uv(cx, 11);
        let (cb_12, cr_12) = sample_uv(cx, 12);
        let (cb_13, cr_13) = sample_uv(cx, 13);
        let (cb_14, cr_14) = sample_uv(cx, 14);
        assert!((cb_11 - 512).abs() <= 1, "expected neutral cb at cy=11, got {cb_11}");
        assert!((cb_12 - 537).abs() <= 2, "expected ~537 cb at cy=12, got {cb_12}");
        assert!((cb_13 - 537).abs() <= 2, "expected ~537 cb at cy=13, got {cb_13}");
        assert!(
            (cb_12 - cb_13).abs() <= 1,
            "expected symmetric vertical split for odd-row impulse: cy=12={cb_12}, cy=13={cb_13}"
        );
        assert!((cb_14 - 512).abs() <= 1, "expected neutral cb at cy=14, got {cb_14}");

        let (cb_0, cr_0) = sample_uv(cx, 0);
        assert!((cb_0 - 512).abs() <= 1, "expected neutral cb at cy=0, got {cb_0}");
        for (row, cr) in [(0, cr_0), (3, cr_3), (4, cr_4), (5, cr_5), (11, cr_11), (12, cr_12), (13, cr_13), (14, cr_14)] {
            assert!((cr - 512).abs() <= 1, "expected neutral cr at cy={row}, got {cr}");
        }
    }

    #[test]
    fn grade_matches_cpu_reference_fast_and_slow_paths() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");

        // Build a 64x16 PQ ramp frame with 8 vertical 8px-wide bands spanning dark -> 2000 nits
        let width = 64_u32;
        let height = 16_u32;
        let sample_nits: [f32; 8] = [0.5, 5.0, 20.0, 36.5, 100.0, 203.0, 800.0, 2000.0];
        let mut y_u16 = vec![64_u16; (width * height) as usize];
        let u_u16 = vec![512_u16; ((width / 2) * height) as usize];
        let v_u16 = vec![512_u16; ((width / 2) * height) as usize];
        let mut exact_input_nits = [0.0_f32; 8];

        for (band, &nits) in sample_nits.iter().enumerate() {
            let code10 = (64.0 + 876.0 * nits_to_pq(nits)).round().clamp(64.0, 940.0) as u16;
            let quantized_pq = (f32::from(code10) - 64.0) / 876.0;
            exact_input_nits[band] = pq_to_nits(quantized_pq);
            for row in 0..height {
                for dx in 0..8_u32 {
                    y_u16[(row * width + (band as u32) * 8 + dx) as usize] = code10;
                }
            }
        }

        let frame = DecodedYuvFrame::from_tight_planes(
            width,
            height,
            0.0,
            YuvPixelFormat::Yuv422P10Le,
            false,
            bytemuck::cast_slice(&y_u16).to_vec(),
            bytemuck::cast_slice(&u_u16).to_vec(),
            bytemuck::cast_slice(&v_u16).to_vec(),
        );
        engine.upload_frame(&frame);

        let cases = [
            (
                "fast_path_no_tonal_zones",
                GradeParams {
                    wb_temp: 20.0,
                    wb_tint: -10.0,
                    exposure_ev: 0.4,
                    saturation: 15.0,
                    vibrance: 20.0,
                    peak_rolloff: PeakRolloff::Nits1000,
                    ..Default::default()
                },
            ),
            (
                "slow_path_with_tonal_zones",
                GradeParams {
                    wb_temp: -15.0,
                    exposure_ev: -0.25,
                    contrast: 22.0,
                    highlights: -30.0,
                    shadows: 25.0,
                    blacks: -10.0,
                    saturation: 10.0,
                    peak_rolloff: PeakRolloff::Nits2000,
                    ..Default::default()
                },
            ),
        ];

        for (name, params) in &cases {
            let mut enc = engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            engine
                .encode_grade_pass(&mut enc, params, ResolvedColorProfile::HdrPqBt2020, false)
                .unwrap();
            engine.queue.submit([enc.finish()]);

            let wb = white_balance_matrix(
                ResolvedColorProfile::HdrPqBt2020,
                params.wb_temp,
                params.wb_tint,
            );
            let exp_gain = 2.0_f32.powf(params.exposure_ev);

            for (band, &in_nits) in exact_input_nits.iter().enumerate() {
                let px_x = (band as u32) * 8 + 4;
                let gpu_rgb = engine.probe_graded_pixel_nits(px_x, 8).unwrap();

                let adapted = mat3_mul_vec(wb, [in_nits, in_nits, in_nits]);
                let pre = [
                    (adapted[0] * exp_gain).clamp(0.0, 10000.0),
                    (adapted[1] * exp_gain).clamp(0.0, 10000.0),
                    (adapted[2] * exp_gain).clamp(0.0, 10000.0),
                ];
                let cpu_rgb = apply_post_lut_hdr_trim(pre, params);

                for ch in 0..3 {
                    let tol = cpu_rgb[ch] * 0.005 + 0.05;
                    assert!(
                        (gpu_rgb[ch] - cpu_rgb[ch]).abs() <= tol,
                        "{name} band {band} ch {ch}: GPU={} vs CPU={} (tol={tol})",
                        gpu_rgb[ch],
                        cpu_rgb[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn accumulated_light_levels_track_max_across_frames() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");
        let params = GradeParams::default();

        // Three frames: (peak, avg) roughly (400, 300), (1500, 800), (900, 900)
        // Running max across all three must be MaxCLL ~ 1500, MaxFALL ~ 900!
        let frames = [
            make_neutral_yuv422p10_frame(64, 64, nits_to_pq(400.0), nits_to_pq(200.0)),
            make_neutral_yuv422p10_frame(64, 64, nits_to_pq(1500.0), nits_to_pq(100.0)),
            make_neutral_yuv422p10_frame(64, 64, nits_to_pq(900.0), nits_to_pq(900.0)),
        ];

        let mut reset_enc = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine.reset_light_level_accumulator(&mut reset_enc);
        engine.queue.submit([reset_enc.finish()]);

        for f in &frames {
            engine.upload_frame(f);
            let mut enc = engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            engine
                .encode_grade_pass(&mut enc, &params, ResolvedColorProfile::HdrPqBt2020, false)
                .unwrap();
            engine.encode_light_level_accumulate(&mut enc).unwrap();
            engine.queue.submit([enc.finish()]);
        }

        let (max_cll, max_fall) = engine.read_accumulated_light_levels().unwrap();
        assert!(
            (max_cll - 1500.0).abs() < 10.0,
            "Expected accumulated MaxCLL ~1500, got {max_cll}"
        );
        assert!(
            (max_fall - 900.0).abs() < 8.0,
            "Expected accumulated MaxFALL ~900, got {max_fall}"
        );
    }

    #[test]
    fn companion_fit_dims_preserves_aspect_without_upscaling() {
        // 4K 16:9 on Pixel 10 Pro XL landscape (2992x1344) -> 2389x1344
        assert_eq!(compute_companion_fit_dims(3840, 2160, 2992, 1344), (2389, 1344));
        // 4K 16:9 on Pixel 10 Pro XL portrait (1344x2992) -> 1344x756
        assert_eq!(compute_companion_fit_dims(3840, 2160, 1344, 2992), (1344, 756));
        // 4K vertical 9:16 on portrait (1344x2992) -> 1344x2389
        assert_eq!(compute_companion_fit_dims(2160, 3840, 1344, 2992), (1344, 2389));
        // 1080p clip on 2992x1344 display -> never upscale past 1920x1080
        assert_eq!(compute_companion_fit_dims(1920, 1080, 2992, 1344), (1920, 1080));
    }

    #[test]
    fn gpu_companion_rgb10a2_pq_pack_roundtrip() {
        let mut engine = pollster::block_on(create_headless_engine()).expect("headless gpu");

        let pq_1000 = nits_to_pq(1000.0);
        let pq_203 = nits_to_pq(203.0);
        let frame = make_neutral_yuv422p10_frame(64, 64, pq_1000, pq_203);
        engine.upload_frame(&frame);

        let params = GradeParams::default();
        let mut enc = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        engine
            .encode_grade_pass(&mut enc, &params, ResolvedColorProfile::HdrPqBt2020, false)
            .unwrap();
        engine.queue.submit([enc.finish()]);

        // Downscale 64x64 -> 32x32 in RGB10A2 PQ
        let started = engine.start_companion_pack(32, 32, 42).unwrap();
        assert!(started);
        assert!(engine.has_pending_companion_readback());

        // Wait for GPU completion then poll non-blocking
        let _ = engine.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let packed = engine
            .poll_companion_frame(None)
            .expect("companion frame ready");
        assert!(!engine.has_pending_companion_readback());
        assert_eq!(packed.width, 32);
        assert_eq!(packed.height, 32);
        assert_eq!(packed.generation, 42);
        assert_eq!(packed.rgba10a2_bytes.len(), 32 * 32 * 4);

        let words: &[u32] = bytemuck::cast_slice(&packed.rgba10a2_bytes);
        let top_word = words[4 * 32 + 16];
        let bot_word = words[28 * 32 + 16];

        let unpack = |w: u32| -> (f32, f32, f32, u32) {
            let r = (w & 0x3FF) as f32 / 1023.0;
            let g = ((w >> 10) & 0x3FF) as f32 / 1023.0;
            let b = ((w >> 20) & 0x3FF) as f32 / 1023.0;
            let a = (w >> 30) & 0x3;
            (pq_to_nits(r), pq_to_nits(g), pq_to_nits(b), a)
        };

        let (tr, tg, tb, ta) = unpack(top_word);
        assert_eq!(ta, 3);
        assert!((tr - 1000.0).abs() < 8.0, "top R={tr}");
        assert!((tg - 1000.0).abs() < 8.0, "top G={tg}");
        assert!((tb - 1000.0).abs() < 8.0, "top B={tb}");

        let (br, bg, bb, ba) = unpack(bot_word);
        assert_eq!(ba, 3);
        assert!((br - 203.0).abs() < 4.0, "bot R={br}");
        assert!((bg - 203.0).abs() < 4.0, "bot G={bg}");
        assert!((bb - 203.0).abs() < 4.0, "bot B={bb}");
    }
}
