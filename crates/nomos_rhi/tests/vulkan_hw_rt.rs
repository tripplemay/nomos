//! Cross-platform Vulkan 1.4 SPIR-V 1.6 Hardware RT Shader, TLAS Matrix Transform,
//! Vendor Accelerator Probe, and Windows/Linux Real Hardware RT GPU Integration Tests.

use std::path::{Path, PathBuf};

use glam::{Mat4, Quat, Vec3};
use nomos_rhi::*;

#[test]
fn slang_vulkan_hw_rt_compiles_all_three_spirv_modules_with_valid_magic() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/vulkan_hw_raytrace.slang");

    let shaders = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&slang_path)
        .expect("compile vulkan_hw_raytrace.slang into 3 SPIR-V 1.6 modules");
    let (rt_words, dn_words, tm_words) = shaders
        .validate_all()
        .expect("all 3 SPIR-V binaries must have valid 0x07230203 magic and 4-byte alignment");

    assert!(rt_words >= 500, "cs_hw_raytrace SPIR-V too small: {rt_words} words");
    assert!(dn_words >= 200, "cs_vk_temporal_denoise SPIR-V too small: {dn_words} words");
    assert!(tm_words >= 100, "cs_tonemap_to_rgba8 SPIR-V too small: {tm_words} words");

    for (label, bytes) in [
        ("cs_hw_raytrace", &shaders.raytrace_spv),
        ("cs_vk_temporal_denoise", &shaders.denoise_spv),
        ("cs_tonemap_to_rgba8", &shaders.tonemap_spv),
    ] {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(magic, SPIRV_MAGIC, "{label} SPIR-V magic mismatch");
        let spv_ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(
            spv_ver, 0x0001_0600,
            "{label} expected SPIR-V 1.6 header (0x00010600), got 0x{spv_ver:08x}"
        );
    }

    // Also verify embedded fallback path works cleanly when given a non-existent path.
    let fallback = SlangCompiler::compile_vulkan_hw_rt_with_fallback(Path::new(
        "/nonexistent/vulkan_hw_raytrace.slang",
    ))
    .expect("embedded Vulkan HW RT SPIR-V fallback must always validate");
    assert_eq!(fallback.compiler_origin, ShaderCompilerOrigin::EmbeddedFallback);
    fallback.validate_all().expect("embedded SPIR-V binaries valid");
}

#[test]
fn vk_transform_3x4_row_major_conversion_matches_column_major_mat4() {
    let translation = Vec3::new(12.5, -3.25, 48.75);
    let rotation = Quat::from_xyzw(0.18257418, 0.36514837, 0.5477225, 0.73029673).normalize();
    let scale = Vec3::new(2.5, 0.75, 4.0);
    let mat = Mat4::from_scale_rotation_translation(scale, rotation, translation);

    let vk_mat = mat4_cols_to_vk_transform_3x4(mat.to_cols_array_2d());

    // Verify translation resides in row-major column 3 (indices 3, 7, 11).
    assert!((vk_mat[3] - translation.x).abs() < 1e-6);
    assert!((vk_mat[7] - translation.y).abs() < 1e-6);
    assert!((vk_mat[11] - translation.z).abs() < 1e-6);

    // Verify transforming arbitrary local points matches glam::Mat4::transform_point3 identically.
    for pt in [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(-3.2, 5.4, -7.8),
    ] {
        let expected = mat.transform_point3(pt);
        let actual = Vec3::new(
            vk_mat[0] * pt.x + vk_mat[1] * pt.y + vk_mat[2] * pt.z + vk_mat[3],
            vk_mat[4] * pt.x + vk_mat[5] * pt.y + vk_mat[6] * pt.z + vk_mat[7],
            vk_mat[8] * pt.x + vk_mat[9] * pt.y + vk_mat[10] * pt.z + vk_mat[11],
        );
        assert!(
            (expected - actual).length() < 1e-4,
            "row-major 3x4 mismatch for {pt:?}: expected={expected:?} actual={actual:?}"
        );
    }
}

#[test]
fn vendor_upscaler_probe_reports_clean_fallback_and_vendor_classification() {
    assert_eq!(GpuVendorKind::from_pci_vendor_id(0x10DE), GpuVendorKind::Nvidia);
    assert_eq!(GpuVendorKind::from_pci_vendor_id(0x1002), GpuVendorKind::Amd);
    assert_eq!(GpuVendorKind::from_pci_vendor_id(0x8086), GpuVendorKind::Intel);
    assert_eq!(GpuVendorKind::from_pci_vendor_id(0x106B), GpuVendorKind::Apple);
    assert_eq!(GpuVendorKind::from_pci_vendor_id(0x9999), GpuVendorKind::Other(0x9999));

    let empty_dir = PathBuf::from("/nonexistent_nomos_vendor_sdk_dir");
    let report =
        probe_vendor_accelerators_report(GpuVendorKind::Nvidia, std::slice::from_ref(&empty_dir));
    assert_eq!(report.vendor, GpuVendorKind::Nvidia);
    assert_eq!(
        report.active_denoiser,
        VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute
    );

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let probe = probe_and_load_vendor_accelerators(
            GpuVendorKind::Nvidia,
            std::slice::from_ref(&empty_dir),
        );
        assert_eq!(probe.report.vendor, GpuVendorKind::Nvidia);
        assert_eq!(
            probe.report.active_denoiser,
            VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute
        );
        let query = probe.try_query_streamline_dlss_features();
        assert!(query.fallback_recommended);
        assert!(!query.diagnostic.is_empty());
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn mean_patch_luma_and_rgb(
    frame: &RenderedFrame,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> (f32, [f32; 3]) {
    let mut sum_l = 0.0_f64;
    let mut sum_rgb = [0.0_f64; 3];
    let mut n = 0_u64;
    for y in y0..y1.min(frame.height) {
        for x in x0..x1.min(frame.width) {
            let i = ((y * frame.width + x) * 4) as usize;
            let r = f64::from(frame.rgba8[i]) / 255.0;
            let g = f64::from(frame.rgba8[i + 1]) / 255.0;
            let b = f64::from(frame.rgba8[i + 2]) / 255.0;
            sum_rgb[0] += r;
            sum_rgb[1] += g;
            sum_rgb[2] += b;
            sum_l += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            n += 1;
        }
    }
    let denom = n.max(1) as f64;
    (
        (sum_l / denom) as f32,
        [
            (sum_rgb[0] / denom) as f32,
            (sum_rgb[1] / denom) as f32,
            (sum_rgb[2] / denom) as f32,
        ],
    )
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn vulkan_hw_rt_and_roof_cutaway_zero_light_leak_when_gpu_available() {
    use nomos_core::{WorldPos, MICROMETERS_PER_METER};

    let mut rt = match VulkanRayTracingBackend::new_headless() {
        Ok(b) => b,
        Err(err) => {
            println!("[VULKAN_HW_RT] SKIP (no hardware RT Vulkan 1.3/1.4 GPU available): {err}");
            return;
        }
    };

    let caps = rt.capabilities().clone();
    assert!(caps.supports_ray_query);
    assert!(caps.supports_acceleration_structure);
    assert!(caps.supports_synchronization2);

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/vulkan_hw_raytrace.slang");
    let scene_dir = root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");

    let shaders = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&slang_path)
        .expect("compile vulkan_hw_raytrace.slang");

    // Part 1: 8-frame Qinghe RT + Temporal Compute Denoiser variance reduction proof.
    let lockfile =
        nomos_world_ir::resolve_scene_directory(&scene_dir).expect("resolve Qinghe scene");
    let (w, h) = (320_u32, 180_u32);
    let mut snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, w, h);
    let cam = SceneCameraView {
        z_near: 0.2,
        z_far: 200.0,
        ..SceneCameraView::default()
    };
    let banner_tf = WorldPos::from_meters_i64(4, 2, -6)
        .expect("pos")
        .camera_relative_transform_f32(cam.origin, 0, 0)
        * Mat4::from_scale(Vec3::new(1.2, 2.4, 0.25));
    snapshot.append_custom_mesh(
        &unit_cube_vertices(),
        DrawUniforms {
            model: banner_tf.to_cols_array_2d(),
            base_color: [1.45, 0.95, 0.25, 1.0],
            metallic_roughness_mat_id: [0.15, 0.35, 0.0, 10.0],
        },
    );

    let mut final_out = None;
    for frame_idx in 0..8_u32 {
        let cfg = VulkanRtFrameConfig {
            frame_index: frame_idx,
            reset_history: frame_idx == 0,
            enable_denoiser: true,
            capture_noisy_comparison: frame_idx == 7,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            cutaway_roof_boxes: Vec::new(),
        };
        let out = rt
            .render_scene(&shaders, &snapshot, &cfg)
            .expect("render Vulkan HW RT Qinghe frame");
        if frame_idx == 7 {
            final_out = Some(out);
        }
    }
    let out = final_out.expect("frame 7 output");
    let noisy = out.noisy_frame.as_ref().expect("noisy A/B frame");

    assert_eq!(
        out.denoiser_mode,
        VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute
    );
    assert!(out.blas_count >= 2, "expected >= 2 BLASes, got {}", out.blas_count);
    assert!(
        out.tlas_instance_count >= 10,
        "expected >= 10 TLAS instances, got {}",
        out.tlas_instance_count
    );
    assert!(
        out.frame.non_background_pixels > 20_000,
        "expected > 20,000 non-background pixels, got {}",
        out.frame.non_background_pixels
    );
    assert!(
        out.denoised_luma_variance < out.noisy_luma_variance,
        "expected Vulkan denoised variance ({:.6}) < noisy variance ({:.6})",
        out.denoised_luma_variance,
        out.noisy_luma_variance
    );
    assert_ne!(out.frame.pixel_blake3, noisy.pixel_blake3);

    let reduction_pct =
        (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance.max(1e-9))) * 100.0;

    // Part 2: Enclosed-room hardware TLAS `ROOF_CUTAWAY_NO_LEAK` (0b10) zero light-leak proof.
    let (rw, rh) = (160_u32, 160_u32);
    let room_cam = SceneCameraView {
        origin: WorldPos::from_micrometers(0, 12 * MICROMETERS_PER_METER, 10_000),
        target: WorldPos::ZERO,
        fov_y_rad: 0.72,
        z_near: 0.1,
        z_far: 120.0,
    };
    let mut room = SceneRenderSnapshot::build_empty_with_camera(room_cam, rw, rh);
    room.frame_uniforms.sun_dir_intensity = [0.10, 0.99, 0.10, 4.5];
    room.frame_uniforms.sun_color = [1.0, 0.95, 0.85, 0.35];

    let wall_col = [0.48, 0.45, 0.42, 1.0];
    let floor_col = [0.85, 0.52, 0.28, 1.0];
    let matte = [0.0, 0.90, 0.0, 1.0];
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.0, 0.2, 8.0), Vec3::new(0.0, -0.1, 0.0), floor_col, matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, -4.0), wall_col, matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, 4.0), wall_col, matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(-4.0, 2.0, 0.0), wall_col, matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(4.0, 2.0, 0.0), wall_col, matte);

    let roof_model = (WorldPos::ZERO.camera_relative_transform_f32(room_cam.origin, 0, 0)
        * Mat4::from_translation(Vec3::new(0.0, 4.15, 0.0))
        * Mat4::from_scale(Vec3::new(8.8, 0.3, 8.8)))
    .to_cols_array_2d();
    let roof_color = [0.12, 0.28, 0.92, 1.0];

    let run_room = |rt: &mut VulkanRayTracingBackend, roofs: Vec<MetalRtCutawayRoof>| -> VulkanRtRenderedFrame {
        rt.reset_temporal_history();
        let mut last = None;
        for i in 0..4_u32 {
            let cfg = VulkanRtFrameConfig {
                frame_index: i,
                reset_history: i == 0,
                enable_denoiser: true,
                capture_noisy_comparison: false,
                sun_softness_rad: 0.03,
                gi_bounce_intensity: 0.8,
                cutaway_roof_boxes: roofs.clone(),
            };
            last = Some(rt.render_scene(&shaders, &room, &cfg).expect("render Vulkan room RT"));
        }
        last.expect("rendered")
    };

    let cutaway_out = run_room(
        &mut rt,
        vec![MetalRtCutawayRoof {
            model: roof_model,
            base_color: roof_color,
            visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
        }],
    );
    let open_out = run_room(&mut rt, Vec::new());
    let opaque_out = run_room(
        &mut rt,
        vec![MetalRtCutawayRoof {
            model: roof_model,
            base_color: roof_color,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        }],
    );

    let (cutaway_luma, cutaway_rgb) = mean_patch_luma_and_rgb(&cutaway_out.frame, 64, 64, 96, 96);
    let (open_luma, open_rgb) = mean_patch_luma_and_rgb(&open_out.frame, 64, 64, 96, 96);
    let (opaque_luma, opaque_rgb) = mean_patch_luma_and_rgb(&opaque_out.frame, 64, 64, 96, 96);

    assert!(
        opaque_rgb[2] > opaque_rgb[0] + 0.15,
        "opaque roof should show blue roof, got rgb={opaque_rgb:?}"
    );
    assert!(
        open_rgb[0] > open_rgb[2] + 0.10 && open_luma > 0.45,
        "open roof floor should be bright warm terracotta, got luma={open_luma:.4} rgb={open_rgb:?}"
    );
    assert!(
        cutaway_rgb[2] <= cutaway_rgb[0] + 0.05,
        "ROOF_CUTAWAY_NO_LEAK must NOT block primary camera with blue roof, got rgb={cutaway_rgb:?}"
    );
    assert!(
        cutaway_luma < open_luma * 0.20,
        "ROOF_CUTAWAY_NO_LEAK interior floor ({cutaway_luma:.4}) must be <20% of open roof ({open_luma:.4})"
    );

    if let Ok(dump_dir) = std::env::var("NOMOS_RT_DUMP_DIR") {
        let dir = Path::new(&dump_dir);
        let _ = out.frame.write_png(&dir.join("qinghe_vk_hw_rt_denoised.png"));
        let _ = noisy.write_png(&dir.join("qinghe_vk_hw_rt_noisy.png"));
        let _ = cutaway_out.frame.write_png(&dir.join("vk_cutaway_zero_leak.png"));
    }

    println!(
        "[VULKAN_HW_RT] gpu='{}' ({:?}) vk={}.{}.{} vk14={} nv_clas={} mesh={} coop_mat={} sl_loaded={} noisy_var={:.6} denoised_var={:.6} reduction={:.1}% cutaway_ratio={:.2}% (opaque_luma={:.3})",
        caps.device_name,
        caps.vendor,
        caps.api_version_major,
        caps.api_version_minor,
        caps.api_version_patch,
        caps.supports_vulkan_1_4,
        caps.supports_nv_clas,
        caps.supports_mesh_shader,
        caps.supports_cooperative_matrix,
        caps.vendor_accelerators.streamline_dll_loaded,
        out.noisy_luma_variance,
        out.denoised_luma_variance,
        reduction_pct,
        (cutaway_luma / open_luma.max(1e-6)) * 100.0,
        opaque_luma,
    );
}
