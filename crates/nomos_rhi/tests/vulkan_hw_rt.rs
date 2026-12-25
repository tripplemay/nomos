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
fn slang_vulkan_frontier_compiles_all_six_spirv_1_6_modules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/vulkan_hw_frontier.slang");

    let bundle = SlangCompiler::compile_vulkan_frontier_with_fallback(&slang_path)
        .expect("compile vulkan_hw_frontier.slang into 6 SPIR-V 1.6 modules");
    let counts = bundle
        .validate_all()
        .expect("all 6 frontier SPIR-V binaries must validate");
    for (idx, bytes) in [
        &bundle.mesh_spv,
        &bundle.frag_spv,
        &bundle.deferred_rt_spv,
        &bundle.ser_rgen_spv,
        &bundle.ser_rmiss_spv,
        &bundle.ser_rchit_spv,
    ]
    .into_iter()
    .enumerate()
    {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(magic, SPIRV_MAGIC, "frontier module {idx} magic mismatch");
        let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(ver, 0x0001_0600, "frontier module {idx} expected SPIR-V 1.6");
        assert!(counts[idx] >= 20, "frontier module {idx} too short: {}w", counts[idx]);
    }
    let embedded = CompiledVulkanFrontierShaders::embedded_default()
        .expect("embedded frontier bundle must validate");
    embedded.validate_all().expect("embedded frontier valid");
}

#[test]
fn vulkan_clas_abi_sizes_and_bitfields_match_khronos_spec() {
    use core::mem::size_of;
    use nomos_rhi::vulkan_clas::*;

    assert_eq!(size_of::<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>(), 64);
    assert_eq!(size_of::<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>(), 16);
    assert_eq!(size_of::<VkClusterAccelerationStructureInputInfoNV>(), 40);
    assert_eq!(size_of::<VkClusterAccelerationStructureCommandsInfoNV>(), 160);
    assert_eq!(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV,
        1_000_569_000
    );
    assert_eq!(
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV,
        1_000_569_007
    );
    assert_eq!(
        size_of::<nomos_rhi::vulkan_frontier::VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV>(),
        24
    );
    assert_eq!(
        nomos_rhi::vulkan_frontier::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV,
        1_000_429_008
    );

    let packed = pack_clas_triangle_counts(12, 36, 0, VK_CLUSTER_AS_INDEX_FORMAT_16BIT_NV, 0);
    assert_eq!(packed & 0x1FF, 12);
    assert_eq!((packed >> 9) & 0x1FF, 36);
    assert_eq!((packed >> 24) & 0x0F, VK_CLUSTER_AS_INDEX_FORMAT_16BIT_NV);

    let geo = pack_clas_geometry_index_and_flags(
        7,
        VK_CLUSTER_AS_GEOMETRY_OPAQUE_BIT_NV | VK_CLUSTER_AS_GEOMETRY_CULL_DISABLE_BIT_NV,
    );
    assert_eq!(geo & 0x00FF_FFFF, 7);
    assert_eq!(geo >> 29, 5);

    let chunks = partition_triangles_into_clas_chunks(10, 150);
    assert_eq!(chunks, vec![(10, 63), (73, 63), (136, 24)]);

    let adaptive = partition_triangles_into_clas_chunks_with_limit(0, 600, 85);
    assert_eq!(adaptive, vec![(0, 255), (255, 255), (510, 90)]);

    let terrain_chunks = partition_triangles_into_clas_chunks_with_limit(0, 32_768 * 3, 85);
    assert_eq!(terrain_chunks.len(), 386);
    let single_blas = group_clas_chunks_into_multi_cluster_blases(&terrain_chunks, 16_777_215);
    assert_eq!(single_blas, vec![(0, 386, 0, 32_768 * 3)]);
    let split_blas = group_clas_chunks_into_multi_cluster_blases(&adaptive, 1);
    assert_eq!(split_blas, vec![(0, 2, 0, 510), (2, 1, 510, 90)]);
}

#[test]
fn vulkan_pipeline_mode_resolution_and_meshlet_partitioning() {
    use nomos_rhi::vulkan_frontier::build_meshlet_draw_descs;

    for mode in VulkanRtPipelineMode::ALL_CONCRETE {
        assert_eq!(VulkanRtPipelineMode::parse_str(mode.as_str()).unwrap(), mode);
    }
    assert_eq!(
        VulkanRtPipelineMode::parse_str("auto").unwrap(),
        VulkanRtPipelineMode::AutoFrontier
    );
    assert!(VulkanRtPipelineMode::parse_str("bogus").is_err());

    let empty_dir = PathBuf::from("/nonexistent_nomos_vendor_sdk_dir");
    let va = probe_vendor_accelerators_report(GpuVendorKind::Nvidia, &[empty_dir]);
    let mut caps = VulkanRtCapabilities {
        device_name: "Mock L4".to_owned(),
        pci_vendor_id: 0x10DE,
        pci_device_id: 0x27B8,
        vendor: GpuVendorKind::Nvidia,
        api_version_major: 1,
        api_version_minor: 4,
        api_version_patch: 312,
        driver_name: "NVIDIA".to_owned(),
        supports_vulkan_1_4: true,
        supports_ray_query: true,
        supports_acceleration_structure: true,
        supports_nv_clas: false,
        supports_mesh_shader: false,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_cooperative_vector: false,
        supports_descriptor_indexing: true,
        supports_synchronization2: true,
        supports_nv_ser: false,
        nv_ser_reordering_hint: 0,
        supports_opacity_micromap: false,
        supports_rt_motion_blur: false,
        supports_linear_swept_spheres: false,
        supports_lss_spheres: false,
        supports_lss_linear_swept_spheres: false,
        supports_dynamic_rendering: false,
        clas_max_vertices_per_cluster: 0,
        clas_max_triangles_per_cluster: 0,
        mesh_max_output_vertices: 0,
        mesh_max_output_primitives: 0,
        vendor_accelerators: va,
    };
    assert_eq!(
        VulkanRtPipelineMode::AutoFrontier.resolve_for_capabilities(&caps),
        VulkanRtPipelineMode::StandardRayQuery
    );
    caps.supports_nv_clas = true;
    assert_eq!(
        VulkanRtPipelineMode::AutoFrontier.resolve_for_capabilities(&caps),
        VulkanRtPipelineMode::NvClasRayQuery
    );
    caps.supports_mesh_shader = true;
    caps.supports_dynamic_rendering = true;
    caps.supports_nv_ser = true;
    assert_eq!(
        VulkanRtPipelineMode::AutoFrontier.resolve_for_capabilities(&caps),
        VulkanRtPipelineMode::MeshShaderClasHybrid
    );
    assert_eq!(caps.supported_pipeline_modes().len(), 6);

    let meshlets = build_meshlet_draw_descs(&[(0, 150, 3), (200, 36, 2)]);
    assert_eq!(meshlets.len(), 4);
    assert_eq!(meshlets[0], GpuMeshletDrawDesc { instance_idx: 0, vertex_start: 0, tri_count: 21, visibility_mask: 3 });
    assert_eq!(meshlets[2], GpuMeshletDrawDesc { instance_idx: 0, vertex_start: 126, tri_count: 8, visibility_mask: 3 });
    assert_eq!(meshlets[3], GpuMeshletDrawDesc { instance_idx: 1, vertex_start: 200, tri_count: 12, visibility_mask: 2 });
}

#[test]
fn vulkan_gpu_timestamp_delta_handles_wraparound_and_scales_ns() {
    // 1 ms = 1_000_000 ns
    let dt = compute_gpu_timestamp_delta_ms(100, 1_000_100, 64, 1.0);
    assert!((dt - 1.0).abs() < 1e-5, "expected 1.0 ms, got {dt}");

    // 32-bit wrap-around: end wrapped past 2^32
    let wrap_dt = compute_gpu_timestamp_delta_ms(u32::MAX as u64 - 500, 499, 32, 1000.0);
    assert!((wrap_dt - 1.0).abs() < 1e-5, "expected wrapped 1.0 ms, got {wrap_dt}");

    // Invalid bit count or non-positive period yields 0.0 cleanly
    assert_eq!(compute_gpu_timestamp_delta_ms(10, 20, 0, 1.0), 0.0);
    assert_eq!(compute_gpu_timestamp_delta_ms(10, 20, 64, 0.0), 0.0);
    assert_eq!(compute_gpu_timestamp_delta_ms(10, 20, 64, f32::NAN), 0.0);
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
            pipeline_mode: VulkanRtPipelineMode::StandardRayQuery,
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
                pipeline_mode: VulkanRtPipelineMode::StandardRayQuery,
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
        "[VULKAN_HW_RT] gpu='{}' ({:?} dev_id=0x{:04X}) vk={}.{}.{} vk14={} nv_clas={} mesh={} ser={} (hint={}) lss={} (sph={}, lss={}) coop_mat={} coop_mat2={} coop_vec={} sl_loaded={} noisy_var={:.6} denoised_var={:.6} reduction={:.1}% cutaway_ratio={:.2}% (opaque_luma={:.3})",
        caps.device_name,
        caps.vendor,
        caps.pci_device_id,
        caps.api_version_major,
        caps.api_version_minor,
        caps.api_version_patch,
        caps.supports_vulkan_1_4,
        caps.supports_nv_clas,
        caps.supports_mesh_shader,
        caps.supports_nv_ser,
        caps.nv_ser_reordering_hint,
        caps.supports_linear_swept_spheres,
        caps.supports_lss_spheres,
        caps.supports_lss_linear_swept_spheres,
        caps.supports_cooperative_matrix,
        caps.supports_cooperative_matrix2,
        caps.supports_cooperative_vector,
        caps.vendor_accelerators.streamline_dll_loaded,
        out.noisy_luma_variance,
        out.denoised_luma_variance,
        reduction_pct,
        (cutaway_luma / open_luma.max(1e-6)) * 100.0,
        opaque_luma,
    );
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn vulkan_frontier_all_supported_modes_match_reference_and_cutaway_when_gpu_available() {
    use nomos_core::{WorldPos, MICROMETERS_PER_METER};

    let mut rt = match VulkanRayTracingBackend::new_headless() {
        Ok(b) => b,
        Err(err) => {
            println!("[VULKAN_FRONTIER] SKIP (no hardware RT Vulkan GPU available): {err}");
            return;
        }
    };
    let caps = rt.capabilities().clone();
    let modes = caps.supported_pipeline_modes();
    assert!(modes.contains(&VulkanRtPipelineMode::StandardRayQuery));

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let shaders = SlangCompiler::compile_vulkan_hw_rt_with_fallback(
        &root.join("shaders/vulkan_hw_raytrace.slang"),
    )
    .expect("compile vulkan_hw_raytrace.slang");
    let lockfile = nomos_world_ir::resolve_scene_directory(
        &root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay"),
    )
    .expect("resolve Qinghe scene");
    let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, 320, 180);

    let room_cam = SceneCameraView {
        origin: WorldPos::from_micrometers(0, 12 * MICROMETERS_PER_METER, 10_000),
        target: WorldPos::ZERO,
        fov_y_rad: 0.72,
        z_near: 0.1,
        z_far: 120.0,
    };
    let mut room = SceneRenderSnapshot::build_empty_with_camera(room_cam, 160, 160);
    room.frame_uniforms.sun_dir_intensity = [0.10, 0.99, 0.10, 4.5];
    room.frame_uniforms.sun_color = [1.0, 0.95, 0.85, 0.35];
    let matte = [0.0, 0.90, 0.0, 1.0];
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.0, 0.2, 8.0), Vec3::new(0.0, -0.1, 0.0), [0.85, 0.52, 0.28, 1.0], matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, -4.0), [0.48, 0.45, 0.42, 1.0], matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, 4.0), [0.48, 0.45, 0.42, 1.0], matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(-4.0, 2.0, 0.0), [0.48, 0.45, 0.42, 1.0], matte);
    room.append_world_box(room_cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(4.0, 2.0, 0.0), [0.48, 0.45, 0.42, 1.0], matte);
    let roof_model = (WorldPos::ZERO.camera_relative_transform_f32(room_cam.origin, 0, 0)
        * Mat4::from_translation(Vec3::new(0.0, 4.15, 0.0))
        * Mat4::from_scale(Vec3::new(8.8, 0.3, 8.8)))
    .to_cols_array_2d();

    let mut ref_frame: Option<RenderedFrame> = None;
    for mode in modes {
        rt.reset_temporal_history();
        let mut last = None;
        for i in 0..8_u32 {
            let cfg = VulkanRtFrameConfig {
                frame_index: i,
                reset_history: i == 0,
                enable_denoiser: true,
                capture_noisy_comparison: i == 7,
                pipeline_mode: mode,
                ..VulkanRtFrameConfig::default()
            };
            last = Some(
                rt.render_scene(&shaders, &snapshot, &cfg)
                    .unwrap_or_else(|e| panic!("mode {mode:?} frame {i} failed: {e}")),
            );
        }
        let out = last.expect("mode output");
        assert_eq!(out.active_pipeline_mode, mode);
        assert!(out.denoised_luma_variance <= out.noisy_luma_variance);
        if matches!(
            mode,
            VulkanRtPipelineMode::NvClasRayQuery
                | VulkanRtPipelineMode::MeshShaderClasHybrid
                | VulkanRtPipelineMode::NvSerClasHitObject
        ) {
            assert!(out.clas_cluster_count >= 1, "{mode:?} expected clas_cluster_count >= 1");
        }
        if matches!(
            mode,
            VulkanRtPipelineMode::MeshShaderHybrid | VulkanRtPipelineMode::MeshShaderClasHybrid
        ) {
            assert!(out.meshlet_draw_count >= 1, "{mode:?} expected meshlet_draw_count >= 1");
        }
        if matches!(
            mode,
            VulkanRtPipelineMode::NvSerHitObject | VulkanRtPipelineMode::NvSerClasHitObject
        ) {
            assert_eq!(out.ser_reordered_passes, 2, "{mode:?} expected 2 SER reorder passes");
        }

        let mad_u8 = if let Some(ref_f) = &ref_frame {
            ref_f.mean_abs_rgb_diff(&out.frame) * 255.0
        } else {
            ref_frame = Some(out.frame.clone());
            0.0
        };
        assert!(
            mad_u8 < 8.0,
            "mode {mode:?} MAD vs StandardRayQuery too high: {mad_u8:.2}/255"
        );

        let mut render_room = |roofs: Vec<MetalRtCutawayRoof>| -> RenderedFrame {
            rt.reset_temporal_history();
            let mut r_last = None;
            for i in 0..4_u32 {
                let cfg = VulkanRtFrameConfig {
                    frame_index: i,
                    reset_history: i == 0,
                    enable_denoiser: true,
                    capture_noisy_comparison: false,
                    sun_softness_rad: 0.03,
                    gi_bounce_intensity: 0.8,
                    pipeline_mode: mode,
                    cutaway_roof_boxes: roofs.clone(),
                };
                r_last = Some(
                    rt.render_scene(&shaders, &room, &cfg)
                        .expect("frontier cutaway frame")
                        .frame,
                );
            }
            r_last.expect("room frame")
        };
        let cut_f = render_room(vec![MetalRtCutawayRoof {
            model: roof_model,
            base_color: [0.12, 0.28, 0.92, 1.0],
            visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
        }]);
        let open_f = render_room(Vec::new());
        let (cut_luma, cut_rgb) = mean_patch_luma_and_rgb(&cut_f, 64, 64, 96, 96);
        let (open_luma, _) = mean_patch_luma_and_rgb(&open_f, 64, 64, 96, 96);
        assert!(cut_rgb[2] <= cut_rgb[0] + 0.05, "{mode:?} blue roof leaked into primary view");
        assert!(
            cut_luma < open_luma * 0.20,
            "{mode:?} cutaway floor ({cut_luma:.4}) >= 20% of open roof ({open_luma:.4})"
        );
        println!(
            "[VULKAN_FRONTIER] mode={} PASS | MAD={:.2}/255 | cut={:.2}% | clas={} mesh={} ser={}",
            mode.as_str(),
            mad_u8,
            (cut_luma / open_luma.max(1e-6)) * 100.0,
            out.clas_cluster_count,
            out.meshlet_draw_count,
            out.ser_reordered_passes
        );
    }
}

#[test]
fn morton_grid_shrinks_clas_cluster_aabb_perimeter_over_4x() {
    use nomos_rhi::vulkan_clas::partition_triangles_into_clas_chunks_with_limit;

    let (row_verts, row_idx) = generate_subdivided_grid_mesh(128, 128, 0.36);
    let (morton_verts, morton_idx) = generate_morton_subdivided_grid_mesh(128, 128, 0.36);

    assert_eq!(row_verts.len(), 129 * 129);
    assert_eq!(morton_verts.len(), 129 * 129);
    assert_eq!(row_idx.len(), 32_768 * 3);
    assert_eq!(morton_idx.len(), 32_768 * 3);

    let cluster_perimeters = |verts: &[VertexData], idxs: &[u32]| -> (f32, f32) {
        let chunks = partition_triangles_into_clas_chunks_with_limit(0, idxs.len() as u32, 85);
        let mut max_p = 0.0_f32;
        let mut sum_p = 0.0_f64;
        for (start, count) in &chunks {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            for &vi in &idxs[*start as usize..(*start + *count) as usize] {
                let p = verts[vi as usize].pos_u;
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_z = min_z.min(p[2]);
                max_z = max_z.max(p[2]);
            }
            let perim = (max_x - min_x) + (max_z - min_z);
            max_p = max_p.max(perim);
            sum_p += f64::from(perim);
        }
        (max_p, (sum_p / chunks.len() as f64) as f32)
    };

    let (row_max, row_mean) = cluster_perimeters(&row_verts, &row_idx);
    let (morton_max, morton_mean) = cluster_perimeters(&morton_verts, &morton_idx);
    println!(
        "[MORTON_CLAS] row_major: max={row_max:.2}m mean={row_mean:.2}m | morton_2d: max={morton_max:.2}m mean={morton_mean:.2}m | max_shrink={:.2}x mean_shrink={:.2}x",
        row_max / morton_max,
        row_mean / morton_mean
    );
    assert!(
        row_max / morton_max >= 4.0,
        "expected Morton max cluster perimeter >= 4x tighter than row-major ({row_max:.2}m vs {morton_max:.2}m)"
    );
    assert!(
        row_mean / morton_mean >= 2.5,
        "expected Morton mean cluster perimeter >= 2.5x tighter than row-major ({row_mean:.2}m vs {morton_mean:.2}m)"
    );
}
