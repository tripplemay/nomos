//! Consolidated `nomos_rhi` integration test suite (all 21 core RHI tests).

use std::env;
use std::fs;
use std::path::Path;

use glam::{Mat4, Vec3};
use nomos_core::{math::DetMath, Tick, WorldPos};
use nomos_rhi::*;

#[inline]
fn det_normalize3(v: Vec3) -> Vec3 {
    let l = DetMath::sqrt_f32(v.x * v.x + v.y * v.y + v.z * v.z);
    if l <= 1e-12 {
        Vec3::Y
    } else {
        Vec3::new(v.x / l, v.y / l, v.z / l)
    }
}

#[inline]
fn luma_rgb(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[test]
fn barrier_state_machine_rejects_uninitialized_reads() {
    assert_eq!(
        validate_barrier_transition(
            RenderResourceState::Undefined,
            RenderResourceState::ComputeShaderRead
        ),
        Err(RenderGraphBarrierError::ReadBeforeWrite(
            RenderResourceState::ComputeShaderRead
        ))
    );
    assert_eq!(
        validate_barrier_transition(
            RenderResourceState::Undefined,
            RenderResourceState::ComputeShaderReadWrite
        ),
        Ok(RenderResourceState::ComputeShaderReadWrite)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn dual_track_metal_and_wgpu_render_qinghe_first_frame_with_visual_parity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/pbr_basic.slang");
    let scene_dir = root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");

    let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&slang_path)
        .expect("compile Slang shaders");
    let lockfile =
        nomos_world_ir::resolve_scene_directory(&scene_dir).expect("resolve Qinghe scene");
    let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, 320, 180);

    let metal = MetalBackend::new_headless().expect("init Metal backend");
    let wgpu = WgpuBackend::new_headless().expect("init wgpu backend");

    let metal_frame = metal.render_scene(&shaders, &snapshot).expect("Metal render");
    let wgpu_frame = wgpu.render_scene(&shaders, &snapshot).expect("wgpu render");

    assert!(
        metal_frame.non_background_pixels > 5_000,
        "expected shaded geometry on Metal, got {} pixels",
        metal_frame.non_background_pixels
    );
    assert!(
        wgpu_frame.non_background_pixels > 5_000,
        "expected shaded geometry on wgpu, got {} pixels",
        wgpu_frame.non_background_pixels
    );
    assert_eq!(
        metal_frame.render_graph_blake3,
        wgpu_frame.render_graph_blake3
    );

    let mad = metal_frame.mean_abs_rgb_diff(&wgpu_frame);
    assert!(
        mad < (5.0 / 255.0),
        "Metal vs wgpu MAD too high: {:.6} ({:.2}/255)",
        mad,
        mad * 255.0
    );
}

#[cfg(target_os = "macos")]
#[test]
fn tri_track_rayquery_gi_shader_compiles_on_live_metal_wgpu_and_spirv() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gi_path = root.join("shaders/rayquery_gi.slang");
    let tri = SlangCompiler::compile_compute_tri_track(&gi_path)
        .expect("compile rayquery_gi.slang tri-track");
    assert_eq!(tri.spirv_magic(), Some(SPIRV_MAGIC));

    let metal = MetalBackend::new_headless().expect("init Metal backend");
    let max_threads = metal
        .verify_compute_shader_msl(&tri.msl_source, &tri.entry_point)
        .expect("Metal hardware compute PSO compile for cs_restir_gi");
    assert!(
        max_threads >= 64,
        "expected >=64 threads/group, got {max_threads}"
    );

    let wgpu = WgpuBackend::new_headless().expect("init wgpu backend");
    wgpu.verify_compute_shader_wgsl(&tri.wgsl_source, &tri.entry_point)
        .expect("wgpu/Naga compute pipeline compile for cs_restir_gi");
}

#[test]
fn render_graph_v01_validates_barriers_and_rejects_hazards() {
    let mut g = RenderGraphBuilder::new();
    let color = g.add_resource(
        "color_rt",
        ResourceKind::ColorTexture2D {
            width: 320,
            height: 180,
        },
        RenderResourceState::Undefined,
    );
    let depth = g.add_resource(
        "depth_rt",
        ResourceKind::DepthTexture2D {
            width: 320,
            height: 180,
        },
        RenderResourceState::Undefined,
    );
    let albedo = g.add_resource(
        "albedo_tex",
        ResourceKind::ColorTexture2D {
            width: 64,
            height: 64,
        },
        RenderResourceState::ComputeShaderRead,
    );
    g.add_pass(RenderPassDecl {
        name: "pbr_whitebox_forward".to_owned(),
        reads: vec![ResourceAccess {
            resource: albedo,
            state: RenderResourceState::ComputeShaderRead,
        }],
        writes: vec![
            ResourceAccess {
                resource: color,
                state: RenderResourceState::RasterColorAttachment,
            },
            ResourceAccess {
                resource: depth,
                state: RenderResourceState::RasterDepthReadWrite,
            },
        ],
    });
    g.add_pass(RenderPassDecl {
        name: "present_readback".to_owned(),
        reads: vec![ResourceAccess {
            resource: color,
            state: RenderResourceState::PresentSrc,
        }],
        writes: vec![],
    });

    let c1 = g.compile().expect("valid forward -> present graph");
    let c2 = g.compile().expect("deterministic repeat compile");
    assert_eq!(c1.graph_blake3, c2.graph_blake3);
    assert!(c1.barriers_before_pass[1].after_write);
    assert!(c1.barriers_before_pass[1].before_read);
    assert_eq!(
        c1.final_states.get(&color),
        Some(&RenderResourceState::PresentSrc)
    );

    let mut bad_read = RenderGraphBuilder::new();
    let res = bad_read.add_resource(
        "uninit",
        ResourceKind::Buffer,
        RenderResourceState::Undefined,
    );
    bad_read.add_pass(RenderPassDecl {
        name: "bad".to_owned(),
        reads: vec![ResourceAccess {
            resource: res,
            state: RenderResourceState::ComputeShaderRead,
        }],
        writes: vec![],
    });
    assert!(matches!(
        bad_read.compile(),
        Err(RenderGraphError::BarrierViolation { .. })
    ));

    let mut dup_write = RenderGraphBuilder::new();
    let buf = dup_write.add_resource("b", ResourceKind::Buffer, RenderResourceState::Undefined);
    dup_write.add_pass(RenderPassDecl {
        name: "dup".to_owned(),
        reads: vec![],
        writes: vec![
            ResourceAccess {
                resource: buf,
                state: RenderResourceState::ComputeShaderReadWrite,
            },
            ResourceAccess {
                resource: buf,
                state: RenderResourceState::ComputeShaderReadWrite,
            },
        ],
    });
    assert!(matches!(
        dup_write.compile(),
        Err(RenderGraphError::DuplicateWriteInPass { .. })
    ));
}

#[test]
fn slang_dual_track_compiles_msl_and_wgsl_with_imaterial_fetch() {
    let slang_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/pbr_basic.slang");
    let pair = SlangCompiler::compile_pbr_dual_track_with_fallback(&slang_path)
        .expect("compile shaders/pbr_basic.slang dual-track");
    assert!(pair.msl_source.contains("[[vertex]]"));
    assert!(pair.msl_source.contains("[[fragment]]"));
    assert!(pair.msl_source.contains("DesktopBindlessMaterialFetch"));
    assert!(pair.wgsl_source.contains("@vertex"));
    assert!(pair.wgsl_source.contains("@fragment"));
    assert!(pair.wgsl_source.contains("WebGpuAtlasMaterialFetch"));
    if matches!(pair.compiler_origin, ShaderCompilerOrigin::SlangCli { .. }) {
        assert!(
            pair.compile_duration_ms < 10_000,
            "unexpectedly slow slangc compile: {}ms",
            pair.compile_duration_ms
        );
    }
}

#[test]
fn slang_compute_tri_track_compiles_rayquery_gi_to_metal_wgsl_and_spirv() {
    let slang_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/rayquery_gi.slang");
    let tri = SlangCompiler::compile_compute_tri_track(&slang_path)
        .expect("compile shaders/rayquery_gi.slang tri-track");
    assert_eq!(tri.entry_point, "cs_restir_gi");
    assert!(tri.msl_source.contains("[[kernel]]"));
    assert!(tri.msl_source.contains("cs_restir_gi"));
    assert!(tri.wgsl_source.contains("@compute"));
    assert!(tri.wgsl_source.contains("cs_restir_gi"));
    assert_eq!(tri.spirv_magic(), Some(SPIRV_MAGIC));
    assert!(tri.spirv_word_count() > 256);
}

#[test]
fn spirv_validator_rejects_invalid_magic_and_short_buffers() {
    assert!(matches!(
        validate_spirv_binary(&[0u8; 8]),
        Err(ShaderCompileError::InvalidSpirvBinary { .. })
    ));
    let mut bad = vec![0u8; 24];
    bad[0..4].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
    assert!(matches!(
        validate_spirv_binary(&bad),
        Err(ShaderCompileError::InvalidSpirvMagic { found: 0xDEAD_BEEF })
    ));
}

#[test]
fn meshlet_builder_enforces_64v_124t_lock_border_and_determinism() {
    let (verts, indices) = generate_subdivided_grid_mesh(16, 16, 0.5);
    let res1 = build_meshlets(&verts, &indices).expect("build meshlets run 1");
    let res2 = build_meshlets(&verts, &indices).expect("build meshlets run 2");

    assert_eq!(res1.meshlet_blake3, res2.meshlet_blake3);
    assert_eq!(res1.total_triangles, 512);
    assert!(
        res1.meshlets.len() >= 5,
        "expected >=5 meshlets, got {}",
        res1.meshlets.len()
    );
    assert!(
        !res1.locked_border_vertices.is_empty(),
        "multi-meshlet grid must have LockBorder seam vertices"
    );

    let mut covered_tris = 0_u32;
    for m in &res1.meshlets {
        assert!(m.vertex_indices.len() <= MAX_MESHLET_VERTICES);
        assert!(m.triangle_count as usize <= MAX_MESHLET_TRIANGLES);
        assert_eq!(m.local_indices.len(), (m.triangle_count * 3) as usize);
        for &li in &m.local_indices {
            assert!((li as usize) < m.vertex_indices.len());
        }
        assert!(m.bounding_sphere.radius > 0.0);
        assert!((m.normal_cone.axis[1] - 1.0).abs() < 1e-4);
        assert!(m.normal_cone.cutoff < 1e-3);
        assert!(m.locked_border_vertex_count() > 0);
        covered_tris += m.triangle_count;
    }
    assert_eq!(covered_tris, 512);
}

#[test]
fn compute_indirect_culler_filters_frustum_and_backfacing_cones() {
    let (verts, indices) = generate_subdivided_grid_mesh(12, 12, 0.5);
    let built = build_meshlets(&verts, &indices).expect("build grid meshlets");

    let cam_above = Vec3::new(3.0, 8.0, 5.0);
    let view_above = look_at_rh_deterministic(cam_above, Vec3::new(3.0, 0.0, -3.0), Vec3::Y);
    let proj = perspective_rh_zero_to_one(0.9, 16.0 / 9.0, 0.1, 100.0);
    let vis_above =
        cull_meshlets_compute_indirect(&built.meshlets, proj * view_above, cam_above, true);
    assert_eq!(vis_above.visible_count, built.meshlets.len() as u32);
    assert_eq!(vis_above.backface_culled_count, 0);
    assert_eq!(vis_above.draw_indirect_commands.len(), built.meshlets.len());

    let cam_below = Vec3::new(3.0, -10.0, 5.0);
    let view_below = look_at_rh_deterministic(cam_below, Vec3::new(3.0, 0.0, -3.0), Vec3::Y);
    let vis_below =
        cull_meshlets_compute_indirect(&built.meshlets, proj * view_below, cam_below, true);
    assert_eq!(vis_below.visible_count, 0);
    assert_eq!(vis_below.backface_culled_count, built.meshlets.len() as u32);

    let view_away = look_at_rh_deterministic(cam_above, Vec3::new(3.0, 8.0, 30.0), Vec3::Y);
    let vis_away =
        cull_meshlets_compute_indirect(&built.meshlets, proj * view_away, cam_above, false);
    assert_eq!(vis_away.visible_count, 0);
    assert_eq!(vis_away.frustum_culled_count, built.meshlets.len() as u32);
}

#[test]
fn cluster_blas_pool_streams_30m_near_field_and_far_proxy_with_residency_set() {
    let mut pool = ClusterBlasPool::new(8);
    let cam = WorldPos::ZERO;
    let candidates = vec![
        ClusterBlasCandidate {
            entity_id: 10,
            world_pos: WorldPos::from_meters_i64(0, 0, -12).unwrap(),
            aabb_min_m: [-1.0, 0.0, -1.0],
            aabb_max_m: [1.0, 3.0, 1.0],
            meshlet_count: 4,
            vertex_count: 64,
            triangle_count: 124,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        },
        ClusterBlasCandidate {
            entity_id: 20,
            world_pos: WorldPos::from_meters_i64(0, 0, -29).unwrap(),
            aabb_min_m: [-2.0, 0.0, -2.0],
            aabb_max_m: [2.0, 4.0, 2.0],
            meshlet_count: 3,
            vertex_count: 48,
            triangle_count: 96,
            visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
        },
        ClusterBlasCandidate {
            entity_id: 30,
            world_pos: WorldPos::from_meters_i64(0, 0, -45).unwrap(),
            aabb_min_m: [-3.0, 0.0, -3.0],
            aabb_max_m: [3.0, 6.0, 3.0],
            meshlet_count: 6,
            vertex_count: 64,
            triangle_count: 124,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        },
    ];

    let r1 = pool.stream_update(cam, &candidates, Tick(1));
    assert_eq!(r1.near_cluster_entities, 2);
    assert_eq!(r1.far_proxy_entities, 1);
    assert_eq!(r1.total_clas_clusters, 7);
    assert_eq!(r1.residency_commit_generation, 1);
    assert!(pool.near_slots().contains_key(&10));
    assert!(pool.near_slots().contains_key(&20));
    assert!(pool.far_proxies().contains_key(&30));
    assert_eq!(pool.residency_set().allocation_count(), 3);
    assert_eq!(pool.active_clas_descriptors().len(), 7);

    let r2 = pool.stream_update(
        WorldPos::from_meters_i64(0, 0, -40).unwrap(),
        &candidates,
        Tick(2),
    );
    assert_eq!(r2.near_cluster_entities, 3);
    assert_eq!(r2.far_proxy_entities, 0);
    assert!(pool.near_slots().contains_key(&30));
    assert!(r2.residency_commit_generation > r1.residency_commit_generation);
}

#[test]
fn astc_svt_ring_pool_enforces_hard_vram_cap_with_deterministic_eviction() {
    let page_bytes = AstcBlockFormat::Astc4x4.page_bytes(128);
    assert_eq!(page_bytes, 16_384);

    let cap = page_bytes * 4;
    let mut pool = AstcSvtRingPool::new(cap);

    for i in 0..10_u16 {
        let key = SvtPageKey {
            texture_id: 1,
            mip_level: 0,
            tile_x: i,
            tile_y: 0,
        };
        let handle = pool
            .request_page(key, AstcBlockFormat::Astc4x4, 128, Tick(u64::from(i + 1)))
            .expect("stream page within cap");
        assert_eq!(handle.byte_size, page_bytes);
        assert!(
            pool.used_bytes() <= pool.max_vram_bytes(),
            "VRAM cap violated: {} > {}",
            pool.used_bytes(),
            pool.max_vram_bytes()
        );
    }

    assert_eq!(pool.used_bytes(), cap);
    assert_eq!(pool.resident_page_count(), 4);
    let (hits, misses, evictions) = pool.stats();
    assert_eq!(hits, 0);
    assert_eq!(misses, 10);
    assert_eq!(evictions, 6);

    assert!(!pool.is_resident(SvtPageKey {
        texture_id: 1,
        mip_level: 0,
        tile_x: 0,
        tile_y: 0
    }));
    assert!(pool.is_resident(SvtPageKey {
        texture_id: 1,
        mip_level: 0,
        tile_x: 9,
        tile_y: 0
    }));

    let mut tiny = AstcSvtRingPool::new(1024);
    let err = tiny.request_page(
        SvtPageKey {
            texture_id: 2,
            mip_level: 0,
            tile_x: 0,
            tile_y: 0,
        },
        AstcBlockFormat::Astc4x4,
        128,
        Tick(1),
    );
    assert!(matches!(err, Err(RhiError::BudgetExceeded { .. })));
}

fn build_enclosed_room_solver(roof_mask: Option<GeometryVisibilityMask>) -> RayQueryGiSolver {
    let mut solver = RayQueryGiSolver {
        sun_dir: det_normalize3(Vec3::new(0.15, 0.98, 0.10)),
        sun_color: Vec3::new(1.0, 0.96, 0.90),
        sun_intensity: 6.0,
        sky_ambient: 0.0,
        gi_bounce_scale: 0.5,
        ..Default::default()
    };

    solver.boxes.push(GiBoxPrimitive {
        id: "room_floor".to_owned(),
        min: [-4.0, -0.2, -4.0],
        max: [4.0, 0.0, 4.0],
        albedo: [0.65, 0.60, 0.55],
        emissive: [0.0, 0.0, 0.0],
        roughness: 0.85,
        visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
    });
    solver.boxes.push(GiBoxPrimitive {
        id: "wall_north".to_owned(),
        min: [-4.2, 0.0, -4.2],
        max: [4.2, 4.0, -3.8],
        albedo: [0.50, 0.48, 0.45],
        emissive: [0.0, 0.0, 0.0],
        roughness: 0.9,
        visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
    });
    solver.boxes.push(GiBoxPrimitive {
        id: "wall_south".to_owned(),
        min: [-4.2, 0.0, 3.8],
        max: [4.2, 4.0, 4.2],
        albedo: [0.50, 0.48, 0.45],
        emissive: [0.0, 0.0, 0.0],
        roughness: 0.9,
        visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
    });
    solver.boxes.push(GiBoxPrimitive {
        id: "wall_west".to_owned(),
        min: [-4.2, 0.0, -4.2],
        max: [-3.8, 4.0, 4.2],
        albedo: [0.50, 0.48, 0.45],
        emissive: [0.0, 0.0, 0.0],
        roughness: 0.9,
        visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
    });
    solver.boxes.push(GiBoxPrimitive {
        id: "wall_east".to_owned(),
        min: [3.8, 0.0, -4.2],
        max: [4.2, 4.0, 4.2],
        albedo: [0.50, 0.48, 0.45],
        emissive: [0.0, 0.0, 0.0],
        roughness: 0.9,
        visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
    });

    if let Some(mask) = roof_mask {
        solver.boxes.push(GiBoxPrimitive {
            id: "room_roof_cutaway".to_owned(),
            min: [-4.2, 4.0, -4.2],
            max: [4.2, 4.3, 4.2],
            albedo: [0.32, 0.28, 0.25],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.85,
            visibility_mask: mask,
        });
    }
    solver
}

#[test]
fn roof_cutaway_proves_primary_visibility_passthrough_and_zero_direct_sun_light_leak() {
    let cutaway_solver =
        build_enclosed_room_solver(Some(GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK));
    let cam_pos = Vec3::new(0.0, 12.0, 0.01);
    let cam_dir = det_normalize3(Vec3::ZERO - cam_pos);

    let primary_hit = cutaway_solver
        .trace_ray(
            cam_pos,
            cam_dir,
            0.01,
            100.0,
            GeometryVisibilityMask::PRIMARY_VISIBLE,
        )
        .expect("primary ray hits interior floor through cutaway roof");
    assert_eq!(primary_hit.primitive_id, "room_floor");
    assert!(primary_hit.position.y.abs() < 1e-3);

    let cutaway_gi = cutaway_solver.evaluate_surface_point(
        primary_hit.position,
        primary_hit.normal,
        Vec3::new(0.65, 0.60, 0.55),
        0.85,
        42,
    );
    assert!(cutaway_gi.sun_occluded);
    assert_eq!(
        cutaway_gi.sun_occluder_id.as_deref(),
        Some("room_roof_cutaway")
    );
    let cutaway_sun_luma = luma_rgb(cutaway_gi.direct_sun);
    assert_eq!(
        cutaway_sun_luma, 0.0,
        "cutaway roof MUST yield 0.0 direct sun light-leak, got {cutaway_sun_luma}"
    );

    let open_roof_solver = build_enclosed_room_solver(None);
    let open_gi = open_roof_solver.evaluate_surface_point(
        primary_hit.position,
        primary_hit.normal,
        Vec3::new(0.65, 0.60, 0.55),
        0.85,
        42,
    );
    assert!(!open_gi.sun_occluded);
    let open_sun_luma = luma_rgb(open_gi.direct_sun);
    assert!(
        open_sun_luma > 0.5,
        "open roof must illuminate floor with >0.5 direct sun radiance, got {open_sun_luma}"
    );

    let primary_only_roof_solver =
        build_enclosed_room_solver(Some(GeometryVisibilityMask::PRIMARY_VISIBLE));
    let leaked_gi = primary_only_roof_solver.evaluate_surface_point(
        primary_hit.position,
        primary_hit.normal,
        Vec3::new(0.65, 0.60, 0.55),
        0.85,
        42,
    );
    assert!(!leaked_gi.sun_occluded);
    let leaked_sun_luma = luma_rgb(leaked_gi.direct_sun);
    assert!(leaked_sun_luma > 0.5);

    let view = look_at_rh_deterministic(cam_pos, Vec3::ZERO, Vec3::NEG_Z);
    let proj = perspective_rh_zero_to_one(0.7, 1.0, 0.1, 100.0);
    let vp = proj * view;
    let frame = cutaway_solver.render_bridge_frame(16, 16, vp, vp, cam_pos, Tick(1));
    frame
        .validate_contract()
        .expect("valid 6-buffer temporal bridge");
    let center_idx = 8 * 16 + 8;
    assert_eq!(frame.direct_sun_visibility[center_idx], 0.0);
    assert!(frame.linear_view_depth[center_idx] > 11.5);
}

#[test]
fn spatial_hash_sh_l2_roundtrip_and_nrc_64mb_validator() {
    let mut sh = WorldSpaceSpatialHashSh::new(2.0, 1024);
    sh.accumulate_sample(
        Vec3::new(1.0, 0.5, -1.0),
        Vec3::Y,
        Vec3::new(0.8, 0.6, 0.4),
        1.0,
    );
    sh.accumulate_sample(
        Vec3::new(1.2, 0.6, -1.1),
        Vec3::X,
        Vec3::new(0.3, 0.4, 0.5),
        1.0,
    );
    sh.finalize_monte_carlo_probes();

    let irr_up = sh.evaluate_irradiance(Vec3::new(1.0, 0.5, -1.0), Vec3::Y);
    assert!(luma_rgb(irr_up) > 0.1);

    let bin = sh.encode_probes_binary();
    let decoded = WorldSpaceSpatialHashSh::decode_probes_binary(&bin).expect("decode SH probes");
    assert_eq!(decoded, sh);

    let nrc_ok = NeuralRadianceCacheConfig::tier_s_default();
    let bytes = nrc_ok.validate().expect("Tier-S default NRC valid");
    assert!(bytes <= NRC_MAX_VRAM_BYTES);

    let mut nrc_bad = nrc_ok;
    nrc_bad.entries_per_level = 1 << 21;
    assert!(matches!(
        nrc_bad.validate(),
        Err(RhiError::BudgetExceeded { .. })
    ));

    MetalFxUnifiedDenoiser::new(1280, 720, 2560, 1440)
        .validate()
        .expect("MetalFX valid");
    StreamlineDlss4Rr::new(1280, 720, 2560, 1440)
        .validate()
        .expect("DLSS 4 RR valid");
    NrdReblurFsr4::new(1280, 720, 2560, 1440)
        .validate()
        .expect("NRD ReBLUR + FSR 4 valid");
}

#[test]
fn vulkan14_compiles_both_pbr_and_rayquery_slang_to_valid_spirv_magic() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pbr_path = root.join("shaders/pbr_basic.slang");
    let gi_path = root.join("shaders/rayquery_gi.slang");

    let mut vk_dlss = Vulkan14BackendDescriptor::new(VulkanDenoiserTrack::StreamlineDlss4RrMfg(
        StreamlineDlss4Rr::new(1920, 1080, 3840, 2160),
    ))
    .expect("init Vulkan 1.4 DLSS 4 RR + MFG descriptor");

    if SlangCompiler::discover().is_some() {
        let pbr_spv = SlangCompiler::compile_spirv(&pbr_path, &["vs_main", "fs_main"])
            .expect("compile shaders/pbr_basic.slang to SPIR-V");
        let gi_spv = SlangCompiler::compile_spirv(&gi_path, &["cs_restir_gi"])
            .expect("compile shaders/rayquery_gi.slang to SPIR-V");

        let pbr_magic = u32::from_le_bytes(pbr_spv[0..4].try_into().unwrap());
        let gi_magic = u32::from_le_bytes(gi_spv[0..4].try_into().unwrap());
        assert_eq!(pbr_magic, SPIRV_MAGIC);
        assert_eq!(gi_magic, SPIRV_MAGIC);

        let pbr_rec = vk_dlss
            .register_spirv_module("pbr_basic", &["vs_main", "fs_main"], &pbr_spv)
            .expect("register pbr_basic SPIR-V")
            .clone();
        let gi_rec = vk_dlss
            .register_spirv_module("rayquery_gi", &["cs_restir_gi"], &gi_spv)
            .expect("register rayquery_gi SPIR-V")
            .clone();

        assert_eq!(pbr_rec.magic, 0x0723_0203);
        assert_eq!(gi_rec.magic, 0x0723_0203);
        assert!(pbr_rec.word_count > 100);
        assert!(gi_rec.word_count > 256);
    } else {
        let tri = SlangCompiler::compile_compute_tri_track(&gi_path)
            .expect("load verified embedded rayquery_gi SPIR-V fallback");
        let vk_rt = SlangCompiler::compile_vulkan_hw_rt_with_fallback(
            &root.join("shaders/vulkan_hw_raytrace.slang"),
        )
        .expect("load verified embedded vulkan_hw_raytrace SPIR-V fallback");

        let gi_magic = u32::from_le_bytes(tri.spirv_bytes[0..4].try_into().unwrap());
        let rt_magic = u32::from_le_bytes(vk_rt.raytrace_spv[0..4].try_into().unwrap());
        assert_eq!(gi_magic, SPIRV_MAGIC);
        assert_eq!(rt_magic, SPIRV_MAGIC);

        let gi_rec = vk_dlss
            .register_spirv_module("rayquery_gi", &["cs_restir_gi"], &tri.spirv_bytes)
            .expect("register embedded rayquery_gi SPIR-V")
            .clone();
        let rt_rec = vk_dlss
            .register_spirv_module(
                "vulkan_hw_raytrace",
                &["cs_hw_raytrace"],
                &vk_rt.raytrace_spv,
            )
            .expect("register embedded vulkan_hw_raytrace SPIR-V")
            .clone();

        assert_eq!(gi_rec.magic, 0x0723_0203);
        assert_eq!(rt_rec.magic, 0x0723_0203);
        assert!(gi_rec.word_count > 256);
        assert!(rt_rec.word_count > 256);
    }

    let mut vk_fsr = Vulkan14BackendDescriptor::new(VulkanDenoiserTrack::NrdReblurFsr4(
        NrdReblurFsr4::new(1920, 1080, 3840, 2160),
    ))
    .expect("init Vulkan 1.4 NRD ReBLUR + FSR 4 descriptor");
    let tex_h = vk_fsr.bindless_heap.allocate_texture(1).expect("alloc tex");
    let smp_h = vk_fsr
        .bindless_heap
        .static_sampler(0)
        .expect("static sampler 0");
    assert_eq!(tex_h.heap_index, 0);
    assert_eq!(smp_h.kind_tag, BindlessDescriptorKind::StaticSampler as u16);
    assert!(vk_fsr.bindless_heap.resource_heap_bytes() > 0);
}

#[test]
fn vulkan14_global_barrier_recorder_compiles_render_graph_and_clas_batch() {
    let mut rg = RenderGraphBuilder::new();
    let indirect_buf = rg.add_resource(
        "meshlet_indirect",
        ResourceKind::Buffer,
        RenderResourceState::Undefined,
    );
    let radiance_rt = rg.add_resource(
        "noisy_radiance",
        ResourceKind::ColorTexture2D {
            width: 1280,
            height: 720,
        },
        RenderResourceState::Undefined,
    );
    rg.add_pass(RenderPassDecl {
        name: "meshlet_cull_compute".to_owned(),
        reads: vec![],
        writes: vec![ResourceAccess {
            resource: indirect_buf,
            state: RenderResourceState::ComputeShaderReadWrite,
        }],
    });
    rg.add_pass(RenderPassDecl {
        name: "visbuffer_and_rayquery_gi".to_owned(),
        reads: vec![ResourceAccess {
            resource: indirect_buf,
            state: RenderResourceState::IndirectArgumentRead,
        }],
        writes: vec![ResourceAccess {
            resource: radiance_rt,
            state: RenderResourceState::ComputeShaderReadWrite,
        }],
    });
    rg.add_pass(RenderPassDecl {
        name: "temporal_present".to_owned(),
        reads: vec![ResourceAccess {
            resource: radiance_rt,
            state: RenderResourceState::PresentSrc,
        }],
        writes: vec![],
    });
    let compiled = rg.compile().expect("compile multi-pass RenderGraph");

    let mut pool = ClusterBlasPool::new(4);
    pool.stream_update(
        WorldPos::ZERO,
        &[ClusterBlasCandidate {
            entity_id: 7,
            world_pos: WorldPos::from_meters_i64(0, 0, -10).unwrap(),
            aabb_min_m: [-1.0, 0.0, -1.0],
            aabb_max_m: [1.0, 3.0, 1.0],
            meshlet_count: 3,
            vertex_count: 64,
            triangle_count: 124,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        }],
        Tick(1),
    );
    let clas_batch = ClasBuildBatch::from_descriptors(
        ClasBuildMode::ImplicitDestinations,
        pool.active_clas_descriptors(),
    );
    assert_eq!(clas_batch.clusters.len(), 3);
    assert!(clas_batch.total_clas_bytes > 0);

    let mut rec = VulkanGlobalBarrierRecorder::new();
    rec.record_clas_build(clas_batch);
    let batches = rec
        .record_render_graph(&compiled)
        .expect("record RenderGraph into Vulkan 1.4 barriers");
    rec.record_compute_dispatch("rayquery_gi", 160, 90, 1);
    let stream = rec.finish();

    let b1 = batches[1].barrier.expect("pass 1 barrier active");
    assert!(b1
        .src_stage_mask
        .contains(VkPipelineStageFlags2::COMPUTE_SHADER));
    assert!(b1.src_access_mask.contains(VkAccessFlags2::SHADER_WRITE));
    assert!(b1
        .dst_stage_mask
        .contains(VkPipelineStageFlags2::DRAW_INDIRECT));
    assert!(b1
        .dst_access_mask
        .contains(VkAccessFlags2::INDIRECT_COMMAND_READ));

    let b2 = batches[2].barrier.expect("pass 2 barrier active");
    assert!(b2
        .dst_stage_mask
        .contains(VkPipelineStageFlags2::BOTTOM_OF_PIPE));
    assert!(b2.dst_access_mask.contains(VkAccessFlags2::MEMORY_READ));

    assert_eq!(stream.total_clas_clusters, 3);
    assert_eq!(stream.compute_dispatch_count, 1);
    assert!(stream.active_barrier_count >= 2);
}

#[test]
fn distill_qinghe_scene_to_webgpu_bundle_is_deterministic_and_under_25mb() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let scene_dir = root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");
    let lockfile =
        nomos_world_ir::resolve_scene_directory(&scene_dir).expect("resolve Qinghe scene");

    let pid = std::process::id();
    let base_tmp = env::temp_dir().join(format!("nomos_distill_test_{pid}"));
    let out_a = base_tmp.join("run_a");
    let out_b = base_tmp.join("run_b");
    let dummy_wasm = base_tmp.join("qinghe_guest.wasm");
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(&base_tmp).expect("create temp root");
    fs::write(&dummy_wasm, [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00])
        .expect("write dummy wasm");

    let cfg = WebGpuDistillConfig::default();
    let rep_a = distill_scene_to_webgpu_bundle(&lockfile, &out_a, Some(&dummy_wasm), &cfg)
        .expect("distill run A");
    let rep_b = distill_scene_to_webgpu_bundle(&lockfile, &out_b, Some(&dummy_wasm), &cfg)
        .expect("distill run B");

    assert_eq!(rep_a.bundle_blake3, rep_b.bundle_blake3);
    assert_eq!(rep_a.total_bytes, rep_b.total_bytes);
    assert!(rep_a.total_bytes <= WEBGPU_MAX_BUNDLE_BYTES);
    assert!(rep_a.meshlet_count >= 1);
    assert!(rep_a.probe_count >= 4);
    assert!(rep_a.wasm_guest_included);

    for required in [
        "probes.sh.bin",
        "meshlets.bin",
        "atlas.ktx2",
        "scene.resolved.ron",
        "scene.json",
        "pbr_basic.wgsl",
        "nomos_webgpu.js",
        "manifest.json",
        "index.html",
        "qinghe_guest.wasm",
    ] {
        let entry = rep_a
            .files
            .get(required)
            .unwrap_or_else(|| panic!("missing bundle entry {required}"));
        assert!(entry.byte_size > 0, "empty bundle entry {required}");
        assert!(
            out_a.join(required).is_file(),
            "missing file on disk {required}"
        );
    }

    let scene_json = fs::read_to_string(out_a.join("scene.json")).expect("read scene.json");
    assert!(scene_json.contains(&format!("\"scene_id\": \"{}\"", lockfile.scene_id)));
    assert!(scene_json.contains("\"watchtower_east\"") && scene_json.contains("\"cutaway_layer\": 1"));
    let wgsl = fs::read_to_string(out_a.join("pbr_basic.wgsl")).expect("read pbr_basic.wgsl");
    assert!(wgsl.contains("fn vs_main") && wgsl.contains("WebGpuAtlasMaterialFetch"));
    let js = fs::read_to_string(out_a.join("nomos_webgpu.js")).expect("read nomos_webgpu.js");
    assert!(js.contains("__NOMOS_WEB__") && js.contains("getPreferredCanvasFormat"));

    let ktx2 = fs::read(out_a.join("atlas.ktx2")).expect("read atlas.ktx2");
    assert!(ktx2.len() >= 104);
    assert_eq!(&ktx2[0..12], &KTX2_IDENTIFIER);

    let sh_bytes = fs::read(out_a.join("probes.sh.bin")).expect("read probes.sh.bin");
    let decoded_sh =
        WorldSpaceSpatialHashSh::decode_probes_binary(&sh_bytes).expect("decode probes.sh.bin");
    assert_eq!(decoded_sh.probe_count() as u32, rep_a.probe_count);

    let ml_bytes = fs::read(out_a.join("meshlets.bin")).expect("read meshlets.bin");
    assert_eq!(&ml_bytes[0..8], MESHLETS_BIN_MAGIC);

    let tiny_cfg = WebGpuDistillConfig {
        max_bundle_bytes: 512,
        ..Default::default()
    };
    let err = distill_scene_to_webgpu_bundle(&lockfile, &base_tmp.join("tiny"), None, &tiny_cfg);
    assert!(matches!(err, Err(RhiError::BudgetExceeded { .. })));

    let _ = fs::remove_dir_all(&base_tmp);
}

#[test]
fn horizon_2dgs_rejects_near_field_under_100m_and_missing_proxy() {
    let mut near_splat = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    near_splat.min_splat_distance_m = 99.5;
    assert!(matches!(near_splat.validate(), Err(RhiError::Validation(_))));

    let mut near_proxy = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    near_proxy.proxy_mesh.min_distance_m = 45.0;
    assert!(matches!(near_proxy.validate(), Err(RhiError::Validation(_))));

    let mut empty_proxy = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    empty_proxy.proxy_mesh.triangle_count = 0;
    assert!(matches!(empty_proxy.validate(), Err(RhiError::Validation(_))));

    let mut over_budget = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    over_budget.vram_budget_bytes = 1024;
    assert!(matches!(
        over_budget.validate(),
        Err(RhiError::BudgetExceeded { .. })
    ));
}

#[test]
fn horizon_2dgs_validates_skyline_relighting_and_deterministic_blake3() {
    let spec = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    let rep_a = spec.validate().expect("valid >=100m skyline");
    let rep_b = spec.validate().expect("deterministic repeat");
    assert_eq!(rep_a.descriptor_blake3, rep_b.descriptor_blake3);
    assert!(rep_a.min_splat_distance_m >= MIN_HORIZON_DISTANCE_M);
    assert!(rep_a.estimated_vram_bytes <= rep_a.vram_limit_bytes);

    let noon = spec.evaluate_relight_irradiance(
        Vec3::Y,
        Vec3::new(0.2, 0.95, 0.2),
        Vec3::new(1.0, 0.95, 0.88),
    );
    let backlit = spec.evaluate_relight_irradiance(
        Vec3::NEG_Y,
        Vec3::new(0.2, 0.95, 0.2),
        Vec3::new(1.0, 0.95, 0.88),
    );
    assert!(noon.x.is_finite() && noon.x > backlit.x && noon.y > backlit.y);
}

#[test]
fn ntc_plugin_enforces_tier_s_gating_and_zero_mb_on_8gb_webgpu_mobile() {
    let ntc = NeuralTextureCompressionPlugin::tier_s_opt_in_default();
    for tier in [RhiVramTier::Pc16GbPlusDgpu, RhiVramTier::Mac24GbPlusUma] {
        let state = ntc.validate_for_tier(tier).expect("Tier-S admits NTC");
        assert!(state.active && !state.fallback_standard_bc7_astc);
        assert!(state.allocated_vram_bytes > 0 && state.allocated_vram_bytes <= ntc.vram_budget_bytes);
    }
    for blocked in [
        RhiVramTier::Pc8GbDgpu,
        RhiVramTier::WebGpuBrowser,
        RhiVramTier::MobileDevice,
        RhiVramTier::Pc12GbDgpu,
        RhiVramTier::Mac16GbUma,
    ] {
        assert!(matches!(
            ntc.validate_for_tier(blocked),
            Err(RhiError::BudgetExceeded { limit_bytes: 0, .. })
        ));
        let resolved = ntc.resolve_non_blocking(blocked);
        assert!(
            !resolved.active
                && resolved.allocated_vram_bytes == 0
                && resolved.fallback_standard_bc7_astc
        );
    }
    let off = NeuralTextureCompressionPlugin::disabled()
        .validate_for_tier(RhiVramTier::Pc8GbDgpu)
        .expect("disabled NTC allowed on 8GB");
    assert!(!off.active && off.allocated_vram_bytes == 0);
}

#[cfg(not(target_arch = "wasm32"))]
fn load_qinghe() -> (CompiledShaderPair, nomos_world_ir::ResolvedSceneLockfile) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let shaders =
        SlangCompiler::compile_pbr_dual_track_with_fallback(&root.join("shaders/pbr_basic.slang"))
            .expect("shaders");
    let lockfile = nomos_world_ir::resolve_scene_directory(
        &root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay"),
    )
    .expect("qinghe");
    (shaders, lockfile)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn offscreen_surface_pipeline_composites_3d_scene_and_alpha_hud() {
    let (shaders, lockfile) = load_qinghe();
    let (w, h) = (320_u32, 180_u32);
    let cam = SceneCameraView::default();
    let mut snap =
        SceneRenderSnapshot::from_resolved_scene_with_camera(&lockfile, cam, w, h, false, None);
    let banner_tf = WorldPos::from_meters_i64(4, 3, -6)
        .expect("pos")
        .camera_relative_transform_f32(cam.origin, 0, 0)
        * Mat4::from_scale(Vec3::splat(1.8));
    snap.append_custom_mesh(
        &unit_cube_vertices(),
        DrawUniforms {
            model: banner_tf.to_cols_array_2d(),
            base_color: [0.15, 0.85, 1.25, 1.0],
            metallic_roughness_mat_id: [0.1, 0.35, 0.0, 10.0],
        },
    );

    let mut backend = WindowSurfaceBackend::new_offscreen(w, h).expect("offscreen");
    assert_eq!(backend.size(), (w, h));
    assert!(!backend.adapter_name().is_empty());
    let base = backend
        .render_offscreen_with_hud(&shaders, &snap, None)
        .expect("3D");
    assert!(base.non_background_pixels > 5_000);

    let mut hud = vec![0_u8; (w * h * 4) as usize];
    for y in 0..32_u32 {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            hud[i..i + 4].copy_from_slice(&[240, 180, 40, 160]);
        }
    }
    let with_hud = backend
        .render_offscreen_with_hud(&shaders, &snap, Some((&hud, w, h)))
        .expect("3D+HUD");
    assert!(with_hud.non_background_pixels > base.non_background_pixels);
    assert_ne!(base.pixel_blake3, with_hud.pixel_blake3);
    assert!(base.mean_abs_rgb_diff(&with_hud) > 0.02);
    let top_i = ((8 * w + 16) * 4) as usize;
    assert!(with_hud.rgba8[top_i] > base.rgba8[top_i].saturating_add(100));
    let bot_i = (((h - 8) * w + 16) * 4) as usize;
    assert_eq!(&with_hud.rgba8[bot_i..bot_i + 3], &base.rgba8[bot_i..bot_i + 3]);

    let wgpu_f = WgpuBackend::new_headless()
        .expect("wgpu")
        .render_scene(&shaders, &snap)
        .expect("wgpu render");
    assert!(base.mean_abs_rgb_diff(&wgpu_f) < (1.0 / 255.0));
    #[cfg(target_os = "macos")]
    {
        let metal_f = MetalBackend::new_headless()
            .expect("metal")
            .render_scene(&shaders, &snap)
            .expect("metal render");
        assert!(base.mean_abs_rgb_diff(&metal_f) < (5.0 / 255.0));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn roof_cutaway_and_selection_highlight_change_rendered_pixels() {
    let (shaders, lockfile) = load_qinghe();
    let (w, h) = (320_u32, 180_u32);
    let cam = SceneCameraView::default();
    let mut backend = WindowSurfaceBackend::new_offscreen(w, h).expect("offscreen");
    let f_base = backend
        .render_offscreen_with_hud(
            &shaders,
            &SceneRenderSnapshot::from_resolved_scene_with_camera(
                &lockfile, cam, w, h, false, None,
            ),
            None,
        )
        .expect("base");
    let f_cut = backend
        .render_offscreen_with_hud(
            &shaders,
            &SceneRenderSnapshot::from_resolved_scene_with_camera(
                &lockfile, cam, w, h, true, None,
            ),
            None,
        )
        .expect("cutaway");
    let f_sel = backend
        .render_offscreen_with_hud(
            &shaders,
            &SceneRenderSnapshot::from_resolved_scene_with_camera(
                &lockfile,
                cam,
                w,
                h,
                false,
                Some("watchtower_east"),
            ),
            None,
        )
        .expect("selected");

    let changed_px = |a: &RenderedFrame, b: &RenderedFrame| -> usize {
        a.rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.rgba8.as_chunks::<4>().0.iter())
            .filter(|(p, q)| {
                p[0].abs_diff(q[0]) > 8 || p[1].abs_diff(q[1]) > 8 || p[2].abs_diff(q[2]) > 8
            })
            .count()
    };
    assert!(f_cut.non_background_pixels > 3_000 && f_sel.non_background_pixels > 5_000);
    assert_ne!(f_base.pixel_blake3, f_cut.pixel_blake3);
    assert_ne!(f_base.pixel_blake3, f_sel.pixel_blake3);
    assert!(f_base.mean_abs_rgb_diff(&f_cut) > 0.005 && changed_px(&f_base, &f_cut) > 400);
    assert!(f_base.mean_abs_rgb_diff(&f_sel) > 0.001 && changed_px(&f_base, &f_sel) > 250);
}
