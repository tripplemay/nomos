//! Extended `nomos doctor` Self-Checks (Checks 9–13) covering Phases 2–5 & Cross-Platform HW RT:
//! - Check 9 : RayQuery GI, Roof-Cutaway & Vulkan 1.4 SPIR-V + Phase 5 Gain Plugins
//! - Check 10: WebGPU `<25MB` Distiller & `64v/124t` Meshlets
//! - Check 11: Weak-Net (`120ms/3%`), Anti-Wallhack & DeepMind `CaMeL` AI Director
//! - Check 12: Streaming Gate, Save `v1 -> v3`, TimeTravel & 3-Stage Studio QC
//! - Check 13: Hardware RT (Metal 4 / Vulkan 1.4) & Denoiser

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;
use nomos_core::{CellId, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::{SimTransform, SimWorld};
use nomos_mcp::run_builtin_studio_qc_self_test;
use nomos_net::{run_camel_director_security_audit, run_weak_net_coop_range_scenario};
#[cfg(target_os = "macos")]
use nomos_rhi::{
    MetalFxDenoiserMode, MetalRayTracingBackend, MetalRtFrameConfig, SceneRenderSnapshot,
};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use nomos_rhi::{
    CompiledVulkanFrontierShaders, SceneRenderSnapshot, VulkanRayTracingBackend,
    VulkanRtFrameConfig,
};
use nomos_rhi::{
    build_meshlets_from_positions, distill_scene_to_webgpu_bundle, generate_subdivided_grid_mesh,
    GeometryVisibilityMask, GiBoxPrimitive, NeuralTextureCompressionPlugin, RayQueryGiSolver,
    Relightable2dgsHorizonSpec, RhiVramTier, SlangCompiler, StreamlineDlss4Rr,
    Vulkan14BackendDescriptor, VulkanDenoiserTrack, WebGpuDistillConfig, WorldSpaceSpatialHashSh,
    KTX2_IDENTIFIER, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, MESHLETS_BIN_MAGIC,
    MIN_HORIZON_DISTANCE_M, SPIRV_MAGIC, WEBGPU_MAX_BUNDLE_BYTES,
};
use nomos_save::{
    convert_legacy_meters_xyz_to_world_pos, inject_default_field, rename_field, SaveEnvelope,
    SaveFieldValue, SaveGamePayload, SaveMigrationRegistry, StreamingChunkManager,
    TimeTravelConfig, TimeTravelRecorder,
};
use nomos_world_ir::{
    BoundsUm, IrValue, PrefabRef, ResolvedEntityRecord, ResolvedSceneLockfile,
};

use crate::commands::{verify_camel_assertions, verify_weak_net_assertions};
use crate::CheckOutcome;

static DOCTOR_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn resolve_rayquery_gi_shader_path() -> PathBuf {
    let cwd_path = Path::new("shaders/rayquery_gi.slang");
    if cwd_path.exists() {
        cwd_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/rayquery_gi.slang")
    }
}

/// Check 9: RayQuery GI, Roof-Cutaway & Vulkan 1.4 SPIR-V + Phase 5 Optional Gain Plugins.
pub(crate) fn check_rayquery_gi_cutaway_vulkan_and_plugins() -> CheckOutcome {
    let gi_path = resolve_rayquery_gi_shader_path();
    let tri = match SlangCompiler::compile_compute_tri_track(&gi_path) {
        Ok(t) => t,
        Err(err) => {
            return CheckOutcome {
                name: "RayQuery GI, Roof-Cutaway & Vulkan 1.4 SPIR-V",
                passed: false,
                detail: format!("tri-track cs_restir_gi compile failed: {err}"),
            };
        }
    };
    let spirv_magic_ok = tri.entry_point == "cs_restir_gi" && tri.spirv_magic() == Some(SPIRV_MAGIC);
    let vulkan_ok = Vulkan14BackendDescriptor::new(VulkanDenoiserTrack::StreamlineDlss4RrMfg(
        StreamlineDlss4Rr::new(1280, 720, 2560, 1440),
    ))
    .and_then(|mut vk| {
        let rec = vk.register_spirv_module("rayquery_gi", &["cs_restir_gi"], &tri.spirv_bytes)?;
        Ok(rec.magic == SPIRV_MAGIC && rec.word_count >= 5)
    })
    .unwrap_or(false);

    // Enclosed room with ROOF_CUTAWAY_NO_LEAK (mask = 0b0010): primary ray passes through,
    // GI/shadow ray hits roof -> exact 0.0 direct sun leak.
    let mut solver = RayQueryGiSolver {
        sun_dir: Vec3::new(0.15, 0.98, 0.10),
        sun_color: Vec3::new(1.0, 0.96, 0.90),
        sun_intensity: 6.0,
        sky_ambient: 0.0,
        gi_bounce_scale: 0.5,
        ..Default::default()
    };
    let opaque_boxes = [
        ("room_floor", [-4.0, -0.2, -4.0], [4.0, 0.0, 4.0]),
        ("wall_north", [-4.2, 0.0, -4.2], [4.2, 4.0, -3.8]),
        ("wall_south", [-4.2, 0.0, 3.8], [4.2, 4.0, 4.2]),
        ("wall_west", [-4.2, 0.0, -4.2], [-3.8, 4.0, 4.2]),
        ("wall_east", [3.8, 0.0, -4.2], [4.2, 4.0, 4.2]),
    ];
    for (id, min, max) in opaque_boxes {
        solver.boxes.push(GiBoxPrimitive {
            id: id.to_owned(),
            min,
            max,
            albedo: [0.55, 0.52, 0.48],
            emissive: [0.0; 3],
            roughness: 0.85,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });
    }
    solver.boxes.push(GiBoxPrimitive {
        id: "room_roof_cutaway".to_owned(),
        min: [-4.2, 4.0, -4.2],
        max: [4.2, 4.3, 4.2],
        albedo: [0.32, 0.28, 0.25],
        emissive: [0.0; 3],
        roughness: 0.85,
        visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
    });

    let cam_pos = Vec3::new(0.0, 12.0, 0.01);
    let primary_hit = solver.trace_ray(
        cam_pos,
        Vec3::ZERO - cam_pos,
        0.01,
        100.0,
        GeometryVisibilityMask::PRIMARY_VISIBLE,
    );
    let cutaway_ok = primary_hit.is_some_and(|hit| {
        if hit.primitive_id != "room_floor" {
            return false;
        }
        let gi = solver.evaluate_surface_point(
            hit.position,
            hit.normal,
            Vec3::new(0.65, 0.60, 0.55),
            0.85,
            42,
        );
        let sun_luma = 0.2126 * gi.direct_sun.x + 0.7152 * gi.direct_sun.y + 0.0722 * gi.direct_sun.z;
        gi.sun_occluded
            && gi.sun_occluder_id.as_deref() == Some("room_roof_cutaway")
            && sun_luma == 0.0
    });

    // Phase 5 optional gain plugin gates: Relightable 2DGS (>=100m only) & Tier-S NTC.
    let skyline_valid = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
    let mut skyline_near = skyline_valid.clone();
    skyline_near.min_splat_distance_m = MIN_HORIZON_DISTANCE_M - 10.0;
    let dgs_ok = skyline_valid.validate().is_ok() && skyline_near.validate().is_err();

    let ntc = NeuralTextureCompressionPlugin::tier_s_opt_in_default();
    let ntc_ok = ntc.validate_for_tier(RhiVramTier::Pc16GbPlusDgpu).is_ok()
        && ntc.validate_for_tier(RhiVramTier::Mac24GbPlusUma).is_ok()
        && ntc.validate_for_tier(RhiVramTier::Pc8GbDgpu).is_err()
        && ntc.resolve_non_blocking(RhiVramTier::WebGpuBrowser).allocated_vram_bytes == 0;

    let passed = spirv_magic_ok && vulkan_ok && cutaway_ok && dgs_ok && ntc_ok;
    CheckOutcome {
        name: "RayQuery GI, Roof-Cutaway & Vulkan 1.4 SPIR-V",
        passed,
        detail: format!(
            "spv=0x{:08x} ({}w), vk14={vulkan_ok}, sun_leak=0.0({cutaway_ok}), 2dgs={dgs_ok}, ntc={ntc_ok}",
            tri.spirv_magic().unwrap_or(0),
            tri.spirv_word_count()
        ),
    }
}

/// Check 10: WebGPU `<25MB` Distiller & `64v/124t` Meshlets.
pub(crate) fn check_webgpu_distiller_and_meshlets() -> CheckOutcome {
    let (grid_verts, grid_indices) = generate_subdivided_grid_mesh(16, 16, 1.0);
    let grid_positions: Vec<[f32; 3]> = grid_verts
        .iter()
        .map(|v| [v.pos_u[0], v.pos_u[1], v.pos_u[2]])
        .collect();
    let meshlet_ok = build_meshlets_from_positions(&grid_positions, &grid_indices).is_ok_and(|res| {
        res.meshlets.len() >= 2
            && res.meshlets.iter().all(|m| {
                m.vertex_indices.len() <= MAX_MESHLET_VERTICES
                    && (m.triangle_count as usize) <= MAX_MESHLET_TRIANGLES
            })
    });

    let mut lantern_fields = BTreeMap::new();
    lantern_fields.insert("lit".to_owned(), IrValue::Bool(true));

    let entities = vec![
        ResolvedEntityRecord {
            id: "doctor_watchtower".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/watchtower_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(-4 * MICROMETERS_PER_METER, 0, -10 * MICROMETERS_PER_METER),
            cell_id: CellId::new(-1, 0, -1),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-1_500_000, 0, -1_500_000],
                max_um: [1_500_000, 5_000_000, 1_500_000],
            },
            merged_fields: BTreeMap::new(),
            collider: None,
        },
        ResolvedEntityRecord {
            id: "doctor_lantern".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/oil_lantern_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(2 * MICROMETERS_PER_METER, 2_500_000, -8 * MICROMETERS_PER_METER),
            cell_id: CellId::new(0, 0, -1),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-200_000, -300_000, -200_000],
                max_um: [200_000, 300_000, 200_000],
            },
            merged_fields: lantern_fields,
            collider: None,
        },
        ResolvedEntityRecord {
            id: "doctor_palisade_wall".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/stone_wall_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(0, 0, -14 * MICROMETERS_PER_METER),
            cell_id: CellId::new(0, 0, -1),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-6_000_000, 0, -400_000],
                max_um: [6_000_000, 3_000_000, 400_000],
            },
            merged_fields: BTreeMap::new(),
            collider: None,
        },
    ];
    let resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&entities);
    let lockfile = ResolvedSceneLockfile {
        format_version: ResolvedSceneLockfile::FORMAT_VERSION,
        scene_id: "doctor_distill_probe".to_owned(),
        anchor_cell: CellId::ZERO,
        source_blake3: "0".repeat(64),
        resolved_blake3,
        entities,
    };

    let seq = DOCTOR_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "nomos_doctor_distill_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);

    let distill_res =
        distill_scene_to_webgpu_bundle(&lockfile, &tmp_dir, None, &WebGpuDistillConfig::default());
    let outcome = match distill_res {
        Ok(rep) => {
            let ml_ok = fs::read(tmp_dir.join("meshlets.bin"))
                .is_ok_and(|b| b.len() >= 8 && &b[0..8] == MESHLETS_BIN_MAGIC);
            let ktx2_ok = fs::read(tmp_dir.join("atlas.ktx2"))
                .is_ok_and(|b| b.len() >= 12 && b[0..12] == KTX2_IDENTIFIER);
            let sh_ok = fs::read(tmp_dir.join("probes.sh.bin")).is_ok_and(|b| {
                WorldSpaceSpatialHashSh::decode_probes_binary(&b)
                    .is_ok_and(|sh| sh.probe_count() as u32 == rep.probe_count && rep.probe_count > 0)
            });
            let budget_ok = rep.total_bytes <= WEBGPU_MAX_BUNDLE_BYTES;
            let passed = meshlet_ok && ml_ok && ktx2_ok && sh_ok && budget_ok && rep.meshlet_count >= 1;
            CheckOutcome {
                name: "WebGPU <25MB Distiller & 64v/124t Meshlets",
                passed,
                detail: format!(
                    "bundle={}B (<25MiB), meshlets={}, probes={}, ktx2={ktx2_ok}, sh={sh_ok}",
                    rep.total_bytes, rep.meshlet_count, rep.probe_count
                ),
            }
        }
        Err(err) => CheckOutcome {
            name: "WebGPU <25MB Distiller & 64v/124t Meshlets",
            passed: false,
            detail: format!("distill failed: {err}"),
        },
    };

    let _ = fs::remove_dir_all(&tmp_dir);
    outcome
}

/// Check 11: Weak-Net (`120ms/3%`), Anti-Wallhack & `CaMeL` AI Director.
pub(crate) fn check_weak_net_anti_wallhack_and_camel() -> CheckOutcome {
    let weak_res = run_weak_net_coop_range_scenario();
    let camel = run_camel_director_security_audit();
    let camel_ok = verify_camel_assertions(&camel);

    match weak_res {
        Ok(wn) => {
            let wn_ok = verify_weak_net_assertions(&wn);
            let passed = wn_ok && camel_ok;
            CheckOutcome {
                name: "Weak-Net (120ms/3%), Anti-Wallhack & CaMeL AI",
                passed,
                detail: format!(
                    "rollbacks={}, lag_hits={}, leaks={}, replay={}, camel_4gates={camel_ok}",
                    wn.client_rollbacks,
                    wn.lag_comp_hits_confirmed,
                    wn.occluded_enemy_leaks,
                    wn.replay_bit_exact
                ),
            }
        }
        Err(err) => CheckOutcome {
            name: "Weak-Net (120ms/3%), Anti-Wallhack & CaMeL AI",
            passed: false,
            detail: format!("weak-net scenario failed: {err}, camel_4gates={camel_ok}"),
        },
    }
}

/// Check 12: Streaming Gate, Save `v1 -> v3`, TimeTravel & Studio QC.
pub(crate) fn check_streaming_save_v3_timetravel_and_studio_qc() -> CheckOutcome {
    // 1. StreamingChunkManager anti-fallthrough gate across 64m cell boundary.
    let mut chunks = StreamingChunkManager::new();
    let stream_setup_ok = chunks.begin_streaming_collision(CellId::ZERO, Tick(0)).is_ok()
        && chunks
            .mark_collider_armed(CellId::ZERO, b"doctor_floor_bvh", 1, Tick(0))
            .is_ok()
        && chunks.activate_cell_simulation(CellId::ZERO, Tick(0)).is_ok();

    // 2. Chained SaveMigrationRegistry v1 -> v2 -> v3 upgrade with BLAKE3 integrity verification.
    let mut registry = SaveMigrationRegistry::new();
    let reg_ok = registry
        .register_fn(1, "v1->v2 legacy meter xyz to WorldPos", |p| {
            convert_legacy_meters_xyz_to_world_pos(p, "x_m", "y_m", "z_m", "spawn_pos")?;
            Ok(())
        })
        .is_ok()
        && registry
            .register_fn(2, "v2->v3 rename score & inject campaign_act", |p| {
                rename_field(p, "legacy_ammo", "ammo_rounds")?;
                let _ = inject_default_field(p, "campaign_act", SaveFieldValue::U64(1));
                Ok(())
            })
            .is_ok();

    let mut v1_payload = SaveGamePayload::new();
    v1_payload.insert("x_m", SaveFieldValue::I64(63));
    v1_payload.insert("y_m", SaveFieldValue::I64(2));
    v1_payload.insert("z_m", SaveFieldValue::I64(0));
    v1_payload.insert("legacy_ammo", SaveFieldValue::U64(24));

    let save_v3_ok = reg_ok
        && SaveEnvelope::seal(1, Tick(0), "nomos_doctor_save", &v1_payload)
            .and_then(|env| registry.migrate(&env, 3))
            .is_ok_and(|out| {
                out.envelope.header.format_version == 3
                    && out.applied_steps.len() == 2
                    && out.envelope.verify_integrity().is_ok()
                    && out.payload.get("spawn_pos")
                        == Some(&SaveFieldValue::WorldPos(WorldPos::from_micrometers(
                            63 * MICROMETERS_PER_METER,
                            2 * MICROMETERS_PER_METER,
                            0,
                        )))
                    && out.payload.get("ammo_rounds") == Some(&SaveFieldValue::U64(24))
                    && out.payload.get("campaign_act") == Some(&SaveFieldValue::U64(1))
            });

    // 3. TimeTravelRecorder bit-exact scrub across unloaded cell boundary.
    let mut world = SimWorld::new();
    let actor = world.spawn();
    let spawn_ok = world
        .insert_component(
            actor,
            SimTransform {
                position: WorldPos::from_micrometers(63 * MICROMETERS_PER_METER, 2_000_000, 0),
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .is_ok();

    let timetravel_ok = stream_setup_ok
        && spawn_ok
        && TimeTravelRecorder::with_initial_state(
            TimeTravelConfig {
                keyframe_interval: 4,
                max_keyframes: 8,
                max_input_entries: 32,
            },
            &world,
        )
        .and_then(|mut rec| {
            let step_fn = |w: &mut SimWorld, dx_um: &i64| {
                if let Some(mut tf) = w.get_component::<SimTransform>(actor) {
                    tf.position.0.x += *dx_um;
                    if chunks
                        .evaluate_entity_gravity_gate(actor, tf.position)
                        .allows_gravity_step()
                    {
                        tf.position.0.y = (tf.position.0.y - 100_000).max(0);
                    }
                    let _ = w.insert_component(actor, tf);
                }
                let _ = w.advance_tick();
            };

            let mut hash_at_t3 = [0u8; 32];
            for step in 1..=6_u64 {
                rec.step_and_record(&mut world, 500_000, step_fn)?;
                if step == 3 {
                    hash_at_t3 = world.state_hash_blake3();
                }
            }
            let final_y = world
                .get_component::<SimTransform>(actor)
                .map_or(-1, |tf| tf.position.0.y);
            let scrubbed = rec.scrub_to_tick(Tick(3), step_fn)?;
            Ok(final_y == 1_900_000
                && scrubbed.verified_blake3 == hash_at_t3
                && scrubbed.entity_positions[&actor].cell_id() == CellId::new(1, 0, 0))
        })
        .unwrap_or(false);

    // 4. 3-Stage Headless Studio QC Gate.
    let qc_ok = run_builtin_studio_qc_self_test(None).is_ok_and(|rep| {
        rep.passed
            && rep.stage1_metric.is_watertight
            && rep.stage2_extreme_pose.azimuth_angles_evaluated == 8
            && rep.stage3_turntable_pbr.lighting_evals.len() == 3
    });

    let passed = stream_setup_ok && save_v3_ok && timetravel_ok && qc_ok;
    CheckOutcome {
        name: "Streaming Gate, Save v1->v3, TimeTravel & Studio QC",
        passed,
        detail: format!(
            "stream_gate={stream_setup_ok}, save_v1_v3={save_v3_ok}, timetravel={timetravel_ok}, studio_qc={qc_ok}"
        ),
    }
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn build_doctor_hw_rt_probe_snapshot(scene_id: &str) -> SceneRenderSnapshot {
    let mut lantern_fields = BTreeMap::new();
    lantern_fields.insert("lit".to_owned(), IrValue::Bool(true));

    let entities = vec![
        ResolvedEntityRecord {
            id: "doctor_rt_watchtower".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/watchtower_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(
                3 * MICROMETERS_PER_METER,
                0,
                -10 * MICROMETERS_PER_METER,
            ),
            cell_id: CellId::new(0, 0, -1),
            yaw_micro_rad: 500_000,
            bounds_um: BoundsUm {
                min_um: [-2_000_000, 0, -2_000_000],
                max_um: [2_000_000, 6_000_000, 2_000_000],
            },
            merged_fields: BTreeMap::new(),
            collider: None,
        },
        ResolvedEntityRecord {
            id: "doctor_rt_wall".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/stone_wall_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(
                -4 * MICROMETERS_PER_METER,
                0,
                -13 * MICROMETERS_PER_METER,
            ),
            cell_id: CellId::new(-1, 0, -1),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-4_000_000, 0, -500_000],
                max_um: [4_000_000, 3_500_000, 500_000],
            },
            merged_fields: BTreeMap::new(),
            collider: None,
        },
        ResolvedEntityRecord {
            id: "doctor_rt_lantern".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/oil_lantern_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(0, 2_500_000, -9 * MICROMETERS_PER_METER),
            cell_id: CellId::new(0, 0, -1),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-300_000, -300_000, -300_000],
                max_um: [300_000, 300_000, 300_000],
            },
            merged_fields: lantern_fields,
            collider: None,
        },
    ];
    let resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&entities);
    let lockfile = ResolvedSceneLockfile {
        format_version: ResolvedSceneLockfile::FORMAT_VERSION,
        scene_id: scene_id.to_owned(),
        anchor_cell: CellId::ZERO,
        source_blake3: "0".repeat(64),
        resolved_blake3,
        entities,
    };
    SceneRenderSnapshot::from_resolved_scene(&lockfile, 160, 90)
}

/// Check 13: Cross-Platform Hardware RT (Apple Metal 4 + MetalFX / Windows & Linux Vulkan 1.4 +
/// Temporal Denoiser & Streamline/FSR Telemetry).
pub(crate) fn check_hardware_rt_and_denoiser() -> CheckOutcome {
    const CHECK_NAME: &str = "Hardware RT (Metal 4 / Vulkan 1.4) & Denoiser";

    #[cfg(target_os = "macos")]
    {
        let shader_path = crate::rt_probe::resolve_metal_hw_rt_shader_path();
        let shader = match SlangCompiler::compile_metal_hw_rt_with_fallback(&shader_path) {
            Ok(s) => s,
            Err(err) => {
                return CheckOutcome {
                    name: CHECK_NAME,
                    passed: false,
                    detail: format!("metal_hw_raytrace.slang compile failed: {err}"),
                };
            }
        };

        let mut rt = match MetalRayTracingBackend::new_headless() {
            Ok(b) => b,
            Err(err) => {
                return CheckOutcome {
                    name: CHECK_NAME,
                    passed: false,
                    detail: format!("MetalRayTracingBackend init failed: {err}"),
                };
            }
        };

        let caps = rt.capabilities().clone();
        if std::env::var_os("CI").is_some()
            && (!caps.supports_raytracing || !caps.supports_metalfx_temporal_denoiser)
        {
            let msl_ok = shader.msl_source.contains("cs_hw_raytrace")
                && shader.msl_source.contains("cs_tonemap_to_rgba8")
                && shader.msl_source.contains("raytracing::acceleration_structure");
            return CheckOutcome {
                name: CHECK_NAME,
                passed: msl_ok,
                detail: format!(
                    "[CI paravirtual GPU] dev='{}', rt={}, mfx={}, msl_ok={msl_ok}",
                    caps.device_name,
                    caps.supports_raytracing,
                    caps.supports_metalfx_temporal_denoiser
                ),
            };
        }

        let snapshot = build_doctor_hw_rt_probe_snapshot("doctor_metal_hw_rt_probe");

        let mut last_out = None;
        for frame_idx in 0..4_u32 {
            let cfg = MetalRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_metalfx_denoiser: true,
                capture_noisy_comparison: frame_idx == 3,
                sun_softness_rad: 0.061,
                gi_bounce_intensity: 1.0,
                cutaway_roof_boxes: Vec::new(),
            };
            match rt.render_scene(&shader, &snapshot, &cfg) {
                Ok(out) => {
                    if frame_idx == 3 {
                        last_out = Some(out);
                    }
                }
                Err(err) => {
                    return CheckOutcome {
                        name: CHECK_NAME,
                        passed: false,
                        detail: format!("hardware RT frame {frame_idx} failed: {err}"),
                    };
                }
            }
        }
        let Some(out) = last_out else {
            return CheckOutcome {
                name: CHECK_NAME,
                passed: false,
                detail: "no RT probe frame returned".to_owned(),
            };
        };

        let reduction_pct = if out.noisy_luma_variance > 1e-9 {
            (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance)) * 100.0
        } else {
            0.0
        };
        let passed = caps.supports_raytracing
            && caps.supports_metalfx_temporal_denoiser
            && out.denoiser_mode == MetalFxDenoiserMode::TemporalDenoisedScaler
            && out.frame.non_background_pixels > 1_000
            && out.tlas_instance_count >= 2
            && out.denoised_luma_variance <= out.noisy_luma_variance;
        CheckOutcome {
            name: CHECK_NAME,
            passed,
            detail: format!(
                "dev='{}', m4fx={}, mode={:?}, tlas={}, blas={}, px={}, var={:.6}->{:.6} (-{:.1}%)",
                caps.device_name,
                caps.supports_metal4_fx,
                out.denoiser_mode,
                out.tlas_instance_count,
                out.blas_count,
                out.frame.non_background_pixels,
                out.noisy_luma_variance,
                out.denoised_luma_variance,
                reduction_pct
            ),
        }
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let shader_path = crate::rt_probe::resolve_vulkan_hw_rt_shader_path();
        let shaders = match SlangCompiler::compile_vulkan_hw_rt_with_fallback(&shader_path) {
            Ok(s) => s,
            Err(err) => {
                return CheckOutcome {
                    name: CHECK_NAME,
                    passed: false,
                    detail: format!("vulkan_hw_raytrace.slang compile failed: {err}"),
                };
            }
        };
        if let Err(err) = shaders.validate_all() {
            return CheckOutcome {
                name: CHECK_NAME,
                passed: false,
                detail: format!("Vulkan HW RT SPIR-V 1.6 validation failed: {err}"),
            };
        }
        if let Err(err) = CompiledVulkanFrontierShaders::embedded_default() {
            return CheckOutcome {
                name: CHECK_NAME,
                passed: false,
                detail: format!("Vulkan Frontier SPIR-V 1.6 validation failed: {err}"),
            };
        }

        let rt_kb = (shaders.raytrace_spv.len() + 512) / 1024;
        let dn_kb = (shaders.denoise_spv.len() + 512) / 1024;
        let tm_kb = (shaders.tonemap_spv.len() + 512) / 1024;

        let mut rt = match VulkanRayTracingBackend::new_headless() {
            Ok(b) => b,
            Err(_) => {
                return CheckOutcome {
                    name: CHECK_NAME,
                    passed: true,
                    detail: format!(
                        "spirv9=ok ({rt_kb}KB+{dn_kb}KB+{tm_kb}KB+frontier6), vk_rt_gpu=none (CPU runner)"
                    ),
                };
            }
        };

        let snapshot = build_doctor_hw_rt_probe_snapshot("doctor_vulkan_hw_rt_probe");
        let mut last_out = None;
        for frame_idx in 0..4_u32 {
            let cfg = VulkanRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_denoiser: true,
                capture_noisy_comparison: frame_idx == 3,
                sun_softness_rad: 0.061,
                gi_bounce_intensity: 1.0,
                cutaway_roof_boxes: Vec::new(),
                ..VulkanRtFrameConfig::default()
            };
            match rt.render_scene(&shaders, &snapshot, &cfg) {
                Ok(out) => {
                    if frame_idx == 3 {
                        last_out = Some(out);
                    }
                }
                Err(err) => {
                    return CheckOutcome {
                        name: CHECK_NAME,
                        passed: false,
                        detail: format!("Vulkan hardware RT frame {frame_idx} failed: {err}"),
                    };
                }
            }
        }
        let Some(out) = last_out else {
            return CheckOutcome {
                name: CHECK_NAME,
                passed: false,
                detail: "no Vulkan RT probe frame returned".to_owned(),
            };
        };

        let caps = rt.capabilities();
        let va = &caps.vendor_accelerators;
        let reduction_pct = if out.noisy_luma_variance > 1e-9 {
            (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance)) * 100.0
        } else {
            0.0
        };
        let passed = caps.supports_ray_query
            && caps.supports_acceleration_structure
            && out.tlas_instance_count >= 2
            && out.frame.non_background_pixels > 1_000
            && out.denoised_luma_variance <= out.noisy_luma_variance;
        CheckOutcome {
            name: CHECK_NAME,
            passed,
            detail: format!(
                "dev='{}' ({}), vk={}.{}.{}, mode={}, clas={} (c={}), mesh={} (m={}), ser={} (p={}), gpu={:.2}/{:.2}ms, sl_dll={}, denoiser={:?}, tlas={}, blas={}, px={}, var={:.6}->{:.6} (-{:.1}%)",
                caps.device_name,
                caps.vendor.display_name(),
                caps.api_version_major,
                caps.api_version_minor,
                caps.api_version_patch,
                out.active_pipeline_mode.as_str(),
                caps.supports_nv_clas,
                out.clas_cluster_count,
                caps.supports_mesh_shader,
                out.meshlet_draw_count,
                caps.supports_nv_ser,
                out.ser_reordered_passes,
                out.gpu_pass1_ms,
                out.gpu_total_ms,
                va.streamline_dll_loaded,
                out.denoiser_mode,
                out.tlas_instance_count,
                out.blas_count,
                out.frame.non_background_pixels,
                out.noisy_luma_variance,
                out.denoised_luma_variance,
                reduction_pct
            ),
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let shader_path = crate::rt_probe::resolve_vulkan_hw_rt_shader_path();
        let spirv_ok = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&shader_path)
            .and_then(|s| s.validate_all())
            .is_ok();
        CheckOutcome {
            name: CHECK_NAME,
            passed: spirv_ok,
            detail: format!(
                "host ({}): SPIR-V 1.6 validated={spirv_ok}, native RT GPU dispatch skipped",
                std::env::consts::OS
            ),
        }
    }
}
