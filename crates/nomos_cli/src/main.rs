#![forbid(unsafe_code)]
//! `nomos` — Unified Command-Line Interface for the Nomos (矩度) Engine v2.0.
//!
//! Zero reverse dependency on `cartridges/*` or `tools/*`: `nomos_cli` verifies and drives
//! universal `nomos_*` microkernel subsystems only.

mod commands;
mod dev;
mod doctor_ext;
mod play;
mod rt_probe;
mod serve;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use glam::{I64Vec3, Vec3};
use nomos_core::{
    math::DetMath, Tick, WorldPos, CELL_SIZE_MICROMETERS, ENGINE_ARCH_VERSION,
    MICROMETERS_PER_METER,
};
use nomos_ecs::{ComponentSchemaId, EntityId, PresentationWorld, SimTransform, SimWorld};
use nomos_mcp::{
    analyze_spatial_anomalies, inspect_scene, inspect_ui, project_world_pos_to_pixel,
    raycast_select_entity, SpatialAnomalyKind, UiWidgetProbe, WorldAabbUm,
};
use nomos_net::{NetMode, WorldPatchTransaction, DEFAULT_PATCH_LOOKAHEAD_TICKS};
use nomos_physics::{
    BodyCreateDesc, BodyMotionKind, ColliderShape, DeterministicPhysicsBackend, JoltPhysicsWorld,
    PhysicsStepConfig,
};
#[cfg(target_os = "macos")]
use nomos_rhi::MetalBackend;
use nomos_rhi::{
    GeometryVisibilityMask, RayQueryParadigm, RenderGraphBuilder, RenderPassDecl,
    RenderResourceState, ResourceAccess, ResourceKind, SceneRenderSnapshot, SlangCompiler,
    WgpuBackend,
};
use nomos_save::CellPhysicsReadinessState;
use nomos_wasm_host::{
    migrate_soa_column, plan_schema_migration, CartridgeExecutionTier, ComponentSchemaManifest,
    EpochInterruptionPolicy, HotReloadCartridgeHost, PodFieldDescriptor, WasmParityRunner,
};
use nomos_world_ir::{
    resolve_scene_directory, write_resolved_lockfile, BoundsUm, CardinalDirection, EntityIrNode,
    FacingTarget, IrValue, PlacementExpr, PrefabCatalog, PrefabColliderSpec, PrefabDefinition,
    PrefabRef, ResolvedEntityRecord, ResolvedSceneLockfile, SceneIrDocument, SemanticSocket,
};

const KERNEL_CRATES: [&str; 17] = [
    "nomos_core",
    "nomos_ecs",
    "nomos_world_ir",
    "nomos_physics",
    "nomos_character",
    "nomos_net",
    "nomos_rhi",
    "nomos_wasm_host",
    "nomos_anim",
    "nomos_sequencer",
    "nomos_ui",
    "nomos_audio",
    "nomos_input",
    "nomos_nav",
    "nomos_save",
    "nomos_mcp",
    "nomos_cli",
];

const DEFAULT_PARITY_WASM_PATH: &str =
    "target/wasm32-unknown-unknown/debug/wasm_parity_guest.wasm";
const DEFAULT_INSPECT_SCENE_DIR: &str = "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
const DEFAULT_INSPECT_OUT_DIR: &str = "target/nomos_preview/som";
const DEFAULT_INSPECT_WIDTH: u32 = 640;
const DEFAULT_INSPECT_HEIGHT: u32 = 360;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let subcommand = args.first().map_or("info", String::as_str);

    match subcommand {
        "doctor" => run_doctor(),
        "info" | "--version" | "-V" => {
            print_info();
            ExitCode::SUCCESS
        }
        "resolve" => run_resolve(&args[1..]),
        "parity" => run_parity(&args[1..]),
        "inspect" => run_inspect(&args[1..]),
        "play" => play::run_play(&args[1..]),
        "rt-probe" => rt_probe::run_rt_probe(&args[1..]),
        "dev" => dev::run_dev(&args[1..]),
        "cook" => commands::run_cook(&args[1..]),
        "serve" => serve::run_serve(&args[1..]),
        "qc" => commands::run_qc(&args[1..]),
        "net-range" => commands::run_net_range(&args[1..]),
        "net-probe" => commands::run_net_probe(&args[1..]),
        "--help" | "-h" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown subcommand '{other}'. Run `nomos --help` for usage.");
            print_help();
            ExitCode::from(2)
        }
    }
}

fn print_help() {
    println!("Nomos (矩度引擎) CLI — Architecture v{ENGINE_ARCH_VERSION}");
    println!();
    println!("USAGE:");
    println!("  nomos <SUBCOMMAND> [OPTIONS]");
    println!();
    println!("SUBCOMMANDS:");
    println!("  doctor                       Run all 13 spatial, firewall, RHI, Hardware RT (Metal 4 / Vulkan 1.4), WebGPU, Net, CaMeL, Save & QC checks");
    println!("  info                         Print architecture version, coordinate laws & 17-crate topology");
    println!("  resolve <scene_dir>          Resolve directory-based .ron scene into scene.resolved.ron");
    println!("  parity [--wasm <p>] [--seed <n>]  Verify 1,000-tick Native vs WASM32 BLAKE3 parity");
    println!("  inspect [--scene <dir>] [--out <dir>] [--size <WxH>]");
    println!("                               Render 4-in-1 3D-SoM diagnostic panels & spatial_hypergraph.json");
    println!("  play [--scene <dir>] [--size <WxH>] [--rt] [--smoke-window] [--capture-dir <dir>]");
    println!("                               Launch native Metal/Vulkan interactive sandbox (KCC + 4 cams + Cutaway + HW RT + 3D-SoM)");
    println!("  rt-probe [--scene <dir>] [--out <dir>] [--size <WxH>] [--frames <N>] [--allow-no-gpu]");
    println!("                               Run Hardware RT (Metal 4 + MetalFX / Vulkan 1.4 + Streamline/FSR) & zero-leak cutaway probe");
    println!("  dev [--once|--smoke-hot-reload]  Live <500ms Slang/RON hot-reload Metal & WebGPU loop");
    println!("  cook [--scene <dir>] [--out <dir>] [--wasm <path>]");
    println!("                               Distill scene into <25 MiB instant-play WebGPU bundle");
    println!("  serve [--dir <dir>] [--host <addr>] [--port <port>] [--open]");
    println!("                               Serve WebGPU <25 MiB bundle locally (COOP/COEP + application/wasm)");
    println!("  qc [--out <dir>]             Run 3-stage headless Studio QC gate & emit studio_qc_turntable.png");
    println!("  net-range                    Run 120ms/3% weak-net 2P co-op range & DeepMind CaMeL AI audit");
    println!("  net-probe                    Run live OS loopback UDP 2P+mid-join anti-wallhack & CaMeL T+30 probe");
    println!("  help                         Print this usage summary");
}

fn print_info() {
    println!("================================================================");
    println!(" Nomos (矩度引擎) — Universal AI-Native 3D Engine");
    println!("================================================================");
    println!("  Architecture Version : v{ENGINE_ARCH_VERSION}");
    println!(
        "  Host Target Arch     : {}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!("  Authoritative Space  : WorldPos(I64Vec3) [1 unit = 1 um, Right-Handed +Y Up, -Z Forward]");
    println!(
        "  Streaming Cell Size  : {} m ({} um)",
        CELL_SIZE_MICROMETERS / MICROMETERS_PER_METER,
        CELL_SIZE_MICROMETERS
    );
    println!("  Dual-Domain Firewall : SimWorld (POD SoA, #![forbid(unsafe_code)]) -> PresentationWorld (&SimWorldView)");
    println!("  Determinism Profile  : -C llvm-args=-fp-contract=off | software libm | BTreeMap | Tick(u64)");
    println!(
        "  Dual Network Modes   : {:?} & {:?}",
        NetMode::ServerAuthoritative,
        NetMode::DeterministicReplay
    );
    println!(
        "  Ray Tracing Contract : {:?} | Cutaway Mask={:#04b} | Tri-Track Metal 4/3 + Vulkan 1.4 + WebGPU <25MB",
        RayQueryParadigm::ComputeInlineRayQuery,
        GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
    );
    println!("  Phase 5 Gain Plugins : Relightable 2DGS (>=100m skyline + proxy mesh) | Tier-S NTC (>=16GB dGPU / >=24GB UMA)");
    println!(
        "  Microkernel Crates   : {} universal crates (0 reverse dependencies on cartridges/*)",
        KERNEL_CRATES.len()
    );
    for (idx, krate) in KERNEL_CRATES.iter().enumerate() {
        println!("    {:02}. {krate}", idx + 1);
    }
}

fn run_resolve(args: &[String]) -> ExitCode {
    let Some(scene_dir_str) = args.first() else {
        eprintln!("Usage: nomos resolve <scene_dir>");
        return ExitCode::from(2);
    };
    let scene_dir = Path::new(scene_dir_str);
    let lockfile = match resolve_scene_directory(scene_dir) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("[nomos resolve] FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let out_path = match write_resolved_lockfile(scene_dir, &lockfile) {
        Ok(path) => path,
        Err(err) => {
            eprintln!("[nomos resolve] WRITE FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("================================================================");
    println!(" Nomos World IR — Deterministic Lockfile Resolved");
    println!("================================================================");
    println!("  Scene ID        : {}", lockfile.scene_id);
    println!("  Anchor Cell     : {:?}", lockfile.anchor_cell.0);
    println!("  Entities Solved : {}", lockfile.entities.len());
    println!("  Source BLAKE3   : {}", lockfile.source_blake3);
    println!("  Resolved BLAKE3 : {}", lockfile.resolved_blake3);
    println!("  Output Lockfile : {}", out_path.display());
    ExitCode::SUCCESS
}

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn run_parity(args: &[String]) -> ExitCode {
    let mut wasm_path = DEFAULT_PARITY_WASM_PATH.to_owned();
    let mut seed_offset_m: i32 = 0;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--wasm" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("Missing value for --wasm");
                    return ExitCode::from(2);
                };
                wasm_path = val.clone();
                idx += 2;
            }
            "--seed" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("Missing value for --seed");
                    return ExitCode::from(2);
                };
                match val.parse::<i32>() {
                    Ok(v) => seed_offset_m = v,
                    Err(err) => {
                        eprintln!("Invalid --seed '{val}': {err}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            other => {
                eprintln!("Unknown option '{other}' for `nomos parity`.");
                return ExitCode::from(2);
            }
        }
    }

    let path = Path::new(&wasm_path);
    if !path.exists() {
        eprintln!(
            "[nomos parity] WASM guest binary not found at '{}'.\nBuild it first with:\n  cargo build -p wasm_parity_guest --target wasm32-unknown-unknown",
            path.display()
        );
        return ExitCode::FAILURE;
    }

    let wasm_bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("[nomos parity] Failed reading '{}': {err}", path.display());
            return ExitCode::FAILURE;
        }
    };

    println!("================================================================");
    println!(" Nomos L1 Parity — 1,000-Tick Native vs WASM32 BLAKE3 Gate");
    println!("================================================================");
    println!(
        "  Native Target : {}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!("  WASM Guest    : {} ({} bytes)", path.display(), wasm_bytes.len());
    println!("  Seed Offset   : {} m", seed_offset_m);

    let native = match nomos_physics::parity::run_1000_tick_parity_scenario(seed_offset_m) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("[nomos parity] Native run failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wasm = match WasmParityRunner::run_wasm_bytes(
        &wasm_bytes,
        CartridgeExecutionTier::WasmCraneliftOptimized,
        seed_offset_m,
    ) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("[nomos parity] WASM32 Wasmtime run failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let checks = [
        (
            "ticks_simulated",
            native.ticks_simulated == wasm.ticks_simulated,
            native.ticks_simulated.to_string(),
            wasm.ticks_simulated.to_string(),
        ),
        (
            "sim_world_blake3",
            native.sim_world_blake3 == wasm.sim_world_blake3,
            hex32(&native.sim_world_blake3),
            hex32(&wasm.sim_world_blake3),
        ),
        (
            "physics_world_blake3",
            native.physics_world_blake3 == wasm.physics_world_blake3,
            hex32(&native.physics_world_blake3),
            hex32(&wasm.physics_world_blake3),
        ),
        (
            "combined_trajectory_blake3",
            native.combined_trajectory_blake3 == wasm.combined_trajectory_blake3,
            hex32(&native.combined_trajectory_blake3),
            hex32(&wasm.combined_trajectory_blake3),
        ),
        (
            "capsule_final_pos (um)",
            native.capsule_final_pos == wasm.capsule_final_pos,
            format!("{:?}", native.capsule_final_pos.0),
            format!("{:?}", wasm.capsule_final_pos.0),
        ),
        (
            "crate_final_pos (um)",
            native.crate_final_pos == wasm.crate_final_pos,
            format!("{:?}", native.crate_final_pos.0),
            format!("{:?}", wasm.crate_final_pos.0),
        ),
        (
            "raycast_hits_total",
            native.raycast_hits_total == wasm.raycast_hits_total,
            native.raycast_hits_total.to_string(),
            wasm.raycast_hits_total.to_string(),
        ),
    ];

    let mut all_match = true;
    println!("----------------------------------------------------------------");
    for (name, ok, n_val, w_val) in &checks {
        let badge = if *ok { "[MATCH]" } else { "[DIFF!]" };
        if !ok {
            all_match = false;
        }
        println!("  {badge} {name}");
        println!("          native : {n_val}");
        println!("          wasm32 : {w_val}");
    }
    println!("----------------------------------------------------------------");
    if all_match {
        println!("  VERDICT: 100% BIT-EXACT PARITY VERIFIED ACROSS {} TICKS.", native.ticks_simulated);
        ExitCode::SUCCESS
    } else {
        eprintln!("  VERDICT: PARITY DIVERGENCE DETECTED.");
        ExitCode::FAILURE
    }
}

pub(crate) fn parse_size_arg(raw: &str) -> Result<(u32, u32), String> {
    let (w_str, h_str) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .ok_or_else(|| format!("expected <W>x<H>, got '{raw}'"))?;
    let w: u32 = w_str
        .parse()
        .map_err(|e| format!("invalid width '{w_str}': {e}"))?;
    let h: u32 = h_str
        .parse()
        .map_err(|e| format!("invalid height '{h_str}': {e}"))?;
    if w < 128 || h < 96 {
        return Err(format!("size must be at least 128x96, got {w}x{h}"));
    }
    Ok((w, h))
}

pub(crate) fn resolve_default_shader_path() -> std::path::PathBuf {
    let cwd_path = Path::new("shaders/pbr_basic.slang");
    if cwd_path.exists() {
        cwd_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/pbr_basic.slang")
    }
}

fn run_inspect(args: &[String]) -> ExitCode {
    let mut scene_dir = DEFAULT_INSPECT_SCENE_DIR.to_owned();
    let mut out_dir = DEFAULT_INSPECT_OUT_DIR.to_owned();
    let mut width = DEFAULT_INSPECT_WIDTH;
    let mut height = DEFAULT_INSPECT_HEIGHT;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--scene" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("Missing value for --scene");
                    return ExitCode::from(2);
                };
                scene_dir = val.clone();
                idx += 2;
            }
            "--out" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("Missing value for --out");
                    return ExitCode::from(2);
                };
                out_dir = val.clone();
                idx += 2;
            }
            "--size" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("Missing value for --size");
                    return ExitCode::from(2);
                };
                match parse_size_arg(val) {
                    Ok((w, h)) => {
                        width = w;
                        height = h;
                    }
                    Err(err) => {
                        eprintln!("Invalid --size: {err}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            other => {
                eprintln!("Unknown option '{other}' for `nomos inspect`.");
                eprintln!("Usage: nomos inspect [--scene <dir>] [--out <dir>] [--size <WxH>]");
                return ExitCode::from(2);
            }
        }
    }

    let lockfile = match resolve_scene_directory(Path::new(&scene_dir)) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("[nomos inspect] Failed to resolve scene '{scene_dir}': {err}");
            return ExitCode::FAILURE;
        }
    };

    let shader_path = resolve_default_shader_path();
    let shaders = match SlangCompiler::compile_pbr_dual_track_with_fallback(&shader_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[nomos inspect] Shader compile failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, width, height);
    #[cfg(target_os = "macos")]
    let rendered = MetalBackend::new_headless().and_then(|m| m.render_scene(&shaders, &snapshot));
    #[cfg(not(target_os = "macos"))]
    let rendered = WgpuBackend::new_headless().and_then(|w| w.render_scene(&shaders, &snapshot));

    let frame = match rendered {
        Ok(f) => f,
        Err(err) => {
            eprintln!("[nomos inspect] Perspective render failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let bundle = match inspect_scene(
        &lockfile,
        Tick::GENESIS,
        Path::new(&out_dir),
        width,
        height,
        Some(&frame),
    ) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[nomos inspect] 3D-SoM generation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut pen_count = 0_usize;
    let mut flt_count = 0_usize;
    let mut blk_count = 0_usize;
    for node in &bundle.spatial_hypergraph {
        if node
            .anomalies
            .contains(&SpatialAnomalyKind::CollisionPenetrationRed)
        {
            pen_count += 1;
        }
        if node
            .anomalies
            .contains(&SpatialAnomalyKind::FloatingGapOrange)
        {
            flt_count += 1;
        }
        if node
            .anomalies
            .contains(&SpatialAnomalyKind::BlockedWalkwayPurple)
        {
            blk_count += 1;
        }
    }
    let total_anomalies = pen_count + flt_count + blk_count;

    println!("================================================================");
    println!(" Nomos 3D-SoM — 4-in-1 Spatial Diagnostic Bundle Generated");
    println!("================================================================");
    println!("  Scene ID        : {}", lockfile.scene_id);
    println!("  Panel Size      : {}x{} (composite {}x{})", width, height, width * 2, height * 2);
    println!("  Entities        : {}", bundle.spatial_hypergraph.len());
    println!(
        "  Anomalies       : {} total (Penetration={}, Floating={}, BlockedWalkway={})",
        total_anomalies, pen_count, flt_count, blk_count
    );
    println!("  1. Ortho Grid   : {}", bundle.ortho_topdown_grid_image_path);
    println!("  2. Persp SoM    : {}", bundle.perspective_som_badge_image_path);
    println!("  3. Anomaly Map  : {}", bundle.anomaly_heatmap_image_path);
    println!("  4. Side Ruler   : {}", bundle.side_elevation_ruler_image_path);
    println!("  5. 4-in-1 Panel : {}", bundle.som_4in1_composite_image_path);
    println!("  6. Hypergraph   : {}", bundle.spatial_hypergraph_json_path);
    ExitCode::SUCCESS
}

pub(crate) struct CheckOutcome {
    pub(crate) name: &'static str,
    pub(crate) passed: bool,
    pub(crate) detail: String,
}

fn run_doctor() -> ExitCode {
    println!("================================================================");
    println!(" Nomos Doctor — Architecture v{ENGINE_ARCH_VERSION} Determinism Self-Check");
    println!("================================================================");

    let checks = vec![
        check_world_pos_and_lwc(),
        check_dual_domain_firewall_and_blake3(),
        check_world_ir_relational_solver(),
        check_deterministic_math_and_net_contracts(),
        check_oxijolt_physics_and_rollback(),
        check_slang_render_graph_dual_track(),
        check_wasm_inverted_soa_and_schema_diff(),
        check_som_ui_and_raycast_bridge(),
        doctor_ext::check_rayquery_gi_cutaway_vulkan_and_plugins(),
        doctor_ext::check_webgpu_distiller_and_meshlets(),
        doctor_ext::check_weak_net_anti_wallhack_and_camel(),
        doctor_ext::check_streaming_save_v3_timetravel_and_studio_qc(),
        doctor_ext::check_hardware_rt_and_denoiser(),
    ];

    let mut passed_count = 0usize;
    for item in &checks {
        let badge = if item.passed { "[PASS]" } else { "[FAIL]" };
        if item.passed {
            passed_count += 1;
        }
        println!("  {badge} {:<48} :: {}", item.name, item.detail);
    }

    println!("----------------------------------------------------------------");
    if passed_count == checks.len() {
        println!(
            "  VERDICT: ALL {}/{} SELF-CHECKS PASSED — Nomos Microkernel Ready for Ignition.",
            passed_count,
            checks.len()
        );
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "  VERDICT: DOCTOR SELF-CHECK FAILED ({}/{} PASSED).",
            passed_count,
            checks.len()
        );
        ExitCode::FAILURE
    }
}

fn check_world_pos_and_lwc() -> CheckOutcome {
    let base_km = 5_000_000 * MICROMETERS_PER_METER;
    let cam = WorldPos::from_micrometers(base_km, 0, -base_km);
    let target = WorldPos::from_micrometers(base_km + 1_000, 0, -base_km - MICROMETERS_PER_METER);
    let rel = target.camera_relative_meters_f32(cam);

    let neg = WorldPos::from_micrometers(-1, 0, -CELL_SIZE_MICROMETERS - 1);
    let cell = neg.cell_id();
    let reconstructed = cell.origin_world_pos().0 + neg.cell_local_offset_um();

    let mat = target.camera_relative_transform_f32(cam, 0, 0);
    let passed = (rel - Vec3::new(0.001, 0.0, -1.0)).length() < 1e-6
        && reconstructed == neg.0
        && (mat.w_axis.truncate() - rel).length() < 1e-6;
    CheckOutcome {
        name: "WorldPos(I64Vec3) & i128 LWC Projection",
        passed,
        detail: format!(
            "1mm @ 5000km -> rel=({:.4}, {:.4}, {:.4})m, neg-cell={:?}",
            rel.x, rel.y, rel.z, cell.0
        ),
    }
}

fn check_dual_domain_firewall_and_blake3() -> CheckOutcome {
    let mut sim = SimWorld::new();
    let mut pres = PresentationWorld::new(WorldPos::ZERO);

    let e1 = sim.spawn();
    let ok_insert = sim
        .insert_component(
            e1,
            SimTransform {
                position: WorldPos::UNIT_FORWARD_1M,
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .is_ok();
    let _ = sim.advance_tick();

    let report = {
        let view = sim.view();
        pres.sync_from_sim(&view)
    };
    sim.clear_dirty_tracking();
    let hash_a = sim.state_hash_blake3();

    // Despawn & recycle slot check
    let despawned = sim.despawn(e1);
    let e2 = sim.spawn();
    let stale_blocked = !sim.is_alive(e1) && sim.is_alive(e2) && e2.generation == 2;

    let passed = ok_insert
        && report.updated_transforms == 1
        && despawned
        && stale_blocked
        && hash_a != [0u8; 32];
    CheckOutcome {
        name: "SimWorld -> PresentationWorld Firewall",
        passed,
        detail: format!(
            "gen-arena ok, dirty-sync={} slot, blake3={:02x}{:02x}{:02x}{:02x}..",
            report.updated_transforms, hash_a[0], hash_a[1], hash_a[2], hash_a[3]
        ),
    }
}

fn check_world_ir_relational_solver() -> CheckOutcome {
    let mut catalog = PrefabCatalog::new();
    let mut beacon_sockets = BTreeMap::new();
    beacon_sockets.insert(
        "top_socket".to_owned(),
        SemanticSocket {
            name: "top_socket".to_owned(),
            local_offset_um: [0, 2_000_000, 0],
            local_yaw_micro_rad: 0,
        },
    );
    let mut beacon_defaults = BTreeMap::new();
    beacon_defaults.insert("lit".to_owned(), IrValue::Bool(false));

    let reg_a = catalog
        .register(PrefabDefinition {
            uri: PrefabRef("cas://nomos_probe/beacon_v1".to_owned()),
            bounds_um: BoundsUm {
                min_um: [-500_000, 0, -500_000],
                max_um: [500_000, 2_000_000, 500_000],
            },
            sockets: beacon_sockets,
            default_fields: beacon_defaults,
            collider: None,
        })
        .is_ok();

    let mut lamp_sockets = BTreeMap::new();
    lamp_sockets.insert(
        "base".to_owned(),
        SemanticSocket {
            name: "base".to_owned(),
            local_offset_um: [0, -250_000, 0],
            local_yaw_micro_rad: 0,
        },
    );
    let reg_b = catalog
        .register(PrefabDefinition {
            uri: PrefabRef("cas://nomos_probe/lamp_v1".to_owned()),
            bounds_um: BoundsUm {
                min_um: [-100_000, -250_000, -100_000],
                max_um: [100_000, 250_000, 100_000],
            },
            sockets: lamp_sockets,
            default_fields: BTreeMap::new(),
            collider: None,
        })
        .is_ok();

    let mut overrides = BTreeMap::new();
    overrides.insert("lit".to_owned(), IrValue::Bool(true));

    let doc = SceneIrDocument {
        scene_id: "doctor_probe".to_owned(),
        entities: vec![
            EntityIrNode {
                id: "probe_lamp".to_owned(),
                prefab: PrefabRef("cas://nomos_probe/lamp_v1".to_owned()),
                placement: PlacementExpr::SnapToSocket {
                    target_entity: "probe_beacon".to_owned(),
                    target_socket: "top_socket".to_owned(),
                    self_socket: "base".to_owned(),
                },
                overrides: BTreeMap::new(),
            },
            EntityIrNode {
                id: "probe_beacon".to_owned(),
                prefab: PrefabRef("cas://nomos_probe/beacon_v1".to_owned()),
                placement: PlacementExpr::KeepClearWalkway {
                    base: Box::new(PlacementExpr::Facing {
                        base: Box::new(PlacementExpr::BevGrid {
                            cell_x: 1,
                            cell_z: -2,
                            grid_step_um: MICROMETERS_PER_METER,
                            elevation_um: 0,
                        }),
                        target: FacingTarget::Cardinal(CardinalDirection::NorthNegZ),
                    }),
                    min_clearance_um: 500_000,
                },
                overrides,
            },
        ],
    };
    let resolved = doc.resolve_with_catalog(&catalog);
    let passed = reg_a
        && reg_b
        && resolved.as_ref().is_ok_and(|items| {
            items.len() == 2
                && items[0].world_pos == WorldPos::from_micrometers(1_000_000, 2_250_000, -2_000_000)
                && items[1].world_pos == WorldPos::from_micrometers(1_000_000, 0, -2_000_000)
                && items[1].merged_fields.get("lit") == Some(&IrValue::Bool(true))
        });
    CheckOutcome {
        name: "WorldIR Catalog, Socket & Walkway Solver",
        passed,
        detail: "out-of-order SnapToSocket + override merge + walkway ok".to_owned(),
    }
}

fn check_deterministic_math_and_net_contracts() -> CheckOutcome {
    let (s, c) = DetMath::sin_cos_f32(0.5);
    let neg_zero_canon = DetMath::canonicalize_f32(-0.0_f32).to_bits() == 0;
    let tx = WorldPatchTransaction::schedule_new(
        1,
        Tick(10),
        DEFAULT_PATCH_LOOKAHEAD_TICKS,
        nomos_core::CellId::ZERO,
        "slot_test",
        "(armed: true)",
    );
    let gate_ok = CellPhysicsReadinessState::ColliderArmedReady
        .arm_active_simulation(nomos_core::CellId::ZERO)
        .is_ok();
    // Touch remaining subsystem types so workspace linkage is 100% exercised
    let _ = (
        nomos_anim::FACIAL_BLENDSHAPE_COUNT,
        nomos_audio::AudioBusChannel::Master,
        nomos_character::KccConfig::default(),
        nomos_input::INPUT_PREBUFFER_WINDOW_MS,
        nomos_mcp::SpatialAnomalyKind::CollisionPenetrationRed,
        nomos_nav::CURTAIN_BUFFER_BUDGET_US,
        nomos_physics::PhysicsStepConfig::default(),
        nomos_sequencer::TimelineTickSpan {
            start_tick: Tick(0),
            end_tick: Tick(1),
        },
        nomos_ui::FocusNavDirection::Up,
    );

    let passed = ((s * s + c * c) - 1.0).abs() < 1e-6
        && neg_zero_canon
        && tx.as_ref().is_ok_and(|t| {
            t.activate_at_tick == Tick(40) && t.verify_ready_for_staging(Tick(10), 30).is_ok()
        })
        && gate_ok;

    CheckOutcome {
        name: "L1 Software libm, Net T+30 & Stream Gate",
        passed,
        detail: format!(
            "sin^2+cos^2={:.6}, -0.0 canonicalized, T+30 patch verified",
            s * s + c * c
        ),
    }
}

fn check_oxijolt_physics_and_rollback() -> CheckOutcome {
    let run = || -> Option<(i64, i64, bool, [u8; 32])> {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).ok()?;
        phys.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape: ColliderShape::Box {
                half_extents_um: I64Vec3::new(20_000_000, 500_000, 20_000_000),
            },
            position: WorldPos::from_micrometers(0, -500_000, 0),
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.6,
            restitution: 0.0,
            allow_sleeping: true,
        })
        .ok()?;
        let cap = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Capsule {
                    half_cylinder_height_um: 550_000,
                    radius_um: 350_000,
                },
                position: WorldPos::from_micrometers(-2_000_000, 4_000_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .ok()?;
        let bx = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::splat(500_000),
                },
                position: WorldPos::from_micrometers(2_000_000, 3_500_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .ok()?;
        phys.optimize_broad_phase();

        for _ in 0..30 {
            phys.step_fixed().ok()?;
        }
        let snap = phys.save_rollback_state().ok()?;
        for _ in 0..180 {
            phys.step_fixed().ok()?;
        }
        let d1 = phys.state_recorder_digest();

        phys.restore_rollback_state(&snap).ok()?;
        for _ in 0..180 {
            phys.step_fixed().ok()?;
        }
        let d2 = phys.state_recorder_digest();

        let cap_y = phys.body_pose(cap).ok()?.world_pos.0.y;
        let box_y = phys.body_pose(bx).ok()?.world_pos.0.y;
        Some((cap_y, box_y, d1 == d2, d2))
    };

    match run() {
        Some((cap_y, box_y, rollback_ok, digest)) => {
            let passed =
                (cap_y - 900_000).abs() <= 35_000 && (box_y - 500_000).abs() <= 35_000 && rollback_ok;
            CheckOutcome {
                name: "oxijolt Deterministic Physics & Rollback",
                passed,
                detail: format!(
                    "cap_y={:.3}m, box_y={:.3}m, rollback={}, digest={:02x}{:02x}{:02x}{:02x}..",
                    cap_y as f64 / 1e6,
                    box_y as f64 / 1e6,
                    rollback_ok,
                    digest[0],
                    digest[1],
                    digest[2],
                    digest[3]
                ),
            }
        }
        None => CheckOutcome {
            name: "oxijolt Deterministic Physics & Rollback",
            passed: false,
            detail: "failed to initialize or step oxijolt world".to_owned(),
        },
    }
}

fn check_slang_render_graph_dual_track() -> CheckOutcome {
    let mut rg = RenderGraphBuilder::new();
    let rt = rg.add_resource(
        "probe_color",
        ResourceKind::ColorTexture2D {
            width: 160,
            height: 90,
        },
        RenderResourceState::Undefined,
    );
    rg.add_pass(RenderPassDecl {
        name: "probe_forward".to_owned(),
        reads: vec![],
        writes: vec![ResourceAccess {
            resource: rt,
            state: RenderResourceState::RasterColorAttachment,
        }],
    });
    rg.add_pass(RenderPassDecl {
        name: "probe_present".to_owned(),
        reads: vec![ResourceAccess {
            resource: rt,
            state: RenderResourceState::PresentSrc,
        }],
        writes: vec![],
    });
    let Ok(compiled_rg) = rg.compile() else {
        return CheckOutcome {
            name: "Slang + RenderGraph + Metal/WebGPU Track",
            passed: false,
            detail: "RenderGraph v0.1 compilation failed".to_owned(),
        };
    };
    let barrier_ok = compiled_rg.barriers_before_pass[1].after_write
        && compiled_rg.barriers_before_pass[1].before_read;

    let shader_path = resolve_default_shader_path();
    let shaders = match SlangCompiler::compile_pbr_dual_track_with_fallback(&shader_path) {
        Ok(s) => s,
        Err(err) => {
            return CheckOutcome {
                name: "Slang + RenderGraph + Metal/WebGPU Track",
                passed: false,
                detail: format!("Slang compile failed: {err}"),
            };
        }
    };

    let probe_lock = ResolvedSceneLockfile {
        format_version: ResolvedSceneLockfile::FORMAT_VERSION,
        scene_id: "doctor_rhi_probe".to_owned(),
        anchor_cell: nomos_core::CellId::ZERO,
        source_blake3: "0".repeat(64),
        resolved_blake3: "0".repeat(64),
        entities: vec![nomos_world_ir::ResolvedEntityRecord {
            id: "probe_tower".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/watchtower".to_owned()),
            world_pos: WorldPos::from_meters_i64(0, 0, -10).expect("probe pos"),
            cell_id: nomos_core::CellId::new(0, 0, -1),
            yaw_micro_rad: 500_000,
            bounds_um: BoundsUm {
                min_um: [-2_000_000, 0, -2_000_000],
                max_um: [2_000_000, 6_000_000, 2_000_000],
            },
            merged_fields: BTreeMap::new(),
            collider: None,
        }],
    };
    let snapshot = SceneRenderSnapshot::from_resolved_scene(&probe_lock, 160, 90);

    let wgpu_res = WgpuBackend::new_headless().and_then(|w| w.render_scene(&shaders, &snapshot));
    let Ok(wgpu_frame) = wgpu_res else {
        return CheckOutcome {
            name: "Slang + RenderGraph + Metal/WebGPU Track",
            passed: false,
            detail: format!("wgpu render failed: {:?}", wgpu_res.err()),
        };
    };

    #[cfg(target_os = "macos")]
    {
        let metal_res =
            MetalBackend::new_headless().and_then(|m| m.render_scene(&shaders, &snapshot));
        let Ok(metal_frame) = metal_res else {
            return CheckOutcome {
                name: "Slang + RenderGraph + Metal/WebGPU Track",
                passed: false,
                detail: format!("Metal render failed: {:?}", metal_res.err()),
            };
        };
        let mad = metal_frame.mean_abs_rgb_diff(&wgpu_frame);
        let passed = barrier_ok
            && metal_frame.non_background_pixels > 1_000
            && wgpu_frame.non_background_pixels > 1_000
            && mad < (5.0 / 255.0);
        CheckOutcome {
            name: "Slang + RenderGraph + Metal/WebGPU Track",
            passed,
            detail: format!(
                "slang={:?}, barrier={}, MAD={:.3}/255, px={}/{}",
                match shaders.compiler_origin {
                    nomos_rhi::ShaderCompilerOrigin::SlangCli { .. } => "cli",
                    nomos_rhi::ShaderCompilerOrigin::EmbeddedFallback => "embedded",
                },
                barrier_ok,
                mad * 255.0,
                metal_frame.non_background_pixels,
                wgpu_frame.non_background_pixels
            ),
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let passed = barrier_ok && wgpu_frame.non_background_pixels > 1_000;
        CheckOutcome {
            name: "Slang + RenderGraph + Metal/WebGPU Track",
            passed,
            detail: format!(
                "barrier={}, wgpu px={}",
                barrier_ok, wgpu_frame.non_background_pixels
            ),
        }
    }
}

/// Minimal 36-byte WASM 1.0 module importing `("nomos_host", "soa_memory")` (min 1 page).
fn minimal_host_soa_wasm_module() -> Vec<u8> {
    let mut bytes = vec![
        0x00, 0x61, 0x73, 0x6D, // \0asm
        0x01, 0x00, 0x00, 0x00, // version 1
        0x02, // Import section ID
        0x1A, // Section payload size (26 bytes)
        0x01, // 1 import
        0x0A, // module len = 10 ("nomos_host")
    ];
    bytes.extend_from_slice(b"nomos_host");
    bytes.push(0x0A); // field len = 10 ("soa_memory")
    bytes.extend_from_slice(b"soa_memory");
    bytes.push(0x02); // import kind: memory
    bytes.push(0x00); // limits: min only
    bytes.push(0x01); // min = 1 page
    bytes
}

fn check_wasm_inverted_soa_and_schema_diff() -> CheckOutcome {
    let winch_cfg_ok =
        WasmParityRunner::build_config(CartridgeExecutionTier::WasmWinchHotReload).is_ok();

    let probe_wasm = minimal_host_soa_wasm_module();
    let host_ok = HotReloadCartridgeHost::new(
        &probe_wasm,
        1,
        2,
        EpochInterruptionPolicy::default(),
    )
    .and_then(|mut host| {
        host.register_column::<SimTransform>(4, SimTransform::FIELD_DESCRIPTORS)?;
        let expected = SimTransform {
            position: WorldPos::from_micrometers(1_250_000, 0, -4_500_000),
            yaw_micro_rad: 1_570_796,
            pitch_micro_rad: 0,
        };
        host.write_slot(0, &expected)?;
        let roundtrip = host.read_slot::<SimTransform>(0)?;
        let digest = host.arena_blake3_digest();
        Ok((roundtrip == expected, digest))
    });

    let old_schema = ComponentSchemaManifest {
        schema_id: ComponentSchemaId(1),
        component_name: "doctor::UnitStats".to_owned(),
        total_size_bytes: 8,
        align_bytes: 8,
        fields: vec![
            PodFieldDescriptor {
                field_name: "hp".to_owned(),
                offset_bytes: 0,
                size_bytes: 4,
            },
            PodFieldDescriptor {
                field_name: "armor".to_owned(),
                offset_bytes: 4,
                size_bytes: 4,
            },
        ],
    };
    let new_schema = ComponentSchemaManifest {
        schema_id: ComponentSchemaId(2),
        component_name: "doctor::UnitStats".to_owned(),
        total_size_bytes: 16,
        align_bytes: 8,
        fields: vec![
            PodFieldDescriptor {
                field_name: "armor".to_owned(),
                offset_bytes: 0,
                size_bytes: 4,
            },
            PodFieldDescriptor {
                field_name: "stamina".to_owned(),
                offset_bytes: 4,
                size_bytes: 4,
            },
            PodFieldDescriptor {
                field_name: "hp".to_owned(),
                offset_bytes: 8,
                size_bytes: 4,
            },
        ],
    };

    let migration_ok = plan_schema_migration(&old_schema, &new_schema).and_then(|plan| {
        let mut old_col = Vec::with_capacity(16);
        old_col.extend_from_slice(&100_u32.to_le_bytes());
        old_col.extend_from_slice(&45_u32.to_le_bytes());
        old_col.extend_from_slice(&80_u32.to_le_bytes());
        old_col.extend_from_slice(&20_u32.to_le_bytes());
        let migrated = migrate_soa_column(&old_col, 2, &plan)?;
        let slot0_armor = u32::from_le_bytes([migrated[0], migrated[1], migrated[2], migrated[3]]);
        let slot0_stamina =
            u32::from_le_bytes([migrated[4], migrated[5], migrated[6], migrated[7]]);
        let slot0_hp = u32::from_le_bytes([migrated[8], migrated[9], migrated[10], migrated[11]]);
        let slot1_hp =
            u32::from_le_bytes([migrated[24], migrated[25], migrated[26], migrated[27]]);
        Ok(plan.copy_ops.len() == 2
            && plan.added_fields.len() == 1
            && slot0_armor == 45
            && slot0_stamina == 0
            && slot0_hp == 100
            && slot1_hp == 80)
    });

    let (arena_rt_ok, digest_prefix) = match host_ok {
        Ok((rt_ok, digest)) => (
            rt_ok && digest != [0u8; 32],
            format!("{:02x}{:02x}{:02x}{:02x}..", digest[0], digest[1], digest[2], digest[3]),
        ),
        Err(err) => (false, format!("err={err}")),
    };
    let mig_passed = migration_ok.unwrap_or(false);
    let passed = winch_cfg_ok && arena_rt_ok && mig_passed;

    CheckOutcome {
        name: "InvertedSoaArena + SchemaDiff + Winch/Epoch",
        passed,
        detail: format!(
            "winch_cfg={winch_cfg_ok}, soa_rt={arena_rt_ok}, schema_diff={mig_passed}, digest={digest_prefix}"
        ),
    }
}

fn check_som_ui_and_raycast_bridge() -> CheckOutcome {
    let grounded = ResolvedEntityRecord {
        id: "probe_grounded_crate".to_owned(),
        prefab: PrefabRef("cas://nomos_probe/crate_v1".to_owned()),
        world_pos: WorldPos::from_micrometers(0, 500_000, -6 * MICROMETERS_PER_METER),
        cell_id: WorldPos::from_micrometers(0, 500_000, -6 * MICROMETERS_PER_METER).cell_id(),
        yaw_micro_rad: 0,
        bounds_um: BoundsUm {
            min_um: [-500_000, -500_000, -500_000],
            max_um: [500_000, 500_000, 500_000],
        },
        merged_fields: BTreeMap::new(),
        collider: Some(PrefabColliderSpec::Box {
            half_extents_um: [500_000, 500_000, 500_000],
        }),
    };
    let floating = ResolvedEntityRecord {
        id: "probe_floating_crate".to_owned(),
        prefab: PrefabRef("cas://nomos_probe/crate_v1".to_owned()),
        world_pos: WorldPos::from_micrometers(
            4 * MICROMETERS_PER_METER,
            3_500_000,
            -6 * MICROMETERS_PER_METER,
        ),
        cell_id: WorldPos::from_micrometers(
            4 * MICROMETERS_PER_METER,
            3_500_000,
            -6 * MICROMETERS_PER_METER,
        )
        .cell_id(),
        yaw_micro_rad: 0,
        bounds_um: BoundsUm {
            min_um: [-500_000, -500_000, -500_000],
            max_um: [500_000, 500_000, 500_000],
        },
        merged_fields: BTreeMap::new(),
        collider: Some(PrefabColliderSpec::Box {
            half_extents_um: [500_000, 500_000, 500_000],
        }),
    };
    let entities = vec![grounded, floating];
    let resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&entities);
    let lockfile = ResolvedSceneLockfile {
        format_version: ResolvedSceneLockfile::FORMAT_VERSION,
        scene_id: "doctor_som_probe".to_owned(),
        anchor_cell: nomos_core::CellId::ZERO,
        source_blake3: "0".repeat(64),
        resolved_blake3,
        entities,
    };

    let nodes = analyze_spatial_anomalies(&lockfile);
    let anomaly_ok = nodes.len() == 2
        && nodes[0].anomalies.is_empty()
        && nodes[1].anomalies == vec![SpatialAnomalyKind::FloatingGapOrange];

    let cam_origin = WorldPos::from_micrometers(0, 2 * MICROMETERS_PER_METER, 2 * MICROMETERS_PER_METER);
    let cam_target = WorldPos::from_micrometers(0, 500_000, -6 * MICROMETERS_PER_METER);
    let crate_aabb = WorldAabbUm::from_record(&lockfile.entities[0]);
    let raycast_ok = project_world_pos_to_pixel(
        crate_aabb.center_world_pos(),
        cam_origin,
        cam_target,
        0.85,
        320,
        180,
    )
    .and_then(|(px, py, _)| {
        raycast_select_entity(
            &lockfile,
            cam_origin,
            cam_target,
            0.85,
            320,
            180,
            px,
            py,
            Tick(10),
            "doctor probe",
        )
    })
    .is_some_and(|anchor| {
        anchor.selected_som_badge_id == 1
            && anchor.selected_entity == EntityId::new(0, 1)
            && crate_aabb.contains_world_pos(anchor.hit_world_pos)
    });

    let ui_diags = inspect_ui(&[UiWidgetProbe {
        som_badge_id: 1,
        widget_key: "doctor.cjk_overflow_probe".to_owned(),
        rect_x_px: 0,
        rect_y_px: 0,
        rect_width_px: 80,
        rect_height_px: 24,
        text_width_px: 144,
        text_height_px: 18,
        focusable: false,
        focus_reachable: false,
    }]);
    let ui_ok = ui_diags.len() == 1 && ui_diags[0].text_overflow_px == 64;

    let passed = anomaly_ok && raycast_ok && ui_ok;
    CheckOutcome {
        name: "3D-SoM + UI-SoM + Raycast Selection Bridge",
        passed,
        detail: format!("anomaly={anomaly_ok}, raycast={raycast_ok}, ui_overflow={ui_ok}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_doctor_checks_pass() {
        let checks = [
            check_world_pos_and_lwc(),
            check_dual_domain_firewall_and_blake3(),
            check_world_ir_relational_solver(),
            check_deterministic_math_and_net_contracts(),
            check_oxijolt_physics_and_rollback(),
            check_slang_render_graph_dual_track(),
            check_wasm_inverted_soa_and_schema_diff(),
            check_som_ui_and_raycast_bridge(),
            doctor_ext::check_rayquery_gi_cutaway_vulkan_and_plugins(),
            doctor_ext::check_webgpu_distiller_and_meshlets(),
            doctor_ext::check_weak_net_anti_wallhack_and_camel(),
            doctor_ext::check_streaming_save_v3_timetravel_and_studio_qc(),
            doctor_ext::check_hardware_rt_and_denoiser(),
        ];
        assert_eq!(checks.len(), 13);
        assert_eq!(
            checks[12].name,
            "Hardware RT (Metal 4 / Vulkan 1.4) & Denoiser"
        );
        for item in &checks {
            assert!(
                item.passed,
                "doctor check '{}' failed: {}",
                item.name, item.detail
            );
        }
    }

    #[test]
    fn parse_size_arg_validates_dimensions() {
        assert_eq!(parse_size_arg("640x360"), Ok((640, 360)));
        assert_eq!(parse_size_arg("800X450"), Ok((800, 450)));
        assert!(parse_size_arg("64x64").is_err());
        assert!(parse_size_arg("bad").is_err());
    }

    #[test]
    fn parse_cook_and_qc_args_validate_flags() {
        let cook = commands::parse_cook_args(&[
            "--scene".to_owned(),
            "scenes/demo".to_owned(),
            "--out".to_owned(),
            "target/out".to_owned(),
            "--wasm".to_owned(),
            "target/guest.wasm".to_owned(),
        ])
        .expect("parse cook args");
        assert_eq!(cook.scene_dir, Path::new("scenes/demo"));
        assert_eq!(cook.out_dir, Path::new("target/out"));
        assert_eq!(cook.wasm_explicit.as_deref(), Some(Path::new("target/guest.wasm")));
        assert!(commands::parse_cook_args(&["--bogus".to_owned()]).is_err());

        let qc = commands::parse_qc_args(&["--out".to_owned(), "target/qc_dir".to_owned()])
            .expect("parse qc args");
        assert_eq!(qc, Path::new("target/qc_dir"));
        assert!(commands::parse_qc_args(&["--unknown".to_owned()]).is_err());
    }

    #[test]
    fn discover_auto_cook_wasm_respects_priority_order() {
        let base = std::env::temp_dir().join(format!(
            "nomos_auto_wasm_priority_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create temp root");

        // 0. None present -> None.
        assert_eq!(commands::discover_auto_cook_wasm(&base), None);

        // 1. Only debug parity guest present -> picks #3.
        let p3 = base.join(commands::AUTO_COOK_WASM_CANDIDATES[2]);
        fs::create_dir_all(p3.parent().expect("parent")).expect("mkdir p3");
        fs::write(&p3, b"\0asm\x01\0\0\0").expect("write p3");
        assert_eq!(commands::discover_auto_cook_wasm(&base), Some(p3));

        // 2. Add debug wasm_web_guest -> picks #2 over #3.
        let p2 = base.join(commands::AUTO_COOK_WASM_CANDIDATES[1]);
        fs::create_dir_all(p2.parent().expect("parent")).expect("mkdir p2");
        fs::write(&p2, b"\0asm\x01\0\0\0").expect("write p2");
        assert_eq!(commands::discover_auto_cook_wasm(&base), Some(p2));

        // 3. Add release wasm_web_guest -> picks #1 over #2 and #3.
        let p1 = base.join(commands::AUTO_COOK_WASM_CANDIDATES[0]);
        fs::create_dir_all(p1.parent().expect("parent")).expect("mkdir p1");
        fs::write(&p1, b"\0asm\x01\0\0\0").expect("write p1");
        assert_eq!(commands::discover_auto_cook_wasm(&base), Some(p1));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn strip_wasm_custom_sections_removes_debug_and_keeps_core() {
        let mut wasm = minimal_host_soa_wasm_module();
        let core_len = wasm.len();
        // Append a custom section (id = 0, len = 10, name = ".debug_a").
        wasm.push(0x00);
        wasm.push(0x0A);
        wasm.push(0x08);
        wasm.extend_from_slice(b".debug_a");
        wasm.push(0xFF);

        let (stripped, removed) =
            commands::strip_wasm_custom_sections(&wasm).expect("valid wasm strip");
        assert_eq!(removed, 12);
        assert_eq!(stripped.len(), core_len);
        assert_eq!(stripped, minimal_host_soa_wasm_module());
        assert!(commands::strip_wasm_custom_sections(b"not_wasm").is_none());
    }
}
