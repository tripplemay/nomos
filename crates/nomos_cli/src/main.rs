#![forbid(unsafe_code)]
//! `nomos` — Unified Command-Line Interface for the Nomos (矩度) Engine v2.0.
//!
//! Zero reverse dependency on `cartridges/*`: `nomos_cli` verifies and drives universal
//! `nomos_*` microkernel subsystems only.

use std::collections::BTreeMap;
use std::process::ExitCode;

use glam::Vec3;
use nomos_core::{
    math::DetMath, Tick, WorldPos, CELL_SIZE_MICROMETERS, ENGINE_ARCH_VERSION,
    MICROMETERS_PER_METER,
};
use nomos_ecs::{PresentationWorld, SimTransform, SimWorld};
use nomos_net::{NetMode, WorldPatchTransaction, DEFAULT_PATCH_LOOKAHEAD_TICKS};
use nomos_rhi::{GeometryVisibilityMask, RayQueryParadigm};
use nomos_save::CellPhysicsReadinessState;
use nomos_wasm_host::CartridgeExecutionTier;
use nomos_world_ir::{
    CardinalDirection, EntityIrNode, FacingTarget, PlacementExpr, PrefabRef, SceneIrDocument,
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let subcommand = args.first().map_or("info", String::as_str);

    match subcommand {
        "doctor" => run_doctor(),
        "info" | "--version" | "-V" => {
            print_info();
            ExitCode::SUCCESS
        }
        "dev" => {
            println!(
                "[nomos dev] Phase 0 Day 1 microkernel ready (tier={:?}). Metal/WebGPU live viewport unlocks in Week 1 Day 4-7.",
                CartridgeExecutionTier::WasmWinchHotReload
            );
            ExitCode::SUCCESS
        }
        "cook" => {
            println!("[nomos cook] WebGPU <25MB同源蒸馏管线 scheduled for Phase 2 (M4-M6).");
            ExitCode::SUCCESS
        }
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
    println!("  nomos <SUBCOMMAND>");
    println!();
    println!("SUBCOMMANDS:");
    println!("  doctor    Run live spatial, dual-domain firewall, World IR, and L1 determinism self-checks");
    println!("  info      Print engine architecture version, coordinate laws, and 17-crate kernel topology");
    println!("  dev       Launch hot-reload development loop (Winch + Epoch Interruption stub)");
    println!("  cook      Distill flagship scene assets into <25MB WebGPU bundle (Phase 2 stub)");
    println!("  help      Print this usage summary");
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
        "  Ray Tracing Contract : {:?} | Cutaway Mask={:#04b}",
        RayQueryParadigm::ComputeInlineRayQuery,
        GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
    );
    println!(
        "  Microkernel Crates   : {} universal crates (0 reverse dependencies on cartridges/*)",
        KERNEL_CRATES.len()
    );
    for (idx, krate) in KERNEL_CRATES.iter().enumerate() {
        println!("    {:02}. {krate}", idx + 1);
    }
}

struct CheckOutcome {
    name: &'static str,
    passed: bool,
    detail: String,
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
    ];

    let mut all_passed = true;
    for item in &checks {
        let badge = if item.passed { "[PASS]" } else { "[FAIL]" };
        if !item.passed {
            all_passed = false;
        }
        println!("  {badge} {:<42} :: {}", item.name, item.detail);
    }

    println!("----------------------------------------------------------------");
    if all_passed {
        println!(
            "  VERDICT: ALL {} SELF-CHECKS PASSED — Nomos Microkernel Ready for Ignition.",
            checks.len()
        );
        ExitCode::SUCCESS
    } else {
        eprintln!("  VERDICT: DOCTOR SELF-CHECK FAILED.");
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

    let passed = (rel - Vec3::new(0.001, 0.0, -1.0)).length() < 1e-6 && reconstructed == neg.0;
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
    let doc = SceneIrDocument {
        scene_id: "doctor_probe".to_owned(),
        entities: vec![EntityIrNode {
            id: "probe_beacon".to_owned(),
            prefab: PrefabRef("cas://nomos_probe/beacon_v1".to_owned()),
            placement: PlacementExpr::Facing {
                base: Box::new(PlacementExpr::BevGrid {
                    cell_x: 1,
                    cell_z: -2,
                    grid_step_um: MICROMETERS_PER_METER,
                    elevation_um: 0,
                }),
                target: FacingTarget::Cardinal(CardinalDirection::NorthNegZ),
            },
            overrides: BTreeMap::new(),
        }],
    };
    let resolved = doc.resolve_deterministic();
    let passed = resolved.as_ref().is_ok_and(|items| {
        items.len() == 1
            && items[0].world_pos == WorldPos::from_micrometers(1_000_000, 0, -2_000_000)
            && items[0].yaw_micro_rad == 0
    });
    CheckOutcome {
        name: "WorldIR PrefabRef & Quaternion-Free Solver",
        passed,
        detail: "cas:// URI validated, BevGrid + Facing(NorthNegZ) resolved".to_owned(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_doctor_checks_pass() {
        assert!(check_world_pos_and_lwc().passed);
        assert!(check_dual_domain_firewall_and_blake3().passed);
        assert!(check_world_ir_relational_solver().passed);
        assert!(check_deterministic_math_and_net_contracts().passed);
    }
}
