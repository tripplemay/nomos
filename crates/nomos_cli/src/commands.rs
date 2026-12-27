//! Phase 2–5 CLI Subcommands: `nomos cook`, `nomos qc`, and `nomos net-range`.
//!
//! Strictly zero reverse dependencies on `cartridges/*` — default scene paths are pure runtime
//! CLI string defaults passed to universal `nomos_*` microkernel APIs.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use nomos_mcp::run_builtin_studio_qc_self_test;
use nomos_net::{
    run_camel_director_security_audit, run_weak_net_coop_range_scenario,
    CamelSecurityAuditReport, WeakNetRangeReport, MAX_CAUSAL_MEMORY_BYTES, MAX_HITBOX_REWIND_MS,
};
use nomos_rhi::{
    distill_scene_to_webgpu_bundle, WebGpuDistillConfig, WEBGPU_MAX_BUNDLE_BYTES,
};
use nomos_world_ir::resolve_scene_directory;

const DEFAULT_COOK_SCENE_DIR: &str = "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
const DEFAULT_COOK_OUT_DIR: &str = "target/nomos_web_dist";
/// Auto-discovery priority order when `nomos cook` is run without an explicit `--wasm` path.
/// Runtime filesystem paths only — zero Cargo reverse dependencies on `tools/*` or `cartridges/*`.
pub(crate) const AUTO_COOK_WASM_CANDIDATES: [&str; 3] = [
    "target/wasm32-unknown-unknown/release/wasm_web_guest.wasm",
    "target/wasm32-unknown-unknown/debug/wasm_web_guest.wasm",
    "target/wasm32-unknown-unknown/debug/wasm_parity_guest.wasm",
];
const DEFAULT_QC_OUT_DIR: &str = "target/nomos_preview/studio_qc";

pub(crate) fn discover_auto_cook_wasm(base_dir: &Path) -> Option<PathBuf> {
    for rel in AUTO_COOK_WASM_CANDIDATES {
        let candidate = if base_dir.as_os_str().is_empty() {
            PathBuf::from(rel)
        } else {
            base_dir.join(rel)
        };
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

static COOK_STRIP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Deterministically strips W3C WebAssembly custom sections (`section_id == 0`, e.g. DWARF
/// `.debug_*` and `name` sections) while preserving all semantic executable sections verbatim.
/// Returns `Some((stripped_bytes, removed_byte_count))` for valid WASM 1.0 binaries.
pub(crate) fn strip_wasm_custom_sections(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    const WASM_HEADER: [u8; 8] = [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    if bytes.len() < WASM_HEADER.len() || bytes[..8] != WASM_HEADER {
        return None;
    }

    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&WASM_HEADER);
    let mut pos = 8usize;
    let mut removed = 0usize;

    while pos < bytes.len() {
        let sec_start = pos;
        let sec_id = bytes[pos];
        pos += 1;

        let mut sec_len: u32 = 0;
        let mut shift: u32 = 0;
        let mut terminated = false;
        while pos < bytes.len() && shift <= 28 {
            let b = bytes[pos];
            pos += 1;
            sec_len |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                terminated = true;
                break;
            }
            shift += 7;
        }
        if !terminated {
            return None;
        }

        let sec_end = pos.checked_add(sec_len as usize)?;
        if sec_end > bytes.len() {
            return None;
        }

        if sec_id == 0 {
            removed = removed.saturating_add(sec_end - sec_start);
        } else {
            out.extend_from_slice(&bytes[sec_start..sec_end]);
        }
        pos = sec_end;
    }

    Some((out, removed))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CookArgs {
    pub scene_dir: PathBuf,
    pub out_dir: PathBuf,
    pub wasm_explicit: Option<PathBuf>,
}

pub(crate) fn parse_cook_args(args: &[String]) -> Result<CookArgs, String> {
    let mut scene_dir = PathBuf::from(DEFAULT_COOK_SCENE_DIR);
    let mut out_dir = PathBuf::from(DEFAULT_COOK_OUT_DIR);
    let mut wasm_explicit: Option<PathBuf> = None;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--scene" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --scene".to_owned())?;
                scene_dir = PathBuf::from(val);
                idx += 2;
            }
            "--out" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --out".to_owned())?;
                out_dir = PathBuf::from(val);
                idx += 2;
            }
            "--wasm" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --wasm".to_owned())?;
                wasm_explicit = Some(PathBuf::from(val));
                idx += 2;
            }
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos cook`.\nUsage: nomos cook [--scene <dir>] [--out <dir>] [--wasm <path>]"
                ));
            }
        }
    }

    Ok(CookArgs {
        scene_dir,
        out_dir,
        wasm_explicit,
    })
}

pub(crate) fn parse_qc_args(args: &[String]) -> Result<PathBuf, String> {
    let mut out_dir = PathBuf::from(DEFAULT_QC_OUT_DIR);
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --out".to_owned())?;
                out_dir = PathBuf::from(val);
                idx += 2;
            }
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos qc`.\nUsage: nomos qc [--out <dir>]"
                ));
            }
        }
    }
    Ok(out_dir)
}

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Executes `nomos cook [--scene <dir>] [--out <dir>] [--wasm <path>]`.
pub(crate) fn run_cook(args: &[String]) -> ExitCode {
    let opts = match parse_cook_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("[nomos cook] {msg}");
            return ExitCode::from(2);
        }
    };

    let resolved_wasm: Option<PathBuf> = match opts.wasm_explicit {
        Some(explicit) => {
            if !explicit.is_file() {
                eprintln!(
                    "[nomos cook] Explicit --wasm binary not found: {}",
                    explicit.display()
                );
                return ExitCode::FAILURE;
            }
            Some(explicit)
        }
        None => discover_auto_cook_wasm(Path::new("")),
    };

    let lockfile = match resolve_scene_directory(&opts.scene_dir) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!(
                "[nomos cook] Failed resolving scene '{}': {err}",
                opts.scene_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };

    // Strip non-semantic W3C WASM custom sections (DWARF .debug_* / name) during WebGPU
    // production distillation so debug-compiled guests fit well inside the 25 MiB budget
    // while remaining 100% bit-exact executable WebAssembly.
    let mut temp_strip_dir: Option<PathBuf> = None;
    let mut stripped_info: Option<(usize, usize)> = None;
    let distill_wasm_path: Option<PathBuf> = if let Some(src_wasm) = &resolved_wasm {
        match fs::read(src_wasm) {
            Ok(raw_bytes) => {
                if let Some((stripped, removed)) = strip_wasm_custom_sections(&raw_bytes) {
                    if removed > 0 {
                        let seq = COOK_STRIP_SEQ.fetch_add(1, Ordering::Relaxed);
                        let stage_dir = std::env::temp_dir().join(format!(
                            "nomos_cook_wasm_{}_{seq}",
                            std::process::id()
                        ));
                        if let Err(err) = fs::create_dir_all(&stage_dir) {
                            eprintln!("[nomos cook] Failed creating temp strip dir: {err}");
                            return ExitCode::FAILURE;
                        }
                        let fname = src_wasm
                            .file_name()
                            .and_then(|n| n.to_str())
                            .filter(|n| !n.is_empty())
                            .unwrap_or("guest.wasm");
                        let staged_path = stage_dir.join(fname);
                        if let Err(err) = fs::write(&staged_path, &stripped) {
                            let _ = fs::remove_dir_all(&stage_dir);
                            eprintln!("[nomos cook] Failed writing stripped WASM: {err}");
                            return ExitCode::FAILURE;
                        }
                        stripped_info = Some((removed, stripped.len()));
                        temp_strip_dir = Some(stage_dir);
                        Some(staged_path)
                    } else {
                        Some(src_wasm.clone())
                    }
                } else {
                    Some(src_wasm.clone())
                }
            }
            Err(err) => {
                eprintln!(
                    "[nomos cook] Failed reading WASM '{}': {err}",
                    src_wasm.display()
                );
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let mut cfg = WebGpuDistillConfig::default();
    let repo_root = if Path::new("assets/meshes/qinghe_1122").is_dir() {
        PathBuf::from(".")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    };
    let mesh_dir = repo_root.join("assets/meshes/qinghe_1122");
    if mesh_dir.is_dir() {
        cfg.mesh_assets_dir = Some(mesh_dir);
        cfg.mesh_uri_prefix = Some("cas://qinghe_1122".to_owned());
    }
    let mat_dir = repo_root.join("assets/materials/song_night");
    if mat_dir.is_dir() {
        cfg.material_bank_dir = Some(mat_dir);
    }
    let distill_res = distill_scene_to_webgpu_bundle(
        &lockfile,
        &opts.out_dir,
        distill_wasm_path.as_deref(),
        &cfg,
    );
    if let Some(dir) = temp_strip_dir {
        let _ = fs::remove_dir_all(&dir);
    }
    let report = match distill_res {
        Ok(rep) => rep,
        Err(err) => {
            eprintln!("[nomos cook] WebGPU distillation FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    let pct = (report.total_bytes as f64 / WEBGPU_MAX_BUNDLE_BYTES as f64) * 100.0;
    let total_mib = report.total_bytes as f64 / (1024.0 * 1024.0);
    let budget_mib = WEBGPU_MAX_BUNDLE_BYTES as f64 / (1024.0 * 1024.0);

    println!("================================================================");
    println!(" Nomos Cook — WebGPU <25 MiB Instant-Play Same-Source Distiller");
    println!("================================================================");
    println!("  Scene ID        : {}", report.scene_id);
    println!("  Source Scene    : {}", opts.scene_dir.display());
    println!("  Output Dir      : {}", report.out_dir);
    println!(
        "  WASM Guest      : {}",
        match (&resolved_wasm, stripped_info) {
            (Some(p), Some((removed, kept))) => format!(
                "{} (stripped {} B DWARF/custom -> {} B core)",
                p.display(),
                removed,
                kept
            ),
            (Some(p), None) => p.display().to_string(),
            (None, _) => {
                "none (build with: cargo build -p wasm_web_guest --target wasm32-unknown-unknown --release)"
                    .to_owned()
            }
        }
    );
    println!("----------------------------------------------------------------");
    println!("  Emitted Bundle Files ({}):", report.files.len());
    for entry in report.files.values() {
        let hash_prefix = &entry.blake3[..16.min(entry.blake3.len())];
        println!(
            "    - {:<28} {:>10} bytes  (blake3={hash_prefix}..)",
            entry.file_name, entry.byte_size
        );
    }
    println!("----------------------------------------------------------------");
    println!(
        "  Total Footprint : {} / {} bytes ({:.3} MiB / {:.0} MiB = {:.2}% budget)",
        report.total_bytes, WEBGPU_MAX_BUNDLE_BYTES, total_mib, budget_mib, pct
    );
    println!(
        "  Geometry & GI   : meshlets={} (locked_border_verts={}), L2 SH probes={}",
        report.meshlet_count, report.locked_border_vertex_count, report.probe_count
    );
    println!("  Bundle BLAKE3   : {}", report.bundle_blake3);

    if report.total_bytes > WEBGPU_MAX_BUNDLE_BYTES {
        eprintln!("  VERDICT: OVER 25 MiB WEBGPU BUDGET.");
        return ExitCode::FAILURE;
    }

    println!("  VERDICT: WEBGPU BUNDLE DISTILLED & VERIFIED UNDER 25 MiB.");
    println!(
        "  Run: cargo run -p nomos_cli -- serve --dir {}  (then open http://127.0.0.1:8080 in Chrome or Safari)",
        opts.out_dir.display()
    );
    ExitCode::SUCCESS
}

/// Executes `nomos qc [--out <dir>]`.
pub(crate) fn run_qc(args: &[String]) -> ExitCode {
    let out_dir = match parse_qc_args(args) {
        Ok(dir) => dir,
        Err(msg) => {
            eprintln!("[nomos qc] {msg}");
            return ExitCode::from(2);
        }
    };

    let report = match run_builtin_studio_qc_self_test(Some(&out_dir)) {
        Ok(rep) => rep,
        Err(err) => {
            eprintln!("[nomos qc] Studio QC execution FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    let s1 = &report.stage1_metric;
    let s2 = &report.stage2_extreme_pose;
    let s3 = &report.stage3_turntable_pbr;

    println!("================================================================");
    println!(" Nomos Studio QC — 3-Stage Headless 3D Asset Gate");
    println!("================================================================");
    println!(
        "  Stage 1 [Metric/Watertight/Sockets] : {}",
        if s1.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "    verts={}, tris={}, max_bounds_dev={} um, watertight={} (boundary={}, non_manifold={})",
        s1.vertex_count,
        s1.triangle_count,
        s1.max_bounds_deviation_um,
        s1.is_watertight,
        s1.boundary_edge_count,
        s1.non_manifold_edge_count
    );
    println!(
        "    sockets_checked={}, out_of_hull={}, walkway={}/{} um (ok={})",
        s1.sockets_checked,
        s1.out_of_hull_sockets.len(),
        s1.observed_walkway_clearance_um,
        s1.required_walkway_clearance_um,
        s1.walkway_clearance_ok
    );
    println!(
        "  Stage 2 [8-Camera Extreme Poses]    : {}",
        if s2.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "    poses={}, azimuth_cameras={}, bone_weights_valid={}, max_stretch={:.3}x ({} permille), min_compress={:.3}x, degen_tris={}",
        s2.poses_evaluated,
        s2.azimuth_angles_evaluated,
        s2.bone_weights_valid,
        s2.max_edge_stretch_permille as f64 / 1000.0,
        s2.max_edge_stretch_permille,
        s2.min_edge_compression_permille as f64 / 1000.0,
        s2.degenerate_triangle_count
    );
    println!(
        "  Stage 3 [3-Light Grazing PBR]       : {}",
        if s3.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "    texels={}, albedo_luma=[{}..{}] (mean={}), baked_shadows={}, clipped_hi={}, rough_viol={}, metal_viol={}",
        s3.texels_sampled,
        s3.min_albedo_luma_permille,
        s3.max_albedo_luma_permille,
        s3.mean_albedo_luma_permille,
        s3.baked_shadow_texel_count,
        s3.clipped_highlight_texel_count,
        s3.roughness_violation_count,
        s3.metallic_violation_count
    );
    for eval in &s3.lighting_evals {
        println!(
            "    - {:<18} az={} deg | mean_luma={} | grazing_fresnel_peak={} | clipped_white={}",
            eval.environment.panel_title(),
            eval.turntable_azimuth_deg,
            eval.mean_shaded_luma_permille,
            eval.grazing_fresnel_peak_permille,
            eval.clipped_white_triangle_permille
        );
    }
    println!("----------------------------------------------------------------");
    if let Some(png) = &report.turntable_png_path {
        println!("  Turntable PNG   : {png}");
    }
    println!("  Report BLAKE3   : {}", report.report_blake3);

    // Real-asset QC sweep over assets/meshes/qinghe_1122/*.glb & assets/materials/song_night/*.png.
    let mut real_assets_ok = true;
    let meshes_dir = PathBuf::from("assets/meshes/qinghe_1122");
    if meshes_dir.is_dir() {
        match nomos_rhi::CasAssetRegistry::load_directory(&meshes_dir, "cas://qinghe_1122") {
            Ok(reg) => {
                println!("----------------------------------------------------------------");
                println!("  Real GLB Assets ({} found in {})", reg.len(), meshes_dir.display());
                for (uri, asset) in reg.iter() {
                    let qc = nomos_rhi::inspect_glb_qc(asset);
                    let budget_ok = qc.triangle_count > 0 && qc.triangle_count <= 150_000;
                    let ok = qc.passed && budget_ok;
                    if !ok {
                        real_assets_ok = false;
                    }
                    let b3: String = qc.source_blake3[..6].iter().map(|b| format!("{b:02x}")).collect();
                    println!(
                        "    [{}] {:<44} tris={:>4} sub={} roof={} nan={} deg={} nrm_bad={} blake3={}..",
                        if ok { "PASS" } else { "FAIL" },
                        uri,
                        qc.triangle_count,
                        qc.submesh_count,
                        qc.cutaway_roof_submeshes,
                        qc.nan_vertex_count,
                        qc.degenerate_triangle_count,
                        qc.invalid_normal_count,
                        b3
                    );
                }
            }
            Err(err) => {
                eprintln!("  [FAIL] CasAssetRegistry::load_directory error: {err}");
                real_assets_ok = false;
            }
        }
    }
    let mats_dir = PathBuf::from("assets/materials/song_night");
    if mats_dir.is_dir() {
        let bank = nomos_rhi::PbrMaterialBank::load_from_dir_or_default(&mats_dir);
        let b3: String = bank.content_blake3[..6].iter().map(|b| format!("{b:02x}")).collect();
        println!(
            "  Material Bank Override ({}) : {}x{}x{} layers | blake3={}..",
            mats_dir.display(),
            bank.tex_size,
            bank.tex_size,
            bank.layer_count,
            b3
        );
    }

    if report.passed && real_assets_ok {
        println!("  VERDICT: STUDIO QC 3/3 STAGES + REAL ASSETS PASSED.");
        ExitCode::SUCCESS
    } else {
        eprintln!("  VERDICT: STUDIO QC FAILED.");
        ExitCode::FAILURE
    }
}

pub(crate) fn verify_weak_net_assertions(r: &WeakNetRangeReport) -> bool {
    r.rtt_ms == 120
        && r.packet_loss_permille == 30
        && r.packets_sent > 0
        && r.packets_dropped > 0
        && r.client_rollbacks > 0
        && r.client_replayed_ticks > 0
        && r.remote_interpolation_samples > 0
        && r.lag_comp_hits_confirmed >= 1
        && r.lag_comp_rewind_ms <= MAX_HITBOX_REWIND_MS
        && r.occluded_enemy_leaks == 0
        && r.enemy_revealed_after_los_open
        && r.late_join_verified
        && r.late_join_snapshot_bytes > 0
        && !r.patch_activated_tick_clients.is_empty()
        && r.patch_activated_tick_clients
            .iter()
            .all(|&t| t == r.patch_activated_tick_server)
        && r.replay_bit_exact
}

pub(crate) fn verify_camel_assertions(c: &CamelSecurityAuditReport) -> bool {
    c.all_gates_passed
        && c.gate1_typed_telemetry_patch_approved
        && c.gate2_prompt_injections_blocked >= 3
        && c.gate2_safe_hint_allowed
        && c.gate3_raw_text_rejected
        && c.gate3_under_15mb_cap
        && c.gate3_memory_bytes_after_stress <= MAX_CAUSAL_MEMORY_BYTES
        && c.gate4_safe_curtain_elapsed_us < 15_000
        && c.gate4_poison_wall_fallback_triggered
        && c.gate4_l2_ammo_cheat_blocked
        && c.gate4_room_dos_fallback_triggered
        && c.gate4_base_nav_unmutated
        && c.vram_zero_mb_tiers_locked
        && c.vram_mid_tiers_2200mb_capped
        && c.vram_high_tiers_6144mb_micro_chunked
        && c.throttler_enforces_1_token_1500us
}

/// Executes `nomos net-range`.
pub(crate) fn run_net_range(args: &[String]) -> ExitCode {
    if !args.is_empty() {
        eprintln!(
            "[nomos net-range] Unexpected arguments {:?}.\nUsage: nomos net-range",
            args
        );
        return ExitCode::from(2);
    }

    let weak_net = match run_weak_net_coop_range_scenario() {
        Ok(rep) => rep,
        Err(err) => {
            eprintln!("[nomos net-range] Weak-net co-op range scenario FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let camel = run_camel_director_security_audit();

    let weak_net_ok = verify_weak_net_assertions(&weak_net);
    let camel_ok = verify_camel_assertions(&camel);

    println!("================================================================");
    println!(" Nomos Net-Range — Weak-Net Co-op (120ms/3%) & CaMeL AI Audit");
    println!("================================================================");
    println!(
        "  [1] Weak-Net 2P Co-op Range         : {}",
        if weak_net_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "    profile={}ms RTT, {:.1}% loss | ticks={} | packets sent={}, dropped={}",
        weak_net.rtt_ms,
        f64::from(weak_net.packet_loss_permille) / 10.0,
        weak_net.ticks_simulated,
        weak_net.packets_sent,
        weak_net.packets_dropped
    );
    println!(
        "    jolt_rollbacks={} (replayed_ticks={}), remote_interp_samples={}",
        weak_net.client_rollbacks,
        weak_net.client_replayed_ticks,
        weak_net.remote_interpolation_samples
    );
    println!(
        "    lag_comp_hits={} (rewind={}ms <= {}ms), occluded_enemy_leaks={}, revealed_after_los={}",
        weak_net.lag_comp_hits_confirmed,
        weak_net.lag_comp_rewind_ms,
        MAX_HITBOX_REWIND_MS,
        weak_net.occluded_enemy_leaks,
        weak_net.enemy_revealed_after_los_open
    );
    println!(
        "    mid_match_join={} ({} B), T+30 patch sched={:?} -> server={:?} / clients={:?}",
        weak_net.late_join_verified,
        weak_net.late_join_snapshot_bytes,
        weak_net.patch_scheduled_tick,
        weak_net.patch_activated_tick_server,
        weak_net.patch_activated_tick_clients
    );
    println!(
        "    DeterministicReplay bit-exact={} | sim_blake3={}.. | report_blake3={}..",
        weak_net.replay_bit_exact,
        &hex32(&weak_net.final_sim_blake3)[..16],
        &hex32(&weak_net.report_blake3)[..16]
    );
    println!("----------------------------------------------------------------");
    println!(
        "  [2] DeepMind CaMeL Director Audit   : {}",
        if camel_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "    Gate 1 [Typed Telemetry]          : approved={}",
        camel.gate1_typed_telemetry_patch_approved
    );
    println!(
        "    Gate 2 [CapabilityMask Grammar]   : injections_blocked={}, safe_hint_allowed={}",
        camel.gate2_prompt_injections_blocked, camel.gate2_safe_hint_allowed
    );
    println!(
        "    Gate 3 [Causal Memory <15 MiB]    : raw_text_rejected={}, bytes={} / {} (ok={})",
        camel.gate3_raw_text_rejected,
        camel.gate3_memory_bytes_after_stress,
        MAX_CAUSAL_MEMORY_BYTES,
        camel.gate3_under_15mb_cap
    );
    println!(
        "    Gate 4 [CoW Nav & 0ms Fallback]   : curtain={}us (<15000us), poison_fallback={}, l2_cheat_blocked={}, dos_fallback={}, base_nav_intact={}",
        camel.gate4_safe_curtain_elapsed_us,
        camel.gate4_poison_wall_fallback_triggered,
        camel.gate4_l2_ammo_cheat_blocked,
        camel.gate4_room_dos_fallback_triggered,
        camel.gate4_base_nav_unmutated
    );
    println!(
        "    5-Tier VRAM & 1 Tok/Frame<=1.5ms  : zero_mb_locked={}, mid_2200mb={}, high_6144mb={}, throttler_ok={}",
        camel.vram_zero_mb_tiers_locked,
        camel.vram_mid_tiers_2200mb_capped,
        camel.vram_high_tiers_6144mb_micro_chunked,
        camel.throttler_enforces_1_token_1500us
    );
    println!("    Audit Report BLAKE3               : {}", hex32(&camel.report_blake3));
    println!("----------------------------------------------------------------");

    if weak_net_ok && camel_ok {
        println!("  VERDICT: WEAK-NET RANGE & CAMEL AI SECURITY AUDIT 100% PASSED.");
        ExitCode::SUCCESS
    } else {
        eprintln!("  VERDICT: NET-RANGE / CAMEL SECURITY ASSERTION FAILED.");
        ExitCode::FAILURE
    }
}

/// Entry point for `nomos net-probe` — live OS loopback UDP multi-client authoritative probe.
pub fn run_net_probe(args: &[String]) -> ExitCode {
    if !args.is_empty() {
        eprintln!("Usage: nomos net-probe (takes no options)");
        return ExitCode::from(2);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        match nomos_net::run_live_udp_coop_range_verification() {
            Ok(r) => {
                let b3_hex: String = r
                    .final_sim_blake3
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                println!("================================================================");
                println!(" Nomos Net-Probe — Live OS Loopback UDP Authoritative Co-op Range");
                println!("================================================================");
                println!(
                    "  Server Socket       : {} (NMN2 v{})",
                    r.server_addr,
                    nomos_net::WIRE_PROTOCOL_VERSION
                );
                println!(
                    "  Ticks / Weak-Net    : {} ticks @ {}ms RTT / {}.{}% loss",
                    r.ticks_simulated,
                    r.rtt_ms,
                    r.packet_loss_permille / 10,
                    r.packet_loss_permille % 10
                );
                println!(
                    "  UDP Traffic         : tx={} rx={} datagrams ({} B)",
                    r.udp_datagrams_sent, r.udp_datagrams_received, r.udp_bytes_transferred
                );
                println!("  Corrupt Rejected    : {}", r.corrupt_packet_rejected);
                println!(
                    "  Anti-Wallhack Leaks : wire={} ram={} (revealed_after_open={})",
                    r.wire_wallhack_leaks, r.ram_wallhack_leaks, r.enemy_revealed_after_open
                );
                println!(
                    "  Prediction Rollback : rollbacks={} replayed_ticks={}",
                    r.client_rollbacks, r.client_replayed_ticks
                );
                println!(
                    "  Lag-Comp Sniper Hit : confirmed={} rewind={}ms",
                    r.lag_comp_hits_confirmed, r.lag_comp_rewind_ms
                );
                println!(
                    "  Mid-Match UDP Join  : {} chunks ({} B) in {}ms",
                    r.mid_join_chunks, r.mid_join_snapshot_bytes, r.mid_join_elapsed_ms
                );
                println!(
                    "  CaMeL AI Director   : injection_blocked={} tx#{} activated server={:?} clients={:?}",
                    r.camel_injection_blocked,
                    r.patch_tx_id,
                    r.patch_activated_tick_server,
                    r.patch_activated_tick_clients
                );
                println!(
                    "  Replay Bit-Exact    : {} (sim_blake3={})",
                    r.replay_bit_exact,
                    &b3_hex[..16]
                );
                println!("----------------------------------------------------------------");
                let ok = r.corrupt_packet_rejected
                    && r.wire_wallhack_leaks == 0
                    && r.ram_wallhack_leaks == 0
                    && r.enemy_revealed_after_open
                    && r.lag_comp_hits_confirmed >= 1
                    && r.camel_injection_blocked
                    && r.replay_bit_exact;
                if ok {
                    println!("  VERDICT: LIVE LOOPBACK UDP AUTHORITATIVE RANGE VERIFIED PASS.");
                    ExitCode::SUCCESS
                } else {
                    eprintln!("  VERDICT: LIVE LOOPBACK UDP RANGE CHECK FAILED.");
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!("[nomos net-probe] Verification failed: {err}");
                ExitCode::FAILURE
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        println!("nomos net-probe requires native OS UDP sockets.");
        ExitCode::SUCCESS
    }
}
