#![forbid(unsafe_code)]
//! `nomos_mcp` — 4-in-1 `3D-SoM` / `UI-SoM` Spatial Visual Grounding & Director Anchor Bridge.
//!
//! Standardizes the multimodal inspection payload consumed by build-time coding agents (AGY /
//! Claude Code / Codex):
//! 1. Roof-off orthographic metric-grid top-down view (with compass & `-Z` forward arrows),
//! 2. Perspective `[#ID]` Set-of-Mark badge overlay,
//! 3. Automated spatial anomaly heatmap (`PenetrationRed`, `FloatingOrange`, `BlockedWalkwayPurple`),
//! 4. Orthographic side-elevation height ruler + Spatial Hypergraph JSON.

pub mod anomaly;
pub mod canvas;
pub mod raycast;
pub mod som;
pub mod studio_qc;
pub mod ui_som;

use nomos_core::{Tick, WorldPos};
use nomos_ecs::EntityId;
use nomos_ui::UiSomDiagnostic;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use anomaly::{
    analyze_scene_report, analyze_spatial_anomalies, analyze_spatial_anomalies_with_config,
    oriented_xz_footprint_um, AnalyzedEntity, SceneSpatialReport, SpatialAnalysisConfig,
    SpatialHypergraphEdge, WorldAabbUm, DEFAULT_ATTACHMENT_PROXIMITY_UM,
    DEFAULT_FLOATING_FLOOR_TOLERANCE_UM, DEFAULT_PENETRATION_THRESHOLD_UM,
    DEFAULT_SUPPORT_VERTICAL_TOLERANCE_UM, DEFAULT_WALKWAY_MIN_CLEARANCE_UM,
};
pub use canvas::{PixelRect, Rgba8, RgbaCanvas};
pub use raycast::{
    project_world_pos_to_pixel, raycast_select_entity, unproject_pixel_ray_dir,
    DEFAULT_PERSPECTIVE_Z_FAR, DEFAULT_PERSPECTIVE_Z_NEAR,
};
pub use som::{inspect_scene, inspect_scene_with_options, SomCameraParams};
pub use studio_qc::*;
pub use ui_som::{inspect_ui, UiWidgetProbe};

/// Errors produced by `nomos_mcp` rendering, I/O, or inspection routines.
#[derive(Debug, Error)]
pub enum McpError {
    #[error("invalid canvas dimensions: {width}x{height}")]
    InvalidCanvasDimensions { width: u32, height: u32 },
    #[error("invalid RGBA8 buffer length: expected {expected} bytes, got {actual}")]
    InvalidBufferLength { expected: usize, actual: usize },
    #[error("I/O error: {0}")]
    Io(String),
    #[error("PNG encode error: {0}")]
    Png(String),
}

/// Spatial anomaly classification rendered onto the `3D-SoM` diagnostic heatmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpatialAnomalyKind {
    /// Mesh / collider interpenetration (Red).
    CollisionPenetrationRed,
    /// Unintended floating gap above support surface (Orange).
    FloatingGapOrange,
    /// Navigation walkway clearance violation (Purple).
    BlockedWalkwayPurple,
}

/// Single `[#ID]` Set-of-Mark spatial hypergraph node exported by `inspect_scene`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SomEntityNode {
    pub som_badge_id: u32,
    pub entity_id: EntityId,
    pub ir_node_id: String,
    pub world_pos: WorldPos,
    pub yaw_micro_rad: i32,
    pub anomalies: Vec<SpatialAnomalyKind>,
}

/// 4-in-1 `inspect_scene` diagnostic bundle metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectSceneBundle {
    pub captured_at_tick: Tick,
    pub ortho_topdown_grid_image_path: String,
    pub perspective_som_badge_image_path: String,
    pub anomaly_heatmap_image_path: String,
    pub side_elevation_ruler_image_path: String,
    #[serde(default)]
    pub som_4in1_composite_image_path: String,
    #[serde(default)]
    pub spatial_hypergraph_json_path: String,
    pub spatial_hypergraph: Vec<SomEntityNode>,
    pub ui_diagnostics: Vec<UiSomDiagnostic>,
}

/// Interactive human-director Spacebar-pause mouse raycast selection anchor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectorSpatialAnchor {
    pub paused_at_tick: Tick,
    pub selected_som_badge_id: u32,
    pub selected_entity: EntityId,
    pub hit_world_pos: WorldPos,
    pub director_note: String,
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use nomos_core::{Tick, WorldPos, MICROMETERS_PER_METER};
    use nomos_rhi::{SceneRenderSnapshot, SlangCompiler};
    use nomos_world_ir::{
        resolve_scene_directory, BoundsUm, PrefabColliderSpec, PrefabRef, ResolvedEntityRecord,
        ResolvedSceneLockfile,
    };

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_qinghe_m01() -> ResolvedSceneLockfile {
        let scene_dir = workspace_root().join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");
        resolve_scene_directory(&scene_dir).expect("resolve Qinghe M01 scene")
    }

    fn render_live_perspective_frame(
        lockfile: &ResolvedSceneLockfile,
        width: u32,
        height: u32,
    ) -> nomos_rhi::RenderedFrame {
        let slang_path = workspace_root().join("shaders/pbr_basic.slang");
        let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&slang_path)
            .expect("compile Slang shaders");
        let snapshot = SceneRenderSnapshot::from_resolved_scene(lockfile, width, height);

        #[cfg(target_os = "macos")]
        {
            let metal = nomos_rhi::MetalBackend::new_headless().expect("init Metal backend");
            metal
                .render_scene(&shaders, &snapshot)
                .expect("Metal live render")
        }
        #[cfg(not(target_os = "macos"))]
        {
            let wgpu = nomos_rhi::WgpuBackend::new_headless().expect("init Wgpu backend");
            wgpu.render_scene(&shaders, &snapshot)
                .expect("Wgpu live render")
        }
    }

    #[test]
    fn test_1_inspect_scene_qinghe_m01_live_rhi_zero_false_positives() {
        let lockfile = load_qinghe_m01();
        let panel_w = 560_u32;
        let panel_h = 360_u32;
        let frame = render_live_perspective_frame(&lockfile, panel_w, panel_h);

        let out_dir = workspace_root().join("target/nomos_preview/m01_som_bundle");
        let bundle = inspect_scene(
            &lockfile,
            Tick(120),
            &out_dir,
            panel_w,
            panel_h,
            Some(&frame),
        )
        .expect("generate 4-in-1 3D-SoM bundle");

        assert_eq!(bundle.captured_at_tick, Tick(120));
        assert_eq!(bundle.spatial_hypergraph.len(), lockfile.entities.len());

        // Assert ALL 5 PNGs + spatial_hypergraph.json exist and are non-empty.
        for path_str in [
            &bundle.ortho_topdown_grid_image_path,
            &bundle.perspective_som_badge_image_path,
            &bundle.anomaly_heatmap_image_path,
            &bundle.side_elevation_ruler_image_path,
            &bundle.som_4in1_composite_image_path,
            &bundle.spatial_hypergraph_json_path,
        ] {
            let meta = fs::metadata(path_str)
                .unwrap_or_else(|e| panic!("missing expected output {path_str}: {e}"));
            assert!(meta.len() > 256, "output {path_str} unexpectedly tiny: {}", meta.len());
        }

        // Verify Qinghe M01 baseline has ZERO false-positive anomalies!
        let anomalous_nodes: Vec<_> = bundle
            .spatial_hypergraph
            .iter()
            .filter(|n| !n.anomalies.is_empty())
            .collect();
        assert!(
            anomalous_nodes.is_empty(),
            "Qinghe M01 baseline must have 0 false-positive anomalies, found: {anomalous_nodes:?}"
        );

        // Verify deterministic hypergraph JSON contains all entities and zero anomalies.
        let json_text =
            fs::read_to_string(&bundle.spatial_hypergraph_json_path).expect("read hypergraph json");
        assert!(json_text.contains("\"scene_id\": \"qinghe_1122_m01_relay_night_raid\""));
        assert!(json_text.contains("\"watchtower_east\""));
        assert!(json_text.contains("\"jin_gate_sentry\""));
        assert!(json_text.contains("\"collision_penetration_red\": 0"));
        assert!(json_text.contains("\"floating_gap_orange\": 0"));
        assert!(json_text.contains("\"blocked_walkway_purple\": 0"));

        // Publish canonical preview copy at target/nomos_preview/som_4in1_panel.png.
        let preview_copy = workspace_root().join("target/nomos_preview/som_4in1_panel.png");
        fs::copy(&bundle.som_4in1_composite_image_path, &preview_copy)
            .expect("copy som_4in1_panel.png to target/nomos_preview");
        assert!(fs::metadata(&preview_copy).expect("preview metadata").len() > 1024);
    }

    #[test]
    fn test_2_detects_collision_penetration_floating_gap_and_blocked_walkway() {
        let mut lockfile = load_qinghe_m01();

        // Inject 1: Overlapping crate penetrating supply_crate_01 at (-9.05m, 0.5m, -12.0m) by 0.7m.
        let penetrating_crate = ResolvedEntityRecord {
            id: "injected_penetrating_crate".to_owned(),
            prefab: PrefabRef("cas://qinghe_1122/supply_crate_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(-9_350_000, 500_000, -12_000_000),
            cell_id: WorldPos::from_micrometers(-9_350_000, 500_000, -12_000_000).cell_id(),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-500_000, -500_000, -500_000],
                max_um: [500_000, 500_000, 500_000],
            },
            merged_fields: std::collections::BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [500_000, 500_000, 500_000],
            }),
        };

        // Inject 2: Intentionally floating crate suspended at y = 3.0m in mid-air (x = 4m, z = -6m).
        let floating_crate = ResolvedEntityRecord {
            id: "injected_floating_crate".to_owned(),
            prefab: PrefabRef("cas://qinghe_1122/supply_crate_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(
                4 * MICROMETERS_PER_METER,
                3_500_000, // bottom = 3.0m above ground
                -6 * MICROMETERS_PER_METER,
            ),
            cell_id: WorldPos::from_meters_i64(4, 3, -6).unwrap().cell_id(),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-500_000, -500_000, -500_000],
                max_um: [500_000, 500_000, 500_000],
            },
            merged_fields: std::collections::BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [500_000, 500_000, 500_000],
            }),
        };

        // Inject 3: Crate blocking jin_gate_sentry's 1.0m walkway corridor without colliding (0.4m gap).
        let walkway_blocker = ResolvedEntityRecord {
            id: "injected_walkway_blocker".to_owned(),
            prefab: PrefabRef("cas://qinghe_1122/supply_crate_v1".to_owned()),
            world_pos: WorldPos::from_micrometers(3_250_000, 500_000, -15_000_000),
            cell_id: WorldPos::from_micrometers(3_250_000, 500_000, -15_000_000).cell_id(),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-500_000, -500_000, -500_000],
                max_um: [500_000, 500_000, 500_000],
            },
            merged_fields: std::collections::BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [500_000, 500_000, 500_000],
            }),
        };

        lockfile.entities.push(penetrating_crate);
        lockfile.entities.push(floating_crate);
        lockfile.entities.push(walkway_blocker);
        lockfile.resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&lockfile.entities);

        let nodes = analyze_spatial_anomalies(&lockfile);
        let by_id = |id: &str| {
            nodes
                .iter()
                .find(|n| n.ir_node_id == id)
                .unwrap_or_else(|| panic!("missing node {id}"))
        };

        assert!(
            by_id("injected_penetrating_crate")
                .anomalies
                .contains(&SpatialAnomalyKind::CollisionPenetrationRed),
            "overlapping crate must trigger CollisionPenetrationRed"
        );
        assert!(
            by_id("supply_crate_01")
                .anomalies
                .contains(&SpatialAnomalyKind::CollisionPenetrationRed),
            "supply_crate_01 must also trigger CollisionPenetrationRed"
        );
        assert_eq!(
            by_id("injected_floating_crate").anomalies,
            vec![SpatialAnomalyKind::FloatingGapOrange],
            "mid-air crate at y=3.0m must trigger FloatingGapOrange"
        );
        assert!(
            by_id("jin_gate_sentry")
                .anomalies
                .contains(&SpatialAnomalyKind::BlockedWalkwayPurple),
            "jin_gate_sentry must trigger BlockedWalkwayPurple"
        );
        assert!(
            by_id("injected_walkway_blocker")
                .anomalies
                .contains(&SpatialAnomalyKind::BlockedWalkwayPurple),
            "walkway blocker must trigger BlockedWalkwayPurple"
        );
        // Unrelated stacked/mounted baseline entities must remain clean!
        assert!(by_id("watchtower_lantern").anomalies.is_empty());
        assert!(by_id("watchtower_archer").anomalies.is_empty());
        assert!(by_id("ammo_chest_01").anomalies.is_empty());

        // Also exercise wireframe fallback + anomaly heatmap rendering path cleanly.
        let out_dir = workspace_root().join("target/nomos_preview/m01_injected_anomalies");
        let bundle = inspect_scene(&lockfile, Tick(121), &out_dir, 400, 260, None)
            .expect("render injected anomaly panel with wireframe fallback");
        assert!(fs::metadata(&bundle.som_4in1_composite_image_path)
            .expect("injected composite")
            .len()
            > 1024);
    }

    #[test]
    fn test_3_raycast_select_entity_hits_watchtower_east_and_jin_gate_sentry() {
        let lockfile = load_qinghe_m01();
        let cam = SomCameraParams::default();
        let width = 640_u32;
        let height = 360_u32;

        for (target_id, note) in [
            ("watchtower_east", "Shift watchtower 2m west and add extra torch"),
            ("jin_gate_sentry", "Widen gate sentry patrol corridor"),
        ] {
            let (idx, rec) = lockfile
                .entities
                .iter()
                .enumerate()
                .find(|(_, e)| e.id == target_id)
                .expect("target entity exists");
            let expected_badge = (idx as u32) + 1;
            let expected_entity = EntityId::new(idx as u32, 1);
            let aabb = WorldAabbUm::from_record(rec);
            let center = aabb.center_world_pos();

            let (px, py, ndc_z) = project_world_pos_to_pixel(
                center,
                cam.camera_origin,
                cam.camera_target,
                cam.fov_y_rad,
                width,
                height,
            )
            .unwrap_or_else(|| panic!("{target_id} must project inside camera frustum"));
            assert!((0.0..=1.0).contains(&ndc_z));

            let anchor = raycast_select_entity(
                &lockfile,
                cam.camera_origin,
                cam.camera_target,
                cam.fov_y_rad,
                width,
                height,
                px,
                py,
                Tick(240),
                note,
            )
            .unwrap_or_else(|| panic!("raycast must hit {target_id} at ({px}, {py})"));

            assert_eq!(anchor.paused_at_tick, Tick(240));
            assert_eq!(anchor.selected_som_badge_id, expected_badge);
            assert_eq!(anchor.selected_entity, expected_entity);
            assert_eq!(anchor.director_note, note);
            assert!(
                aabb.contains_world_pos(anchor.hit_world_pos),
                "hit_world_pos {:?} must lie on/inside {:?} for {target_id}",
                anchor.hit_world_pos,
                aabb
            );
        }

        // Aiming into empty sky at top-left pixel must return None.
        let sky_hit = raycast_select_entity(
            &lockfile,
            cam.camera_origin,
            cam.camera_target,
            cam.fov_y_rad,
            width,
            height,
            2.0,
            2.0,
            Tick(240),
            "sky miss",
        );
        assert!(sky_hit.is_none(), "sky corner raycast should miss all entities");
    }

    #[test]
    fn test_4_inspect_ui_detects_cjk_overflow_and_unreachable_focus() {
        let cjk_title = "清河驿夜袭：战术潜行弹药补给与哨塔警戒状态总览";
        let cjk_text_width = UiWidgetProbe::estimate_text_width_px(cjk_title, 18);
        assert!(cjk_text_width > 240);

        let probes = vec![
            // Healthy widget: fits comfortably and focus is reachable.
            UiWidgetProbe {
                som_badge_id: 1,
                widget_key: "hud.ammo_counter".to_owned(),
                rect_x_px: 16,
                rect_y_px: 16,
                rect_width_px: 160,
                rect_height_px: 32,
                text_width_px: UiWidgetProbe::estimate_text_width_px("弹药 30/30", 16),
                text_height_px: 18,
                focusable: true,
                focus_reachable: true,
            },
            // Defect 1: CJK text overflows its container rect width.
            UiWidgetProbe {
                som_badge_id: 2,
                widget_key: "hud.mission_banner_cjk".to_owned(),
                rect_x_px: 16,
                rect_y_px: 56,
                rect_width_px: 200,
                rect_height_px: 28,
                text_width_px: cjk_text_width,
                text_height_px: 20,
                focusable: false,
                focus_reachable: false,
            },
            // Defect 2: Focusable button unreachable via gamepad/keyboard focus tree.
            UiWidgetProbe {
                som_badge_id: 3,
                widget_key: "pause_menu.orphan_abort_btn".to_owned(),
                rect_x_px: 400,
                rect_y_px: 300,
                rect_width_px: 180,
                rect_height_px: 40,
                text_width_px: UiWidgetProbe::estimate_text_width_px("撤离任务", 16),
                text_height_px: 18,
                focusable: true,
                focus_reachable: false,
            },
        ];

        let diagnostics = inspect_ui(&probes);
        assert_eq!(diagnostics.len(), 2);

        assert_eq!(diagnostics[0].som_badge_id, 2);
        assert_eq!(diagnostics[0].widget_key, "hud.mission_banner_cjk");
        assert_eq!(diagnostics[0].text_overflow_px, cjk_text_width - 200);
        assert!(diagnostics[0].focus_reachable);

        assert_eq!(diagnostics[1].som_badge_id, 3);
        assert_eq!(diagnostics[1].widget_key, "pause_menu.orphan_abort_btn");
        assert_eq!(diagnostics[1].text_overflow_px, 0);
        assert!(!diagnostics[1].focus_reachable);
    }

    #[test]
    fn test_5_inspect_scene_is_bit_deterministic_and_raycast_handles_large_world_coords() {
        let lockfile = load_qinghe_m01();
        let out_a = workspace_root().join("target/nomos_preview/m01_det_a");
        let out_b = workspace_root().join("target/nomos_preview/m01_det_b");

        let bundle_a = inspect_scene(&lockfile, Tick(77), &out_a, 320, 200, None)
            .expect("first deterministic inspect_scene");
        let bundle_b = inspect_scene(&lockfile, Tick(77), &out_b, 320, 200, None)
            .expect("second deterministic inspect_scene");

        assert_eq!(
            fs::read(&bundle_a.som_4in1_composite_image_path).unwrap(),
            fs::read(&bundle_b.som_4in1_composite_image_path).unwrap(),
            "4-in-1 PNG composite must be bit-for-bit identical across runs"
        );
        assert_eq!(
            bundle_a.spatial_hypergraph, bundle_b.spatial_hypergraph,
            "Spatial hypergraph nodes must match exactly"
        );

        // Large-world (5,000 km offset) camera-relative raycast must have zero f32 jitter!
        let offset_5000km = 5_000_000 * MICROMETERS_PER_METER;
        let far_cam = WorldPos::from_micrometers(offset_5000km + 10_000_000, 6_000_000, -offset_5000km + 10_000_000);
        let far_target = WorldPos::from_micrometers(offset_5000km, 1_000_000, -offset_5000km);
        let far_crate = ResolvedEntityRecord {
            id: "far_outpost_crate".to_owned(),
            prefab: PrefabRef("cas://test/crate".to_owned()),
            world_pos: far_target,
            cell_id: far_target.cell_id(),
            yaw_micro_rad: 0,
            bounds_um: BoundsUm {
                min_um: [-500_000, -500_000, -500_000],
                max_um: [500_000, 500_000, 500_000],
            },
            merged_fields: std::collections::BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [500_000, 500_000, 500_000],
            }),
        };
        let far_lock = ResolvedSceneLockfile {
            format_version: ResolvedSceneLockfile::FORMAT_VERSION,
            scene_id: "far_world_5000km".to_owned(),
            anchor_cell: far_target.cell_id(),
            source_blake3: "0".repeat(64),
            resolved_blake3: ResolvedSceneLockfile::compute_resolved_blake3(std::slice::from_ref(&far_crate)),
            entities: vec![far_crate],
        };
        let (px, py, _) = project_world_pos_to_pixel(far_target, far_cam, far_target, 0.85, 640, 360)
            .expect("far crate projects cleanly");
        let anchor = raycast_select_entity(
            &far_lock,
            far_cam,
            far_target,
            0.85,
            640,
            360,
            px,
            py,
            Tick(500),
            "5000km LWC raycast check",
        )
        .expect("far crate raycast hit");
        assert_eq!(anchor.selected_som_badge_id, 1);
        assert!(WorldAabbUm::from_record(&far_lock.entities[0]).contains_world_pos(anchor.hit_world_pos));
    }
}
