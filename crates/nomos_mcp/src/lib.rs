#![forbid(unsafe_code)]
//! `nomos_mcp` — 4-in-1 `3D-SoM` / `UI-SoM` Spatial Visual Grounding & Director Anchor Bridge.
//!
//! Standardizes the multimodal inspection payload consumed by build-time coding agents (AGY /
//! Claude Code / Codex):
//! 1. Roof-off orthographic metric-grid top-down view (with compass & `-Z` forward arrows),
//! 2. Perspective `[#ID]` Set-of-Mark badge overlay,
//! 3. Automated spatial anomaly heatmap (`PenetrationRed`, `FloatingOrange`, `BlockedWalkwayPurple`),
//! 4. Orthographic side-elevation height ruler + Spatial Hypergraph JSON.

use nomos_core::{Tick, WorldPos};
use nomos_ecs::EntityId;
use nomos_ui::UiSomDiagnostic;
use serde::{Deserialize, Serialize};

/// Spatial anomaly classification rendered onto the `3D-SoM` diagnostic heatmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
