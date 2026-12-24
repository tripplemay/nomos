//! Deterministic spatial anomaly analyzer over resolved `.resolved.ron` scene lockfiles.
//!
//! Computes exact yaw-rotated world AABBs in `i128` micrometers using
//! [`nomos_world_ir::rotate_xz_um_by_yaw`] and classifies:
//! - [`SpatialAnomalyKind::CollisionPenetrationRed`]: two solid non-zero-volume entities whose
//!   world AABBs strictly overlap by `> 1 mm` (`1_000 μm`) on all three axes.
//! - [`SpatialAnomalyKind::FloatingGapOrange`]: a non-zero-volume entity floating more than `5 cm`
//!   (`50_000 μm`) above floor `y = 0`, unsupported underneath (`|self_min_y - other_max_y| <= 50_000`
//!   with XZ overlap), and not attached within `25 cm` (`250_000 μm`) of another entity's AABB.
//! - [`SpatialAnomalyKind::BlockedWalkwayPurple`]: actor/sentry entities whose horizontal walkway
//!   clearance corridor (`walkway_min_clearance_um`, default `1.0 m`) is intruded upon by an
//!   unrelated solid obstacle overlapping vertically.

use std::collections::BTreeSet;

use nomos_core::{WorldPos, MICROMETERS_PER_CENTIMETER, MICROMETERS_PER_METER, MICROMETERS_PER_MILLIMETER};
use nomos_ecs::EntityId;
use nomos_world_ir::{
    rotate_xz_um_by_yaw, IrValue, PrefabColliderSpec, ResolvedEntityRecord, ResolvedSceneLockfile,
};
use serde::{Deserialize, Serialize};

use crate::{SomEntityNode, SpatialAnomalyKind};

/// Default interpenetration tolerance (`1 mm = 1_000 μm`). Flush/stacked surfaces (`0 μm` overlap)
/// and micrometer yaw-rounding dust never trigger false positives.
pub const DEFAULT_PENETRATION_THRESHOLD_UM: i128 = MICROMETERS_PER_MILLIMETER as i128;

/// Default floor clearance tolerance (`5 cm = 50_000 μm`).
pub const DEFAULT_FLOATING_FLOOR_TOLERANCE_UM: i128 = 5 * (MICROMETERS_PER_CENTIMETER as i128);

/// Default vertical support contact tolerance (`5 cm = 50_000 μm`).
pub const DEFAULT_SUPPORT_VERTICAL_TOLERANCE_UM: i128 = 5 * (MICROMETERS_PER_CENTIMETER as i128);

/// Default socket/wall attachment proximity radius (`25 cm = 250_000 μm`).
pub const DEFAULT_ATTACHMENT_PROXIMITY_UM: i128 = 25 * (MICROMETERS_PER_CENTIMETER as i128);

/// Default horizontal walkway clearance margin for actor/sentry entities (`1.0 m = 1_000_000 μm`).
pub const DEFAULT_WALKWAY_MIN_CLEARANCE_UM: i128 = MICROMETERS_PER_METER as i128;

/// Configurable thresholds for [`analyze_spatial_anomalies_with_config`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialAnalysisConfig {
    pub penetration_threshold_um: i128,
    pub floating_floor_tolerance_um: i128,
    pub support_vertical_tolerance_um: i128,
    pub attachment_proximity_um: i128,
    pub walkway_min_clearance_um: i128,
}

impl Default for SpatialAnalysisConfig {
    fn default() -> Self {
        Self {
            penetration_threshold_um: DEFAULT_PENETRATION_THRESHOLD_UM,
            floating_floor_tolerance_um: DEFAULT_FLOATING_FLOOR_TOLERANCE_UM,
            support_vertical_tolerance_um: DEFAULT_SUPPORT_VERTICAL_TOLERANCE_UM,
            attachment_proximity_um: DEFAULT_ATTACHMENT_PROXIMITY_UM,
            walkway_min_clearance_um: DEFAULT_WALKWAY_MIN_CLEARANCE_UM,
        }
    }
}

/// Overflow-free world-space axis-aligned bounding box in `i128` micrometers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldAabbUm {
    pub min_um: [i128; 3],
    pub max_um: [i128; 3],
}

impl WorldAabbUm {
    /// Computes the exact yaw-rotated world AABB of `rec` using [`rotate_xz_um_by_yaw`].
    pub fn from_record(rec: &ResolvedEntityRecord) -> Self {
        let [min_x_l, min_y_l, min_z_l] = rec.bounds_um.min_um;
        let [max_x_l, max_y_l, max_z_l] = rec.bounds_um.max_um;
        let corners = [
            [min_x_l, 0, min_z_l],
            [min_x_l, 0, max_z_l],
            [max_x_l, 0, min_z_l],
            [max_x_l, 0, max_z_l],
        ];

        let wx = i128::from(rec.world_pos.0.x);
        let wy = i128::from(rec.world_pos.0.y);
        let wz = i128::from(rec.world_pos.0.z);

        let mut min_x = i128::MAX;
        let mut max_x = i128::MIN;
        let mut min_z = i128::MAX;
        let mut max_z = i128::MIN;

        for corner in corners {
            let rot = rotate_xz_um_by_yaw(corner, rec.yaw_micro_rad);
            let px = wx + i128::from(rot[0]);
            let pz = wz + i128::from(rot[2]);
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_z = min_z.min(pz);
            max_z = max_z.max(pz);
        }

        Self {
            min_um: [min_x, wy + i128::from(min_y_l), min_z],
            max_um: [max_x, wy + i128::from(max_y_l), max_z],
        }
    }

    /// Returns `true` iff any axis has non-positive extent.
    #[inline]
    pub const fn is_zero_volume(self) -> bool {
        self.min_um[0] >= self.max_um[0]
            || self.min_um[1] >= self.max_um[1]
            || self.min_um[2] >= self.max_um[2]
    }

    /// Exact integer midpoint clamped into `i64` [`WorldPos`] micrometers.
    #[inline]
    pub fn center_world_pos(self) -> WorldPos {
        let mid = |a: i128, b: i128| -> i64 {
            let m = a + (b - a) / 2;
            m.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
        };
        WorldPos::from_micrometers(
            mid(self.min_um[0], self.max_um[0]),
            mid(self.min_um[1], self.max_um[1]),
            mid(self.min_um[2], self.max_um[2]),
        )
    }

    /// Per-axis overlap in micrometers (`> 0` iff strictly overlapping on that axis).
    #[inline]
    pub fn axis_overlap_um(self, other: Self, axis: usize) -> i128 {
        self.max_um[axis].min(other.max_um[axis]) - self.min_um[axis].max(other.min_um[axis])
    }

    /// Returns `true` iff XZ footprints strictly overlap.
    #[inline]
    pub fn overlaps_xz(self, other: Self) -> bool {
        self.axis_overlap_um(other, 0) > 0 && self.axis_overlap_um(other, 2) > 0
    }

    /// Returns `true` iff the 3D Euclidean distance between this AABB and `other` is `<= max_dist_um`.
    #[inline]
    pub fn within_distance_um(self, other: Self, max_dist_um: i128) -> bool {
        if max_dist_um < 0 {
            return false;
        }
        let gap = |axis: usize| -> i128 {
            (self.min_um[axis] - other.max_um[axis])
                .max(other.min_um[axis] - self.max_um[axis])
                .max(0)
        };
        let gx = gap(0);
        let gy = gap(1);
        let gz = gap(2);
        if gx > max_dist_um || gy > max_dist_um || gz > max_dist_um {
            return false;
        }
        // Safe from i128 overflow for any realistic proximity threshold (<= 10^15 μm).
        let gx2 = gx.saturating_mul(gx);
        let gy2 = gy.saturating_mul(gy);
        let gz2 = gz.saturating_mul(gz);
        let limit2 = max_dist_um.saturating_mul(max_dist_um);
        gx2.saturating_add(gy2).saturating_add(gz2) <= limit2
    }

    /// Returns `true` iff `pos` lies on or inside this world AABB (inclusive).
    #[inline]
    pub fn contains_world_pos(self, pos: WorldPos) -> bool {
        let px = i128::from(pos.0.x);
        let py = i128::from(pos.0.y);
        let pz = i128::from(pos.0.z);
        px >= self.min_um[0]
            && px <= self.max_um[0]
            && py >= self.min_um[1]
            && py <= self.max_um[1]
            && pz >= self.min_um[2]
            && pz <= self.max_um[2]
    }
}

/// Directed/undirected spatial relationship edge exported in `spatial_hypergraph.json`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SpatialHypergraphEdge {
    pub from_badge_id: u32,
    pub to_badge_id: u32,
    pub relation: String,
}

/// Complete deterministic geometry & anomaly record for a single scene entity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnalyzedEntity {
    pub som_badge_id: u32,
    pub entity_id: EntityId,
    pub ir_node_id: String,
    pub prefab_uri: String,
    pub world_pos: WorldPos,
    pub yaw_micro_rad: i32,
    pub world_aabb: WorldAabbUm,
    pub oriented_xz_corners_um: [[i128; 2]; 4],
    pub has_collider: bool,
    pub is_actor: bool,
    pub anomalies: Vec<SpatialAnomalyKind>,
}

impl AnalyzedEntity {
    /// Converts this record into the public [`SomEntityNode`] hypergraph node contract.
    pub fn to_som_node(&self) -> SomEntityNode {
        SomEntityNode {
            som_badge_id: self.som_badge_id,
            entity_id: self.entity_id,
            ir_node_id: self.ir_node_id.clone(),
            world_pos: self.world_pos,
            yaw_micro_rad: self.yaw_micro_rad,
            anomalies: self.anomalies.clone(),
        }
    }
}

/// Full output of deterministic scene spatial analysis (entities + spatial hypergraph edges).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneSpatialReport {
    pub entities: Vec<AnalyzedEntity>,
    pub edges: Vec<SpatialHypergraphEdge>,
}

/// Computes deterministic oriented XZ footprint corners in CCW order (`i128` micrometers).
pub fn oriented_xz_footprint_um(rec: &ResolvedEntityRecord) -> [[i128; 2]; 4] {
    let [min_x, _, min_z] = rec.bounds_um.min_um;
    let [max_x, _, max_z] = rec.bounds_um.max_um;
    let local_corners = [
        [min_x, 0, min_z],
        [max_x, 0, min_z],
        [max_x, 0, max_z],
        [min_x, 0, max_z],
    ];
    let wx = i128::from(rec.world_pos.0.x);
    let wz = i128::from(rec.world_pos.0.z);
    let mut out = [[0_i128; 2]; 4];
    for (dst, corner) in out.iter_mut().zip(local_corners) {
        let rot = rotate_xz_um_by_yaw(corner, rec.yaw_micro_rad);
        *dst = [wx + i128::from(rot[0]), wz + i128::from(rot[2])];
    }
    out
}

/// Determines whether a resolved entity represents a bipedal/capsule actor subject to walkway checks.
#[inline]
fn actor_walkway_clearance_um(
    rec: &ResolvedEntityRecord,
    config: &SpatialAnalysisConfig,
) -> Option<i128> {
    if let Some(IrValue::IntMicrometers(custom_um)) = rec.merged_fields.get("walkway_min_clearance_um")
    {
        return (*custom_um > 0).then_some(i128::from(*custom_um));
    }
    if matches!(rec.collider, Some(PrefabColliderSpec::Capsule { .. }))
        && config.walkway_min_clearance_um > 0
    {
        return Some(config.walkway_min_clearance_um);
    }
    None
}

/// Analyzes every entity in `lockfile` using [`SpatialAnalysisConfig::default`] and returns
/// deterministic [`SomEntityNode`] records (1-based `som_badge_id`).
pub fn analyze_spatial_anomalies(lockfile: &ResolvedSceneLockfile) -> Vec<SomEntityNode> {
    analyze_spatial_anomalies_with_config(lockfile, &SpatialAnalysisConfig::default())
}

/// Analyzes every entity in `lockfile` using custom thresholds and returns deterministic
/// [`SomEntityNode`] records.
pub fn analyze_spatial_anomalies_with_config(
    lockfile: &ResolvedSceneLockfile,
    config: &SpatialAnalysisConfig,
) -> Vec<SomEntityNode> {
    analyze_scene_report(lockfile, config)
        .entities
        .iter()
        .map(AnalyzedEntity::to_som_node)
        .collect()
}

/// Computes full geometry, anomaly classifications, and spatial hypergraph edges for `lockfile`.
pub fn analyze_scene_report(
    lockfile: &ResolvedSceneLockfile,
    config: &SpatialAnalysisConfig,
) -> SceneSpatialReport {
    let count = lockfile.entities.len();
    let mut anomaly_sets: Vec<BTreeSet<SpatialAnomalyKind>> =
        vec![BTreeSet::new(); count];
    let mut edges: BTreeSet<SpatialHypergraphEdge> = BTreeSet::new();

    let aabbs: Vec<WorldAabbUm> = lockfile
        .entities
        .iter()
        .map(WorldAabbUm::from_record)
        .collect();
    let non_zero: Vec<bool> = lockfile
        .entities
        .iter()
        .enumerate()
        .map(|(idx, rec)| !rec.bounds_um.is_zero_volume() && !aabbs[idx].is_zero_volume())
        .collect();
    let has_collider: Vec<bool> = lockfile
        .entities
        .iter()
        .map(|rec| rec.collider.is_some())
        .collect();
    let actor_clearance: Vec<Option<i128>> = lockfile
        .entities
        .iter()
        .map(|rec| actor_walkway_clearance_um(rec, config))
        .collect();

    // 1. CollisionPenetrationRed: strict overlap > penetration_threshold_um on X, Y, Z
    // between two non-zero-volume solid-collider entities.
    for i in 0..count {
        if !non_zero[i] || !has_collider[i] {
            continue;
        }
        for j in (i + 1)..count {
            if !non_zero[j] || !has_collider[j] {
                continue;
            }
            let ox = aabbs[i].axis_overlap_um(aabbs[j], 0);
            let oy = aabbs[i].axis_overlap_um(aabbs[j], 1);
            let oz = aabbs[i].axis_overlap_um(aabbs[j], 2);
            if ox > config.penetration_threshold_um
                && oy > config.penetration_threshold_um
                && oz > config.penetration_threshold_um
            {
                anomaly_sets[i].insert(SpatialAnomalyKind::CollisionPenetrationRed);
                anomaly_sets[j].insert(SpatialAnomalyKind::CollisionPenetrationRed);
                edges.insert(SpatialHypergraphEdge {
                    from_badge_id: (i as u32) + 1,
                    to_badge_id: (j as u32) + 1,
                    relation: "penetrates".to_owned(),
                });
            }
        }
    }

    // 2. FloatingGapOrange: bottom world_min_y > 5cm AND unsupported underneath AND not attached
    // within 25cm of any other entity's AABB.
    for i in 0..count {
        if !non_zero[i] {
            continue;
        }
        let a = aabbs[i];
        if a.min_um[1] <= config.floating_floor_tolerance_um {
            continue;
        }

        let mut supported_by: Option<u32> = None;
        let mut attached_to: Option<u32> = None;

        for j in 0..count {
            if i == j || !non_zero[j] {
                continue;
            }
            let b = aabbs[j];
            let vert_gap = (a.min_um[1] - b.max_um[1]).abs();
            if vert_gap <= config.support_vertical_tolerance_um && a.overlaps_xz(b) {
                supported_by.get_or_insert((j as u32) + 1);
                edges.insert(SpatialHypergraphEdge {
                    from_badge_id: (i as u32) + 1,
                    to_badge_id: (j as u32) + 1,
                    relation: "supported_by".to_owned(),
                });
            } else if a.within_distance_um(b, config.attachment_proximity_um) {
                attached_to.get_or_insert((j as u32) + 1);
                edges.insert(SpatialHypergraphEdge {
                    from_badge_id: (i as u32) + 1,
                    to_badge_id: (j as u32) + 1,
                    relation: "attached_to".to_owned(),
                });
            }
        }

        if supported_by.is_none() && attached_to.is_none() {
            anomaly_sets[i].insert(SpatialAnomalyKind::FloatingGapOrange);
        }
    }

    // 3. BlockedWalkwayPurple: check actor/sentry entities against nearby solid obstacles within
    // walkway_min_clearance_um while strictly overlapping vertically (> penetration_threshold_um).
    for i in 0..count {
        let Some(clearance) = actor_clearance[i] else {
            continue;
        };
        if !non_zero[i] {
            continue;
        }
        let a = aabbs[i];
        let expanded_a = WorldAabbUm {
            min_um: [a.min_um[0] - clearance, a.min_um[1], a.min_um[2] - clearance],
            max_um: [a.max_um[0] + clearance, a.max_um[1], a.max_um[2] + clearance],
        };

        for j in 0..count {
            if i == j || !non_zero[j] || !has_collider[j] {
                continue;
            }
            let b = aabbs[j];
            let oy = a.axis_overlap_um(b, 1);
            if oy <= config.penetration_threshold_um {
                continue;
            }
            if expanded_a.overlaps_xz(b) {
                anomaly_sets[i].insert(SpatialAnomalyKind::BlockedWalkwayPurple);
                anomaly_sets[j].insert(SpatialAnomalyKind::BlockedWalkwayPurple);
                edges.insert(SpatialHypergraphEdge {
                    from_badge_id: (j as u32) + 1,
                    to_badge_id: (i as u32) + 1,
                    relation: "blocks_walkway".to_owned(),
                });
            }
        }
    }

    let entities = lockfile
        .entities
        .iter()
        .enumerate()
        .map(|(idx, rec)| AnalyzedEntity {
            som_badge_id: (idx as u32) + 1,
            entity_id: EntityId::new(idx as u32, 1),
            ir_node_id: rec.id.clone(),
            prefab_uri: rec.prefab.0.clone(),
            world_pos: rec.world_pos,
            yaw_micro_rad: rec.yaw_micro_rad,
            world_aabb: aabbs[idx],
            oriented_xz_corners_um: oriented_xz_footprint_um(rec),
            has_collider: has_collider[idx],
            is_actor: actor_clearance[idx].is_some(),
            anomalies: anomaly_sets[idx].iter().copied().collect(),
        })
        .collect();

    SceneSpatialReport {
        entities,
        edges: edges.into_iter().collect(),
    }
}
