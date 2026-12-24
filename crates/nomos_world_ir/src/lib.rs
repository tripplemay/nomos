#![forbid(unsafe_code)]
//! `nomos_world_ir` — Semantic Relational Spatial RON Intermediate Representation.
//!
//! Architectural Laws Enforced:
//! 1. **PrefabRef Differential Overrides**: Scenes reference content-addressed prefabs
//!    (`cas://...`) and store only sparse field overrides (`BTreeMap<String, IrValue>`).
//! 2. **Zero Raw Quaternions**: [`PlacementExpr`] expresses all placement and orientation via
//!    semantic relational spatial constraints (`BevGrid`, `SnapToSocket`, `OnFloor`, `OnTopOf`,
//!    `FlushAgainst`, `Facing`, `KeepClearWalkway`) in Right-Handed `Y-Up, -Z Forward` space.

use std::collections::BTreeMap;

use glam::I64Vec3;
use nomos_core::{WorldPos, MICROMETERS_PER_METER};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Content-addressed prefab URI (`cas://<namespace>/<asset_id>`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PrefabRef(pub String);

impl PrefabRef {
    /// Prefix required for all content-addressed prefab references.
    pub const CAS_SCHEME: &'static str = "cas://";

    /// Validates and constructs a content-addressed [`PrefabRef`].
    pub fn try_new(uri: impl Into<String>) -> Result<Self, WorldIrError> {
        let s = uri.into();
        if !s.starts_with(Self::CAS_SCHEME) || s.len() <= Self::CAS_SCHEME.len() {
            return Err(WorldIrError::InvalidPrefabUri(s));
        }
        Ok(Self(s))
    }

    /// Returns `true` iff this reference starts with `"cas://"` and has a non-empty body.
    #[inline]
    pub fn is_valid_cas(&self) -> bool {
        self.0.starts_with(Self::CAS_SCHEME) && self.0.len() > Self::CAS_SCHEME.len()
    }
}

/// Deterministic scalar/composite value for differential [`PrefabRef`] property overrides.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IrValue {
    Bool(bool),
    IntMicrometers(i64),
    Int(i64),
    FixedPermille(i32),
    Symbol(String),
    List(Vec<IrValue>),
}

/// Semantic cardinal orientation in Right-Handed `Y-Up, -Z Forward` world space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardinalDirection {
    /// Facing `-Z` (`0` μrad yaw).
    NorthNegZ,
    /// Facing `+Z` (`π` rad = `3,141,593` μrad yaw).
    SouthPosZ,
    /// Facing `+X` (`-π/2` rad = `-1,570,796` μrad yaw).
    EastPosX,
    /// Facing `-X` (`+π/2` rad = `+1,570,796` μrad yaw).
    WestNegX,
}

impl CardinalDirection {
    /// Deterministic microradian yaw around `+Y` (`0` = `-Z` Forward).
    #[inline]
    pub const fn to_yaw_micro_rad(self) -> i32 {
        match self {
            Self::NorthNegZ => 0,
            Self::WestNegX => 1_570_796,
            Self::SouthPosZ => 3_141_593,
            Self::EastPosX => -1_570_796,
        }
    }
}

/// Semantic orientation target (forbids hand-authored raw quaternion `(x, y, z, w)` tuples).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FacingTarget {
    /// Align forward (`-Z`) with a world cardinal axis.
    Cardinal(CardinalDirection),
    /// Turn horizontally around `+Y` to face another named scene entity.
    LookAtEntity(String),
    /// Deterministic integer yaw angle in millidegrees (`[-180_000, 180_000]`).
    YawMillidegrees(i32),
}

/// Relational spatial constraint expression for `entities.ron` (no raw quaternions!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementExpr {
    /// Bird's-Eye-View metric grid cell anchor (`cell * grid_step_um` on XZ plane + floor `elevation_um`).
    BevGrid {
        cell_x: i32,
        cell_z: i32,
        grid_step_um: i64,
        elevation_um: i64,
    },
    /// Snap `self_socket` onto `target_socket` of `target_entity`.
    SnapToSocket {
        target_entity: String,
        target_socket: String,
        self_socket: String,
    },
    /// Grounded directly on an elevation plane at micrometer XZ coordinates.
    OnFloor {
        x_um: i64,
        z_um: i64,
        floor_elevation_um: i64,
    },
    /// Stacked onto the top bounding socket/surface of `support_entity`.
    OnTopOf {
        support_entity: String,
        offset_x_um: i64,
        offset_z_um: i64,
    },
    /// Flush against a structural wall surface while maintaining clearance.
    FlushAgainst {
        wall_entity: String,
        lateral_offset_um: i64,
        clearance_um: i64,
    },
    /// Applies a semantic horizontal [`FacingTarget`] orientation to a base placement expression.
    Facing {
        base: Box<PlacementExpr>,
        target: FacingTarget,
    },
    /// Enforces a minimum walkway navigation clearance corridor around `base`.
    KeepClearWalkway {
        base: Box<PlacementExpr>,
        min_clearance_um: i64,
    },
}

/// Single entity specification inside a semantic `.ron` scene layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityIrNode {
    pub id: String,
    pub prefab: PrefabRef,
    pub placement: PlacementExpr,
    /// Deterministic sorted map of differential field overrides (zero `HashMap`).
    pub overrides: BTreeMap<String, IrValue>,
}

/// Top-level scene IR document serialized as `.ron`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneIrDocument {
    pub scene_id: String,
    pub entities: Vec<EntityIrNode>,
}

/// Resolved deterministic lockfile record (`.resolved.ron` target).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPlacement {
    pub id: String,
    pub world_pos: WorldPos,
    pub yaw_micro_rad: i32,
}

/// Errors produced during World IR validation or resolution.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WorldIrError {
    #[error("prefab URI must start with 'cas://': got '{0}'")]
    InvalidPrefabUri(String),
    #[error("duplicate entity ID '{0}' in SceneIrDocument")]
    DuplicateEntityId(String),
    #[error("unknown referenced anchor entity '{0}'")]
    UnknownTargetEntity(String),
    #[error("grid step must be positive micrometers, got {0}")]
    InvalidGridStep(i64),
    #[error("integer overflow while resolving spatial coordinates for '{0}'")]
    CoordinateOverflow(String),
    #[error("RON parse/serialize error: {0}")]
    Ron(String),
}

impl SceneIrDocument {
    /// Parses and validates a [`SceneIrDocument`] from RON text.
    pub fn from_ron_str(ron_text: &str) -> Result<Self, WorldIrError> {
        let doc: Self = ron::from_str(ron_text).map_err(|e| WorldIrError::Ron(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }

    /// Serializes this [`SceneIrDocument`] to canonical pretty RON text.
    pub fn to_ron_pretty(&self) -> Result<String, WorldIrError> {
        self.validate()?;
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| WorldIrError::Ron(e.to_string()))
    }

    /// Validates all [`PrefabRef`] URIs and entity ID uniqueness.
    pub fn validate(&self) -> Result<(), WorldIrError> {
        let mut seen = BTreeMap::new();
        for node in &self.entities {
            if !node.prefab.is_valid_cas() {
                return Err(WorldIrError::InvalidPrefabUri(node.prefab.0.clone()));
            }
            if seen.insert(node.id.as_str(), ()).is_some() {
                return Err(WorldIrError::DuplicateEntityId(node.id.clone()));
            }
        }
        Ok(())
    }

    /// Day 1 deterministic stage-1 resolver for foundational grid/floor/socket/facing constraints.
    pub fn resolve_deterministic(&self) -> Result<Vec<ResolvedPlacement>, WorldIrError> {
        self.validate()?;
        let mut resolved_map: BTreeMap<String, ResolvedPlacement> = BTreeMap::new();
        let mut out = Vec::with_capacity(self.entities.len());

        for node in &self.entities {
            let (world_pos, yaw_micro_rad) =
                resolve_expr(&node.id, &node.placement, &resolved_map)?;
            let record = ResolvedPlacement {
                id: node.id.clone(),
                world_pos,
                yaw_micro_rad,
            };
            resolved_map.insert(node.id.clone(), record.clone());
            out.push(record);
        }
        Ok(out)
    }
}

fn resolve_expr(
    entity_id: &str,
    expr: &PlacementExpr,
    resolved: &BTreeMap<String, ResolvedPlacement>,
) -> Result<(WorldPos, i32), WorldIrError> {
    match expr {
        PlacementExpr::BevGrid {
            cell_x,
            cell_z,
            grid_step_um,
            elevation_um,
        } => {
            if *grid_step_um <= 0 {
                return Err(WorldIrError::InvalidGridStep(*grid_step_um));
            }
            let x = i64::from(*cell_x)
                .checked_mul(*grid_step_um)
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            let z = i64::from(*cell_z)
                .checked_mul(*grid_step_um)
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            Ok((WorldPos::from_micrometers(x, *elevation_um, z), 0))
        }
        PlacementExpr::OnFloor {
            x_um,
            z_um,
            floor_elevation_um,
        } => Ok((
            WorldPos::from_micrometers(*x_um, *floor_elevation_um, *z_um),
            0,
        )),
        PlacementExpr::SnapToSocket { target_entity, .. } => {
            let target = resolved
                .get(target_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(target_entity.clone()))?;
            Ok((target.world_pos, target.yaw_micro_rad))
        }
        PlacementExpr::OnTopOf {
            support_entity,
            offset_x_um,
            offset_z_um,
        } => {
            let support = resolved
                .get(support_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(support_entity.clone()))?;
            let pos = support
                .world_pos
                .checked_translate(I64Vec3::new(
                    *offset_x_um,
                    MICROMETERS_PER_METER,
                    *offset_z_um,
                ))
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            Ok((pos, support.yaw_micro_rad))
        }
        PlacementExpr::FlushAgainst {
            wall_entity,
            lateral_offset_um,
            clearance_um,
        } => {
            let wall = resolved
                .get(wall_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(wall_entity.clone()))?;
            let pos = wall
                .world_pos
                .checked_translate(I64Vec3::new(*lateral_offset_um, 0, *clearance_um))
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            Ok((pos, wall.yaw_micro_rad))
        }
        PlacementExpr::Facing { base, target } => {
            let (base_pos, _) = resolve_expr(entity_id, base, resolved)?;
            let yaw = match target {
                FacingTarget::Cardinal(dir) => dir.to_yaw_micro_rad(),
                FacingTarget::YawMillidegrees(mdeg) => {
                    // 1 degree = 17,453.2925 μrad -> deterministic integer approximation (mdeg * 17_453 / 1000)
                    ((i64::from(*mdeg) * 17_453) / 1_000) as i32
                }
                FacingTarget::LookAtEntity(other_id) => {
                    let other = resolved
                        .get(other_id)
                        .ok_or_else(|| WorldIrError::UnknownTargetEntity(other_id.clone()))?;
                    let [dx, _, dz] = other.world_pos.delta_um_i128(base_pos);
                    // Right-Handed Y-Up -Z Forward: forward is (dx=0, dz=-1) -> atan2(-dx, -dz)
                    let rad = nomos_core::math::DetMath::atan2_f64(-(dx as f64), -(dz as f64));
                    (rad * 1_000_000.0) as i32
                }
            };
            Ok((base_pos, yaw))
        }
        PlacementExpr::KeepClearWalkway { base, .. } => resolve_expr(entity_id, base, resolved),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_ir_ron_roundtrip_and_relational_resolution() {
        let mut watchtower_overrides = BTreeMap::new();
        watchtower_overrides.insert("torch_lit".to_owned(), IrValue::Bool(true));

        let doc = SceneIrDocument {
            scene_id: "qinghe_relay_courtyard".to_owned(),
            entities: vec![
                EntityIrNode {
                    id: "watchtower_north".to_owned(),
                    prefab: PrefabRef::try_new("cas://song_arch/watchtower_wood_v1").unwrap(),
                    placement: PlacementExpr::Facing {
                        base: Box::new(PlacementExpr::BevGrid {
                            cell_x: 2,
                            cell_z: -5,
                            grid_step_um: 2 * MICROMETERS_PER_METER,
                            elevation_um: 0,
                        }),
                        target: FacingTarget::Cardinal(CardinalDirection::SouthPosZ),
                    },
                    overrides: watchtower_overrides,
                },
                EntityIrNode {
                    id: "sentry_archer_01".to_owned(),
                    prefab: PrefabRef::try_new("cas://jin_troops/sentry_crossbow").unwrap(),
                    placement: PlacementExpr::Facing {
                        base: Box::new(PlacementExpr::OnFloor {
                            x_um: 4 * MICROMETERS_PER_METER,
                            z_um: -2 * MICROMETERS_PER_METER,
                            floor_elevation_um: 0,
                        }),
                        target: FacingTarget::LookAtEntity("watchtower_north".to_owned()),
                    },
                    overrides: BTreeMap::new(),
                },
            ],
        };

        let ron_text = doc.to_ron_pretty().expect("serialize RON");
        assert!(!ron_text.contains("Quat"));
        let parsed = SceneIrDocument::from_ron_str(&ron_text).expect("parse RON");
        assert_eq!(parsed, doc);

        let resolved = parsed.resolve_deterministic().expect("resolve placements");
        assert_eq!(resolved.len(), 2);
        assert_eq!(
            resolved[0].world_pos,
            WorldPos::from_meters_i64(4, 0, -10).unwrap()
        );
        assert_eq!(
            resolved[0].yaw_micro_rad,
            CardinalDirection::SouthPosZ.to_yaw_micro_rad()
        );
        // Sentry at (4, 0, -2) looking at watchtower at (4, 0, -10) looks straight along -Z (yaw = 0)!
        assert_eq!(resolved[1].yaw_micro_rad, 0);
    }

    #[test]
    fn rejects_non_cas_prefab_uri() {
        assert_eq!(
            PrefabRef::try_new("file:///tmp/bad.glb"),
            Err(WorldIrError::InvalidPrefabUri(
                "file:///tmp/bad.glb".to_owned()
            ))
        );
    }
}
