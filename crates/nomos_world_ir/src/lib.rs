#![forbid(unsafe_code)]
//! `nomos_world_ir` — Semantic Relational Spatial RON Intermediate Representation.
//!
//! Architectural Laws Enforced:
//! 1. **PrefabRef Differential Overrides**: Scenes reference content-addressed prefabs
//!    (`cas://...`) and store only sparse field overrides (`BTreeMap<String, IrValue>`).
//! 2. **Zero Raw Quaternions**: [`PlacementExpr`] expresses all placement and orientation via
//!    semantic relational spatial constraints (`BevGrid`, `SnapToSocket`, `OnFloor`, `OnTopOf`,
//!    `FlushAgainst`, `Facing`, `KeepClearWalkway`) in Right-Handed `Y-Up, -Z Forward` space.
//! 3. **Two-Stage Topological Solver**: Deterministic Kahn sort + `KeepClearWalkway` AABB checks.

pub mod asset_spec;
pub mod loader;
pub mod prefab;
pub mod solver;

use std::collections::BTreeMap;

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use asset_spec::*;

pub use loader::{
    load_scene_directory, resolve_scene_directory, write_resolved_lockfile, EntityLayerDocument,
    ResolvedSceneLockfile, SceneManifest, SceneVirtualDirectory,
};
pub use prefab::{
    BoundsUm, PrefabCatalog, PrefabCatalogFile, PrefabColliderSpec, PrefabDefinition,
    SemanticSocket,
};
pub use solver::{
    normalize_yaw_micro_rad, resolve_entities_with_catalog, resolve_entities_without_catalog,
    rotate_xz_um_by_yaw, ResolvedEntityRecord, PI_MICRO_RAD, TAU_MICRO_RAD,
};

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

/// Resolved deterministic lockfile record (lightweight mode without prefab metadata).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPlacement {
    pub id: String,
    pub world_pos: WorldPos,
    pub yaw_micro_rad: i32,
}

/// Errors produced during World IR validation, catalog loading, or topological resolution.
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
    #[error("unknown prefab '{0}' in PrefabCatalog")]
    UnknownPrefab(String),
    #[error("duplicate prefab URI '{0}' in PrefabCatalog")]
    DuplicatePrefabUri(String),
    #[error("invalid prefab bounds: {0}")]
    InvalidBounds(String),
    #[error("unknown socket '{socket}' on prefab '{prefab}' for entity '{entity_id}'")]
    UnknownSocket {
        entity_id: String,
        prefab: String,
        socket: String,
    },
    #[error("cyclic placement dependency detected among entities: {0:?}")]
    CyclicPlacementDependency(Vec<String>),
    #[error("walkway clearance violation on '{entity_id}': obstructed by '{obstructing_entity_id}' (min_clearance_um={min_clearance_um})")]
    WalkwayClearanceViolation {
        entity_id: String,
        obstructing_entity_id: String,
        min_clearance_um: i64,
    },
    #[error("I/O error: {0}")]
    Io(String),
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

    /// Lightweight deterministic topological resolver (no prefab catalog required).
    pub fn resolve_deterministic(&self) -> Result<Vec<ResolvedPlacement>, WorldIrError> {
        resolve_entities_without_catalog(&self.entities)
    }

    /// Full two-stage deterministic topological resolver backed by a [`PrefabCatalog`].
    pub fn resolve_with_catalog(
        &self,
        catalog: &PrefabCatalog,
    ) -> Result<Vec<ResolvedEntityRecord>, WorldIrError> {
        resolve_entities_with_catalog(&self.entities, catalog)
    }
}

#[cfg(test)]
mod tests {
    use nomos_core::{CellId, MICROMETERS_PER_METER};

    use super::*;

    fn test_catalog() -> PrefabCatalog {
        let mut cat = PrefabCatalog::new();
        let mut tower_sockets = BTreeMap::new();
        tower_sockets.insert(
            "torch_socket".to_owned(),
            SemanticSocket {
                name: "torch_socket".to_owned(),
                local_offset_um: [1_000_000, 3_500_000, -1_500_000],
                local_yaw_micro_rad: 0,
            },
        );
        let mut tower_defaults = BTreeMap::new();
        tower_defaults.insert("material".to_owned(), IrValue::Symbol("cedar".to_owned()));
        tower_defaults.insert("torch_lit".to_owned(), IrValue::Bool(false));

        cat.register(PrefabDefinition {
            uri: PrefabRef::try_new("cas://test/tower").unwrap(),
            bounds_um: BoundsUm {
                min_um: [-1_500_000, 0, -1_500_000],
                max_um: [1_500_000, 6_000_000, 1_500_000],
            },
            sockets: tower_sockets,
            default_fields: tower_defaults,
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [1_500_000, 3_000_000, 1_500_000],
            }),
        })
        .unwrap();

        let mut lantern_sockets = BTreeMap::new();
        lantern_sockets.insert(
            "mount_base".to_owned(),
            SemanticSocket {
                name: "mount_base".to_owned(),
                local_offset_um: [0, -250_000, 0],
                local_yaw_micro_rad: 0,
            },
        );
        cat.register(PrefabDefinition {
            uri: PrefabRef::try_new("cas://test/lantern").unwrap(),
            bounds_um: BoundsUm {
                min_um: [-150_000, -250_000, -150_000],
                max_um: [150_000, 250_000, 150_000],
            },
            sockets: lantern_sockets,
            default_fields: BTreeMap::new(),
            collider: None,
        })
        .unwrap();

        cat.register(PrefabDefinition {
            uri: PrefabRef::try_new("cas://test/wall").unwrap(),
            bounds_um: BoundsUm {
                min_um: [-2_000_000, 0, -500_000],
                max_um: [2_000_000, 3_000_000, 500_000],
            },
            sockets: BTreeMap::new(),
            default_fields: BTreeMap::new(),
            collider: None,
        })
        .unwrap();

        cat.register(PrefabDefinition {
            uri: PrefabRef::try_new("cas://test/crate").unwrap(),
            bounds_um: BoundsUm {
                min_um: [-500_000, -500_000, -500_000],
                max_um: [500_000, 500_000, 500_000],
            },
            sockets: BTreeMap::new(),
            default_fields: BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Box {
                half_extents_um: [500_000, 500_000, 500_000],
            }),
        })
        .unwrap();

        cat.register(PrefabDefinition {
            uri: PrefabRef::try_new("cas://test/scout").unwrap(),
            bounds_um: BoundsUm {
                min_um: [-350_000, 0, -350_000],
                max_um: [350_000, 1_800_000, 350_000],
            },
            sockets: BTreeMap::new(),
            default_fields: BTreeMap::new(),
            collider: Some(PrefabColliderSpec::Capsule {
                half_cylinder_height_um: 550_000,
                radius_um: 350_000,
            }),
        })
        .unwrap();
        cat
    }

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

    #[test]
    fn out_of_order_snap_to_socket_with_rotation_and_override_merge() {
        let cat = test_catalog();
        let mut tower_overrides = BTreeMap::new();
        tower_overrides.insert("torch_lit".to_owned(), IrValue::Bool(true));

        let doc = SceneIrDocument {
            scene_id: "out_of_order_socket".to_owned(),
            entities: vec![
                // Lantern appears BEFORE tower!
                EntityIrNode {
                    id: "lantern_01".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/lantern").unwrap(),
                    placement: PlacementExpr::SnapToSocket {
                        target_entity: "tower_01".to_owned(),
                        target_socket: "torch_socket".to_owned(),
                        self_socket: "mount_base".to_owned(),
                    },
                    overrides: BTreeMap::new(),
                },
                EntityIrNode {
                    id: "tower_01".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/tower").unwrap(),
                    placement: PlacementExpr::Facing {
                        base: Box::new(PlacementExpr::OnFloor {
                            x_um: 10_000_000,
                            z_um: -4_000_000,
                            floor_elevation_um: 0,
                        }),
                        target: FacingTarget::Cardinal(CardinalDirection::WestNegX),
                    },
                    overrides: tower_overrides,
                },
            ],
        };

        let resolved = doc.resolve_with_catalog(&cat).unwrap();
        // Original order preserved: [lantern_01, tower_01]
        assert_eq!(resolved[0].id, "lantern_01");
        assert_eq!(resolved[1].id, "tower_01");

        // Tower yaw = +pi/2 (West -X): torch_socket (1.0, 3.5, -1.5) rotates to (-1.5, 3.5, -1.0)
        let tower_pos = resolved[1].world_pos;
        let expected_socket_x = tower_pos.0.x - 1_500_000;
        let expected_socket_y = tower_pos.0.y + 3_500_000;
        let expected_socket_z = tower_pos.0.z - 1_000_000;

        // Lantern mount_base is (0, -0.25, 0), so lantern origin sits 0.25m ABOVE socket.
        let lantern_pos = resolved[0].world_pos;
        assert!((lantern_pos.0.x - expected_socket_x).abs() <= 1);
        assert!((lantern_pos.0.y - (expected_socket_y + 250_000)).abs() <= 1);
        assert!((lantern_pos.0.z - expected_socket_z).abs() <= 1);

        // Differential field override merge kept default `material` and flipped `torch_lit`
        assert_eq!(
            resolved[1].merged_fields.get("material"),
            Some(&IrValue::Symbol("cedar".to_owned()))
        );
        assert_eq!(
            resolved[1].merged_fields.get("torch_lit"),
            Some(&IrValue::Bool(true))
        );
    }

    #[test]
    fn cycle_detection_returns_error() {
        let cat = test_catalog();
        let doc = SceneIrDocument {
            scene_id: "cycle_test".to_owned(),
            entities: vec![
                EntityIrNode {
                    id: "a".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/lantern").unwrap(),
                    placement: PlacementExpr::SnapToSocket {
                        target_entity: "b".to_owned(),
                        target_socket: "mount_base".to_owned(),
                        self_socket: "mount_base".to_owned(),
                    },
                    overrides: BTreeMap::new(),
                },
                EntityIrNode {
                    id: "b".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/lantern").unwrap(),
                    placement: PlacementExpr::SnapToSocket {
                        target_entity: "a".to_owned(),
                        target_socket: "mount_base".to_owned(),
                        self_socket: "mount_base".to_owned(),
                    },
                    overrides: BTreeMap::new(),
                },
            ],
        };
        assert_eq!(
            doc.resolve_with_catalog(&cat),
            Err(WorldIrError::CyclicPlacementDependency(vec![
                "a".to_owned(),
                "b".to_owned()
            ]))
        );
    }

    #[test]
    fn on_top_of_and_flush_against_exact_bounds() {
        let cat = test_catalog();
        let doc = SceneIrDocument {
            scene_id: "bounds_stack".to_owned(),
            entities: vec![
                EntityIrNode {
                    id: "wall".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/wall").unwrap(),
                    placement: PlacementExpr::OnFloor {
                        x_um: 0,
                        z_um: 0,
                        floor_elevation_um: 0,
                    },
                    overrides: BTreeMap::new(),
                },
                EntityIrNode {
                    id: "crate_bottom".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/crate").unwrap(),
                    placement: PlacementExpr::FlushAgainst {
                        wall_entity: "wall".to_owned(),
                        lateral_offset_um: 500_000,
                        clearance_um: 50_000,
                    },
                    overrides: BTreeMap::new(),
                },
                EntityIrNode {
                    id: "crate_top".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/crate").unwrap(),
                    placement: PlacementExpr::OnTopOf {
                        support_entity: "crate_bottom".to_owned(),
                        offset_x_um: 0,
                        offset_z_um: 0,
                    },
                    overrides: BTreeMap::new(),
                },
            ],
        };
        let r = doc.resolve_with_catalog(&cat).unwrap();
        // wall z max = +0.5m, crate half z = 0.5m, clearance = 0.05m -> crate center z = 1.05m, y = 0.5m
        assert_eq!(
            r[1].world_pos,
            WorldPos::from_micrometers(500_000, 500_000, 1_050_000)
        );
        // top crate sits flush on bottom crate top (y = 1.0m) -> center y = 1.5m
        assert_eq!(
            r[2].world_pos,
            WorldPos::from_micrometers(500_000, 1_500_000, 1_050_000)
        );
    }

    #[test]
    fn keep_clear_walkway_validates_corridor() {
        let cat = test_catalog();
        let make_doc = |crate_x_um: i64| SceneIrDocument {
            scene_id: "walkway".to_owned(),
            entities: vec![
                EntityIrNode {
                    id: "scout".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/scout").unwrap(),
                    placement: PlacementExpr::KeepClearWalkway {
                        base: Box::new(PlacementExpr::OnFloor {
                            x_um: 0,
                            z_um: 0,
                            floor_elevation_um: 0,
                        }),
                        min_clearance_um: 1_000_000,
                    },
                    overrides: BTreeMap::new(),
                },
                EntityIrNode {
                    id: "crate".to_owned(),
                    prefab: PrefabRef::try_new("cas://test/crate").unwrap(),
                    placement: PlacementExpr::OnFloor {
                        x_um: crate_x_um,
                        z_um: 0,
                        floor_elevation_um: 0,
                    },
                    overrides: BTreeMap::new(),
                },
            ],
        };

        // Far away: passes
        assert!(make_doc(3_000_000).resolve_with_catalog(&cat).is_ok());
        // Within clearance corridor (scout x_max=0.35 + 1.0 = 1.35; crate x_min=1.2-0.5=0.7 < 1.35): fails!
        assert_eq!(
            make_doc(1_200_000).resolve_with_catalog(&cat),
            Err(WorldIrError::WalkwayClearanceViolation {
                entity_id: "scout".to_owned(),
                obstructing_entity_id: "crate".to_owned(),
                min_clearance_um: 1_000_000,
            })
        );
    }

    #[test]
    fn virtual_directory_resolve_and_lockfile_integrity_roundtrip() {
        let scene_ron = r#"(
            scene_id: "virt_test",
            default_grid_step_um: 2000000,
            anchor_cell: ((0, 0, 0)),
        )"#
        .to_owned();

        let prefab_ron = r#"(
            prefabs: [
                (
                    uri: ("cas://test/crate"),
                    bounds_um: (
                        min_um: (-500000, -500000, -500000),
                        max_um: (500000, 500000, 500000),
                    ),
                    sockets: {},
                    default_fields: {
                        "weight_kg": Int(25),
                    },
                    collider: Some(Box(half_extents_um: (500000, 500000, 500000))),
                ),
            ],
        )"#
        .to_owned();

        let layer_ron = r#"(
            layer_name: "props",
            entities: [
                (
                    id: "c1",
                    prefab: ("cas://test/crate"),
                    placement: BevGrid(
                        cell_x: 1,
                        cell_z: -2,
                        grid_step_um: 2000000,
                        elevation_um: 0,
                    ),
                    overrides: {
                        "weight_kg": Int(40),
                    },
                ),
            ],
        )"#
        .to_owned();

        let mut prefab_files = BTreeMap::new();
        prefab_files.insert("01_props.ron".to_owned(), prefab_ron);
        let mut layer_files = BTreeMap::new();
        layer_files.insert("01_layer.ron".to_owned(), layer_ron);

        let vdir = SceneVirtualDirectory {
            scene_ron,
            prefab_files,
            layer_files,
        };
        let lock = vdir.resolve().expect("resolve virtual directory");
        assert!(lock.verify_integrity());
        assert_eq!(lock.anchor_cell, CellId::ZERO);
        assert_eq!(
            lock.entities[0].world_pos,
            WorldPos::from_micrometers(2_000_000, 500_000, -4_000_000)
        );
        assert_eq!(
            lock.entities[0].merged_fields.get("weight_kg"),
            Some(&IrValue::Int(40))
        );

        let serialized = lock.to_ron_pretty().unwrap();
        let reparsed = ResolvedSceneLockfile::from_ron_str(&serialized).unwrap();
        assert_eq!(reparsed, lock);
        assert!(reparsed.verify_integrity());

        let mut tampered = reparsed;
        tampered.entities[0].yaw_micro_rad = 999;
        assert!(!tampered.verify_integrity());
    }
}
