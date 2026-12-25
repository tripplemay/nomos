//! Neuro-Symbolic 2026 Anti-Hallucination 3D Asset Compiler Specification (`.asset_spec.ron`).
//!
//! Encodes the declarative compilation contract bridging build-time AI agents and the 2026
//! neuro-symbolic asset pipeline:
//! - Hard-surface parametric Blender 4.x Geometry Nodes (`HardSurfaceBlenderGeoNodes`),
//! - Organic watertight synthesis (`OrganicTrellisPartCrafterQuadWild` via TRELLIS.2 /
//!   Hunyuan3D 3.0 + PartCrafter / HoloPart + QuadWild) with optional `RodinGen25` fallback,
//! - Hybrid watertight assemblies (`HybridWatertightAssembly`),
//! - Rigging & deformation profiles (`StaticMeshOptimizerOnly`, `HumanoidMakeItAnimatable`,
//!   `QuadrupedUniRig`, `MechanicalMagicArticulate`) with deterministic millidegree joint limits
//!   and optional `Audio2Face-3D v3.0` 52 facial blendshapes,
//! - OpenPBR `StyleBibleProfile` with mandatory de-lighted albedo and 10 cm close-up 8K
//!   micro-surface tiers.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::prefab::{BoundsUm, PrefabColliderSpec, PrefabDefinition, SemanticSocket};
use crate::{IrValue, PrefabRef};

/// Standard facial blendshape count enforced by `Audio2Face-3D v3.0` (ARKit-compatible 52 shapes).
pub const AUDIO2FACE_BLENDSHAPE_COUNT: u16 = 52;

/// Minimum expanded hull margin (`10 cm = 100,000 μm`) allowed for surface/mounted semantic sockets.
pub const MIN_SOCKET_HULL_MARGIN_UM: i64 = 100_000;

/// Proportional hull expansion ratio (`250‰ = 25%` of each axis extent) for socket validation.
pub const SOCKET_HULL_MARGIN_RATIO_PERMILLE: i64 = 250;

/// Maximum absolute joint angle magnitude in millidegrees (`±360.000°`).
pub const MAX_JOINT_ANGLE_MILLIDEGREES: i32 = 360_000;

/// Primary neuro-symbolic geometry compilation route for a 3D asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AssetPipelineRoute {
    /// Headless Blender 4.x Geometry Nodes parametric hard-surface architecture / weaponry.
    HardSurfaceBlenderGeoNodes,
    /// TRELLIS.2 / Hunyuan3D 3.0 + PartCrafter / HoloPart watertight parts + QuadWild retopology.
    OrganicTrellisPartCrafterQuadWild,
    /// Hybrid assembly combining hard-surface parametric components with organic watertight parts.
    HybridWatertightAssembly,
}

impl AssetPipelineRoute {
    /// Canonical stable identifier used in compiler metadata and hashes.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardSurfaceBlenderGeoNodes => "hard_surface_blender_geo_nodes",
            Self::OrganicTrellisPartCrafterQuadWild => "organic_trellis_partcrafter_quadwild",
            Self::HybridWatertightAssembly => "hybrid_watertight_assembly",
        }
    }
}

/// Optional commercial fallback generator channel for high-complexity hero organic assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommercialFallbackChannel {
    /// Hyper3D Rodin Gen-2.5 fallback channel when open-source synthesis fails QC retries.
    RodinGen25,
}

impl CommercialFallbackChannel {
    /// Canonical stable identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RodinGen25 => "rodin_gen25",
        }
    }
}

/// Rigging, retopology, and runtime deformation contract for a compiled asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RiggingProfile {
    /// Non-deforming static prop/architecture: skips QuadWild and feeds directly into `meshoptimizer`.
    StaticMeshOptimizerOnly,
    /// Humanoid character auto-rigged via `Make-It-Animatable` and retargeted to master skeleton.
    HumanoidMakeItAnimatable,
    /// Quadruped / warhorse / creature auto-rigged via MIT `UniRig`.
    QuadrupedUniRig,
    /// Articulated weapon / mechanical contraption auto-rigged via `MagicArticulate`.
    MechanicalMagicArticulate,
}

impl RiggingProfile {
    /// Canonical stable identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticMeshOptimizerOnly => "static_meshoptimizer_only",
            Self::HumanoidMakeItAnimatable => "humanoid_make_it_animatable",
            Self::QuadrupedUniRig => "quadruped_unirig",
            Self::MechanicalMagicArticulate => "mechanical_magic_articulate",
        }
    }

    /// Returns `true` iff this profile produces a skinned/articulated deformable asset.
    #[inline]
    pub const fn is_deformable(self) -> bool {
        !matches!(self, Self::StaticMeshOptimizerOnly)
    }
}

/// Local right-handed (`+X` Right, `+Y` Up, `-Z` Forward) rotation axis for a joint limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JointAxis {
    /// Rotation around local `+X` (pitch).
    PitchX,
    /// Rotation around local `+Y` (yaw).
    YawY,
    /// Rotation around local `+Z` (roll).
    RollZ,
}

impl JointAxis {
    /// Canonical stable identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PitchX => "pitch_x",
            Self::YawY => "yaw_y",
            Self::RollZ => "roll_z",
        }
    }
}

/// Deterministic angular constraint for an articulated or skeletal joint in millidegrees.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointAxisConstraint {
    pub joint_name: String,
    pub axis: JointAxis,
    /// Minimum allowed joint angle in millidegrees (`1,000 = 1.0°`).
    pub min_millidegrees: i32,
    /// Maximum allowed joint angle in millidegrees (`1,000 = 1.0°`).
    pub max_millidegrees: i32,
}

/// OpenPBR micro-surface resolution tier calibrated to closest player camera inspection distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MicroSurfaceTier {
    /// 10 cm close-up FPS/dialogue inspection fidelity (8K OpenPBR + micro-detail maps).
    CloseUp10Cm8K,
    /// Mid-range hero/creature/prop fidelity (4K OpenPBR set).
    MidRange4K,
    /// Distant architecture / vista fidelity (2K OpenPBR set).
    Vista2K,
}

impl MicroSurfaceTier {
    /// Canonical stable identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CloseUp10Cm8K => "closeup_10cm_8k",
            Self::MidRange4K => "mid_range_4k",
            Self::Vista2K => "vista_2k",
        }
    }

    /// Target square texture resolution in pixels along each edge.
    #[inline]
    pub const fn texture_resolution_px(self) -> u32 {
        match self {
            Self::CloseUp10Cm8K => 8_192,
            Self::MidRange4K => 4_096,
            Self::Vista2K => 2_048,
        }
    }

    /// Closest expected camera inspection distance in micrometers.
    #[inline]
    pub const fn min_inspection_distance_um(self) -> i64 {
        match self {
            Self::CloseUp10Cm8K => 100_000,   // 10 cm
            Self::MidRange4K => 1_000_000,    // 1 m
            Self::Vista2K => 10_000_000,      // 10 m
        }
    }
}

/// OpenPBR material calibration contract enforced by the Style Bible and Studio QC Gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleBibleProfile {
    pub microsurface_tier: MicroSurfaceTier,
    /// Must be `true` under the 2026 anti-hallucination contract (`MaterialAnything` de-lighting).
    pub require_delighted_albedo: bool,
    /// Allowed metallic factor range `(min, max)` in permille `[0..=1000]`.
    pub metallic_range_permille: (u16, u16),
    /// Allowed surface roughness range `(min, max)` in permille `[0..=1000]`.
    pub roughness_range_permille: (u16, u16),
}

/// Declarative `.asset_spec.ron` document encoding the full neuro-symbolic 3D asset contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetSpecDocument {
    pub asset_id: String,
    pub prefab_uri: PrefabRef,
    pub pipeline: AssetPipelineRoute,
    pub commercial_fallback: Option<CommercialFallbackChannel>,
    pub bounds_um: BoundsUm,
    pub walkway_clearance_um: i64,
    pub sockets: BTreeMap<String, SemanticSocket>,
    pub collider: PrefabColliderSpec,
    pub rigging: RiggingProfile,
    pub joint_constraints: Vec<JointAxisConstraint>,
    pub audio2face_blendshapes: bool,
    pub style_bible: StyleBibleProfile,
    /// Optional prefab default fields merged into the emitted [`PrefabDefinition`].
    #[serde(default)]
    pub default_fields: BTreeMap<String, IrValue>,
}

/// Ordered deterministic compilation toolchain stage emitted by [`validate_asset_spec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AssetCompileStage {
    /// Headless Blender 4.x Geometry Nodes parametric hard-surface generation.
    BlenderGeoNodesHardSurface,
    /// TRELLIS.2 / Hunyuan3D 3.0 + PartCrafter / HoloPart watertight organic part generation.
    Trellis2PartCrafterOrganic,
    /// Watertight boolean/manifold assembly uniting hard-surface & organic subparts.
    HybridWatertightAssemblyMerge,
    /// `QuadWild` flow-aligned pure-quad retopology for deformable meshes.
    QuadWildQuadRetopology,
    /// `meshoptimizer` + `METIS` `LockBorder` (64v/124t) meshlet clusterization.
    MeshOptimizerClusterize64v124t,
    /// `Hunyuan3D-Paint` + `MaterialAnything` de-lighted albedo extraction.
    HunyuanPaintMaterialAnythingDelight,
    /// OpenPBR `StyleBibleProfile` micro-surface composition (8K/4K/2K).
    OpenPbrStyleBibleMicroSurface,
    /// `Make-It-Animatable` humanoid auto-rigging & master skeleton retargeting.
    MakeItAnimatableHumanoidRig,
    /// MIT `UniRig` quadruped/creature auto-rigging & joint clamping.
    UniRigQuadrupedRig,
    /// `MagicArticulate` mechanical articulated rigging & axis constraints.
    MagicArticulateMechanicalRig,
    /// `Audio2Face-3D v3.0` 52 facial blendshapes generation.
    Audio2Face3DV3Blendshapes52,
    /// Headless 3-stage `StudioQcGate` (metric/watertight -> 8-angle pose -> 3-lighting PBR).
    StudioQcThreeStageGate,
    /// Emit content-addressed `PrefabDefinition` and CAS artifact record.
    CasPrefabEmit,
}

/// Deterministic validated compilation plan produced by [`validate_asset_spec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetCompilePlan {
    pub asset_id: String,
    pub prefab_uri: PrefabRef,
    pub pipeline: AssetPipelineRoute,
    pub commercial_fallback: Option<CommercialFallbackChannel>,
    pub rigging: RiggingProfile,
    pub stages: Vec<AssetCompileStage>,
    pub expected_blendshape_count: u16,
    pub target_texture_resolution_px: u32,
    pub spec_blake3: String,
    pub spec: AssetSpecDocument,
}

/// Errors produced when parsing or validating an `.asset_spec.ron` document.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AssetSpecError {
    #[error("asset_id must not be empty")]
    EmptyAssetId,
    #[error("asset_id '{0}' contains invalid characters (allowed: ASCII alphanumeric, '_', '-', '.')")]
    InvalidAssetId(String),
    #[error("prefab_uri must start with 'cas://' and contain no whitespace: got '{0}'")]
    InvalidPrefabUri(String),
    #[error("invalid bounds_um: {0}")]
    InvalidBounds(String),
    #[error("bounds_um for '{asset_id}' must have positive non-degenerate volume on all 3 axes (min={min_um:?}, max={max_um:?})")]
    DegenerateBounds {
        asset_id: String,
        min_um: [i64; 3],
        max_um: [i64; 3],
    },
    #[error("walkway_clearance_um must be non-negative micrometers, got {0}")]
    NegativeWalkwayClearance(i64),
    #[error("invalid collider specification: {0}")]
    InvalidCollider(String),
    #[error("socket map key '{key}' does not match socket.name '{socket_name}'")]
    SocketNameMismatch { key: String, socket_name: String },
    #[error("socket '{socket_name}' offset {offset_um} on axis {axis} lies outside expanded hull [{hull_min_um}, {hull_max_um}]")]
    SocketOutsideExpandedHull {
        socket_name: String,
        axis: usize,
        offset_um: i64,
        hull_min_um: i128,
        hull_max_um: i128,
    },
    #[error("StaticMeshOptimizerOnly asset cannot define {count} joint constraint(s)")]
    StaticAssetHasJointConstraints { count: usize },
    #[error("invalid joint constraint on '{joint_name}': {reason}")]
    InvalidJointConstraint { joint_name: String, reason: String },
    #[error("duplicate joint axis constraint for joint '{joint_name}' axis {axis:?}")]
    DuplicateJointAxisConstraint {
        joint_name: String,
        axis: JointAxis,
    },
    #[error("audio2face_blendshapes (52 shapes) requires a non-static RiggingProfile")]
    Audio2FaceRequiresRiggedAsset,
    #[error("StyleBibleProfile.require_delighted_albedo must be true under the 2026 anti-hallucination contract")]
    DelightedAlbedoRequired,
    #[error("invalid OpenPBR {channel} range permille ({min_permille}, {max_permille}); expected 0 <= min <= max <= 1000")]
    InvalidPbrRange {
        channel: &'static str,
        min_permille: u16,
        max_permille: u16,
    },
    #[error("RON parse/serialize error: {0}")]
    Ron(String),
}

impl AssetSpecDocument {
    /// Parses an [`AssetSpecDocument`] from RON text without running semantic validation.
    pub fn from_ron_str_unchecked(ron_text: &str) -> Result<Self, AssetSpecError> {
        ron::from_str(ron_text).map_err(|e| AssetSpecError::Ron(e.to_string()))
    }

    /// Parses and validates an [`AssetSpecDocument`] from `.asset_spec.ron` text.
    pub fn from_ron_str(ron_text: &str) -> Result<Self, AssetSpecError> {
        let doc = Self::from_ron_str_unchecked(ron_text)?;
        validate_asset_spec(&doc)?;
        Ok(doc)
    }

    /// Serializes this [`AssetSpecDocument`] to canonical pretty RON text after validation.
    pub fn to_ron_pretty(&self) -> Result<String, AssetSpecError> {
        validate_asset_spec(self)?;
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| AssetSpecError::Ron(e.to_string()))
    }

    /// Validates this specification and produces a deterministic [`AssetCompilePlan`].
    pub fn validate(&self) -> Result<AssetCompilePlan, AssetSpecError> {
        validate_asset_spec(self)
    }

    /// Computes the expanded micrometer hull `(min_um, max_um)` in `i128` used to verify that
    /// every [`SemanticSocket`] sits on or near the declared asset bounds.
    pub fn expanded_socket_hull_um(&self) -> ([i128; 3], [i128; 3]) {
        let mut hull_min = [0_i128; 3];
        let mut hull_max = [0_i128; 3];
        for axis in 0..3 {
            let min_a = i128::from(self.bounds_um.min_um[axis]);
            let max_a = i128::from(self.bounds_um.max_um[axis]);
            let extent = max_a - min_a;
            let proportional = (extent * i128::from(SOCKET_HULL_MARGIN_RATIO_PERMILLE)) / 1_000;
            let margin = proportional.max(i128::from(MIN_SOCKET_HULL_MARGIN_UM));
            hull_min[axis] = min_a - margin;
            hull_max[axis] = max_a + margin;
        }
        (hull_min, hull_max)
    }

    /// Computes a deterministic 64-character lowercase hex BLAKE3 digest over every semantic field.
    pub fn compute_blake3(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_ASSET_SPEC_V1");
        hash_str(&mut hasher, &self.asset_id);
        hash_str(&mut hasher, &self.prefab_uri.0);
        hash_str(&mut hasher, self.pipeline.as_str());
        match self.commercial_fallback {
            None => {
                hasher.update(&[0]);
            }
            Some(fb) => {
                hasher.update(&[1]);
                hash_str(&mut hasher, fb.as_str());
            }
        }
        for v in self.bounds_um.min_um {
            hasher.update(&v.to_le_bytes());
        }
        for v in self.bounds_um.max_um {
            hasher.update(&v.to_le_bytes());
        }
        hasher.update(&self.walkway_clearance_um.to_le_bytes());
        hasher.update(&(self.sockets.len() as u64).to_le_bytes());
        for (key, sock) in &self.sockets {
            hash_str(&mut hasher, key);
            hash_str(&mut hasher, &sock.name);
            for axis in sock.local_offset_um {
                hasher.update(&axis.to_le_bytes());
            }
            hasher.update(&sock.local_yaw_micro_rad.to_le_bytes());
        }
        hash_collider(&mut hasher, self.collider);
        hash_str(&mut hasher, self.rigging.as_str());
        hasher.update(&(self.joint_constraints.len() as u64).to_le_bytes());
        for jc in &self.joint_constraints {
            hash_str(&mut hasher, &jc.joint_name);
            hash_str(&mut hasher, jc.axis.as_str());
            hasher.update(&jc.min_millidegrees.to_le_bytes());
            hasher.update(&jc.max_millidegrees.to_le_bytes());
        }
        hasher.update(&[u8::from(self.audio2face_blendshapes)]);
        hash_str(&mut hasher, self.style_bible.microsurface_tier.as_str());
        hasher.update(&[u8::from(self.style_bible.require_delighted_albedo)]);
        hasher.update(&self.style_bible.metallic_range_permille.0.to_le_bytes());
        hasher.update(&self.style_bible.metallic_range_permille.1.to_le_bytes());
        hasher.update(&self.style_bible.roughness_range_permille.0.to_le_bytes());
        hasher.update(&self.style_bible.roughness_range_permille.1.to_le_bytes());
        hasher.update(&(self.default_fields.len() as u64).to_le_bytes());
        for (k, v) in &self.default_fields {
            hash_str(&mut hasher, k);
            hash_ir_value(&mut hasher, v);
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Builds a ready-to-register [`PrefabDefinition`] from this asset specification.
    pub fn to_prefab_definition(&self) -> PrefabDefinition {
        let spec_blake3 = self.compute_blake3();
        let mut fields = self.default_fields.clone();
        fields.insert(
            "asset_id".to_owned(),
            IrValue::Symbol(self.asset_id.clone()),
        );
        fields.insert(
            "asset_spec_blake3".to_owned(),
            IrValue::Symbol(spec_blake3),
        );
        fields.insert(
            "asset_pipeline".to_owned(),
            IrValue::Symbol(self.pipeline.as_str().to_owned()),
        );
        fields.insert(
            "rigging_profile".to_owned(),
            IrValue::Symbol(self.rigging.as_str().to_owned()),
        );
        fields.insert(
            "microsurface_tier".to_owned(),
            IrValue::Symbol(self.style_bible.microsurface_tier.as_str().to_owned()),
        );
        fields.insert(
            "delighted_albedo".to_owned(),
            IrValue::Bool(self.style_bible.require_delighted_albedo),
        );
        fields.insert(
            "audio2face_blendshapes".to_owned(),
            IrValue::Int(if self.audio2face_blendshapes {
                i64::from(AUDIO2FACE_BLENDSHAPE_COUNT)
            } else {
                0
            }),
        );
        fields.insert(
            "walkway_clearance_um".to_owned(),
            IrValue::IntMicrometers(self.walkway_clearance_um),
        );

        PrefabDefinition {
            uri: self.prefab_uri.clone(),
            bounds_um: self.bounds_um,
            sockets: self.sockets.clone(),
            default_fields: fields,
            collider: Some(self.collider),
        }
    }
}

impl AssetCompilePlan {
    /// Emits a ready-to-register [`PrefabDefinition`] for `PrefabCatalog::register`.
    pub fn to_prefab_definition(&self) -> PrefabDefinition {
        self.spec.to_prefab_definition()
    }
}

/// Validates an [`AssetSpecDocument`] against all 2026 anti-hallucination compilation invariants
/// and emits a deterministic [`AssetCompilePlan`].
pub fn validate_asset_spec(spec: &AssetSpecDocument) -> Result<AssetCompilePlan, AssetSpecError> {
    if spec.asset_id.is_empty() {
        return Err(AssetSpecError::EmptyAssetId);
    }
    if !spec
        .asset_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(AssetSpecError::InvalidAssetId(spec.asset_id.clone()));
    }

    if !spec.prefab_uri.is_valid_cas()
        || spec.prefab_uri.0.bytes().any(|b| b.is_ascii_whitespace())
    {
        return Err(AssetSpecError::InvalidPrefabUri(spec.prefab_uri.0.clone()));
    }

    spec.bounds_um
        .validate(&spec.asset_id)
        .map_err(|e| AssetSpecError::InvalidBounds(e.to_string()))?;
    if spec.bounds_um.is_zero_volume() {
        return Err(AssetSpecError::DegenerateBounds {
            asset_id: spec.asset_id.clone(),
            min_um: spec.bounds_um.min_um,
            max_um: spec.bounds_um.max_um,
        });
    }

    if spec.walkway_clearance_um < 0 {
        return Err(AssetSpecError::NegativeWalkwayClearance(
            spec.walkway_clearance_um,
        ));
    }

    validate_collider(spec.collider)?;

    let (hull_min, hull_max) = spec.expanded_socket_hull_um();
    for (key, socket) in &spec.sockets {
        if key.is_empty() || key != &socket.name {
            return Err(AssetSpecError::SocketNameMismatch {
                key: key.clone(),
                socket_name: socket.name.clone(),
            });
        }
        for axis in 0..3 {
            let off = i128::from(socket.local_offset_um[axis]);
            if off < hull_min[axis] || off > hull_max[axis] {
                return Err(AssetSpecError::SocketOutsideExpandedHull {
                    socket_name: socket.name.clone(),
                    axis,
                    offset_um: socket.local_offset_um[axis],
                    hull_min_um: hull_min[axis],
                    hull_max_um: hull_max[axis],
                });
            }
        }
    }

    if spec.rigging == RiggingProfile::StaticMeshOptimizerOnly && !spec.joint_constraints.is_empty()
    {
        return Err(AssetSpecError::StaticAssetHasJointConstraints {
            count: spec.joint_constraints.len(),
        });
    }

    let mut seen_joint_axes: BTreeSet<(&str, JointAxis)> = BTreeSet::new();
    for jc in &spec.joint_constraints {
        if jc.joint_name.trim().is_empty() {
            return Err(AssetSpecError::InvalidJointConstraint {
                joint_name: jc.joint_name.clone(),
                reason: "joint_name must not be empty".to_owned(),
            });
        }
        if !seen_joint_axes.insert((jc.joint_name.as_str(), jc.axis)) {
            return Err(AssetSpecError::DuplicateJointAxisConstraint {
                joint_name: jc.joint_name.clone(),
                axis: jc.axis,
            });
        }
        if jc.min_millidegrees > jc.max_millidegrees {
            return Err(AssetSpecError::InvalidJointConstraint {
                joint_name: jc.joint_name.clone(),
                reason: format!(
                    "min_millidegrees ({}) > max_millidegrees ({})",
                    jc.min_millidegrees, jc.max_millidegrees
                ),
            });
        }
        if jc.min_millidegrees < -MAX_JOINT_ANGLE_MILLIDEGREES
            || jc.max_millidegrees > MAX_JOINT_ANGLE_MILLIDEGREES
        {
            return Err(AssetSpecError::InvalidJointConstraint {
                joint_name: jc.joint_name.clone(),
                reason: format!(
                    "angle bounds [{}, {}] exceed ±{} millidegrees",
                    jc.min_millidegrees, jc.max_millidegrees, MAX_JOINT_ANGLE_MILLIDEGREES
                ),
            });
        }
        let span = i64::from(jc.max_millidegrees) - i64::from(jc.min_millidegrees);
        if span > i64::from(MAX_JOINT_ANGLE_MILLIDEGREES) {
            return Err(AssetSpecError::InvalidJointConstraint {
                joint_name: jc.joint_name.clone(),
                reason: format!(
                    "angular span ({span}) exceeds full turn ({MAX_JOINT_ANGLE_MILLIDEGREES} millidegrees)"
                ),
            });
        }
    }

    if spec.audio2face_blendshapes && !spec.rigging.is_deformable() {
        return Err(AssetSpecError::Audio2FaceRequiresRiggedAsset);
    }

    if !spec.style_bible.require_delighted_albedo {
        return Err(AssetSpecError::DelightedAlbedoRequired);
    }

    let (m_min, m_max) = spec.style_bible.metallic_range_permille;
    if m_min > m_max || m_max > 1_000 {
        return Err(AssetSpecError::InvalidPbrRange {
            channel: "metallic",
            min_permille: m_min,
            max_permille: m_max,
        });
    }

    let (r_min, r_max) = spec.style_bible.roughness_range_permille;
    if r_min > r_max || r_max > 1_000 {
        return Err(AssetSpecError::InvalidPbrRange {
            channel: "roughness",
            min_permille: r_min,
            max_permille: r_max,
        });
    }

    let stages = build_compile_stages(spec);
    let spec_blake3 = spec.compute_blake3();

    Ok(AssetCompilePlan {
        asset_id: spec.asset_id.clone(),
        prefab_uri: spec.prefab_uri.clone(),
        pipeline: spec.pipeline,
        commercial_fallback: spec.commercial_fallback,
        rigging: spec.rigging,
        stages,
        expected_blendshape_count: if spec.audio2face_blendshapes {
            AUDIO2FACE_BLENDSHAPE_COUNT
        } else {
            0
        },
        target_texture_resolution_px: spec.style_bible.microsurface_tier.texture_resolution_px(),
        spec_blake3,
        spec: spec.clone(),
    })
}

fn validate_collider(collider: PrefabColliderSpec) -> Result<(), AssetSpecError> {
    match collider {
        PrefabColliderSpec::Box { half_extents_um } => {
            for (axis, ext) in half_extents_um.iter().enumerate() {
                if *ext <= 0 {
                    return Err(AssetSpecError::InvalidCollider(format!(
                        "Box half_extents_um[{axis}] must be positive, got {ext}"
                    )));
                }
            }
        }
        PrefabColliderSpec::Capsule {
            half_cylinder_height_um,
            radius_um,
        } => {
            if half_cylinder_height_um <= 0 || radius_um <= 0 {
                return Err(AssetSpecError::InvalidCollider(format!(
                    "Capsule requires positive half_cylinder_height_um ({half_cylinder_height_um}) and radius_um ({radius_um})"
                )));
            }
        }
        PrefabColliderSpec::Sphere { radius_um } => {
            if radius_um <= 0 {
                return Err(AssetSpecError::InvalidCollider(format!(
                    "Sphere radius_um must be positive, got {radius_um}"
                )));
            }
        }
    }
    Ok(())
}

fn build_compile_stages(spec: &AssetSpecDocument) -> Vec<AssetCompileStage> {
    let mut stages = Vec::with_capacity(10);

    // 1. Geometry synthesis
    match spec.pipeline {
        AssetPipelineRoute::HardSurfaceBlenderGeoNodes => {
            stages.push(AssetCompileStage::BlenderGeoNodesHardSurface);
        }
        AssetPipelineRoute::OrganicTrellisPartCrafterQuadWild => {
            stages.push(AssetCompileStage::Trellis2PartCrafterOrganic);
        }
        AssetPipelineRoute::HybridWatertightAssembly => {
            stages.push(AssetCompileStage::BlenderGeoNodesHardSurface);
            stages.push(AssetCompileStage::Trellis2PartCrafterOrganic);
            stages.push(AssetCompileStage::HybridWatertightAssemblyMerge);
        }
    }

    // 2. Retopology & meshlet clusterization (static skips QuadWild)
    if spec.rigging.is_deformable() {
        stages.push(AssetCompileStage::QuadWildQuadRetopology);
    }
    stages.push(AssetCompileStage::MeshOptimizerClusterize64v124t);

    // 3. De-lighted OpenPBR texture synthesis + Style Bible micro-surface layering
    stages.push(AssetCompileStage::HunyuanPaintMaterialAnythingDelight);
    stages.push(AssetCompileStage::OpenPbrStyleBibleMicroSurface);

    // 4. Rigging & facial blendshapes
    match spec.rigging {
        RiggingProfile::StaticMeshOptimizerOnly => {}
        RiggingProfile::HumanoidMakeItAnimatable => {
            stages.push(AssetCompileStage::MakeItAnimatableHumanoidRig);
        }
        RiggingProfile::QuadrupedUniRig => {
            stages.push(AssetCompileStage::UniRigQuadrupedRig);
        }
        RiggingProfile::MechanicalMagicArticulate => {
            stages.push(AssetCompileStage::MagicArticulateMechanicalRig);
        }
    }
    if spec.audio2face_blendshapes {
        stages.push(AssetCompileStage::Audio2Face3DV3Blendshapes52);
    }

    // 5. Headless 3-stage Studio QC gate & CAS Prefab emission
    stages.push(AssetCompileStage::StudioQcThreeStageGate);
    stages.push(AssetCompileStage::CasPrefabEmit);
    stages
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hash_collider(hasher: &mut blake3::Hasher, collider: PrefabColliderSpec) {
    match collider {
        PrefabColliderSpec::Box { half_extents_um } => {
            hasher.update(&[1]);
            for axis in half_extents_um {
                hasher.update(&axis.to_le_bytes());
            }
        }
        PrefabColliderSpec::Capsule {
            half_cylinder_height_um,
            radius_um,
        } => {
            hasher.update(&[2]);
            hasher.update(&half_cylinder_height_um.to_le_bytes());
            hasher.update(&radius_um.to_le_bytes());
        }
        PrefabColliderSpec::Sphere { radius_um } => {
            hasher.update(&[3]);
            hasher.update(&radius_um.to_le_bytes());
        }
    }
}

fn hash_ir_value(hasher: &mut blake3::Hasher, value: &IrValue) {
    match value {
        IrValue::Bool(b) => {
            hasher.update(&[1, u8::from(*b)]);
        }
        IrValue::IntMicrometers(v) => {
            hasher.update(&[2]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::Int(v) => {
            hasher.update(&[3]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::FixedPermille(v) => {
            hasher.update(&[4]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::Symbol(s) => {
            hasher.update(&[5]);
            hash_str(hasher, s);
        }
        IrValue::List(items) => {
            hasher.update(&[6]);
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_ir_value(hasher, item);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefabCatalog;

    fn sample_hard_surface_weapon_spec() -> AssetSpecDocument {
        let mut sockets = BTreeMap::new();
        sockets.insert(
            "grip_hand".to_owned(),
            SemanticSocket {
                name: "grip_hand".to_owned(),
                local_offset_um: [0, -60_000, 180_000],
                local_yaw_micro_rad: 0,
            },
        );
        sockets.insert(
            "bolt_muzzle".to_owned(),
            SemanticSocket {
                name: "bolt_muzzle".to_owned(),
                local_offset_um: [0, 35_000, -450_000],
                local_yaw_micro_rad: 0,
            },
        );
        sockets.insert(
            "sight_eye_10cm".to_owned(),
            SemanticSocket {
                name: "sight_eye_10cm".to_owned(),
                local_offset_um: [0, 85_000, 260_000],
                local_yaw_micro_rad: 0,
            },
        );

        let mut default_fields = BTreeMap::new();
        default_fields.insert("era".to_owned(), IrValue::Symbol("song_1122".to_owned()));
        default_fields.insert("mass_grams".to_owned(), IrValue::Int(3_250));

        AssetSpecDocument {
            asset_id: "shenbi_crossbow_10cm_v1".to_owned(),
            prefab_uri: PrefabRef::try_new("cas://qinghe_1122/weapons/shenbi_crossbow_10cm_v1")
                .unwrap(),
            pipeline: AssetPipelineRoute::HardSurfaceBlenderGeoNodes,
            commercial_fallback: None,
            bounds_um: BoundsUm {
                min_um: [-380_000, -100_000, -450_000],
                max_um: [380_000, 120_000, 350_000],
            },
            walkway_clearance_um: 0,
            sockets,
            collider: PrefabColliderSpec::Box {
                half_extents_um: [380_000, 110_000, 400_000],
            },
            rigging: RiggingProfile::MechanicalMagicArticulate,
            joint_constraints: vec![
                JointAxisConstraint {
                    joint_name: "trigger_lever".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: -25_000,
                    max_millidegrees: 5_000,
                },
                JointAxisConstraint {
                    joint_name: "bow_limb_left".to_owned(),
                    axis: JointAxis::YawY,
                    min_millidegrees: 0,
                    max_millidegrees: 28_000,
                },
            ],
            audio2face_blendshapes: false,
            style_bible: StyleBibleProfile {
                microsurface_tier: MicroSurfaceTier::CloseUp10Cm8K,
                require_delighted_albedo: true,
                metallic_range_permille: (0, 920),
                roughness_range_permille: (180, 820),
            },
            default_fields,
        }
    }

    fn sample_humanoid_character_spec() -> AssetSpecDocument {
        let mut sockets = BTreeMap::new();
        sockets.insert(
            "right_hand_weapon".to_owned(),
            SemanticSocket {
                name: "right_hand_weapon".to_owned(),
                local_offset_um: [320_000, 920_000, -120_000],
                local_yaw_micro_rad: 0,
            },
        );
        sockets.insert(
            "dialogue_head_anchor".to_owned(),
            SemanticSocket {
                name: "dialogue_head_anchor".to_owned(),
                local_offset_um: [0, 1_640_000, -80_000],
                local_yaw_micro_rad: 0,
            },
        );

        AssetSpecDocument {
            asset_id: "qinghe_captain_hero_v1".to_owned(),
            prefab_uri: PrefabRef::try_new("cas://qinghe_1122/characters/captain_hero_v1")
                .unwrap(),
            pipeline: AssetPipelineRoute::OrganicTrellisPartCrafterQuadWild,
            commercial_fallback: Some(CommercialFallbackChannel::RodinGen25),
            bounds_um: BoundsUm {
                min_um: [-380_000, 0, -260_000],
                max_um: [380_000, 1_820_000, 260_000],
            },
            walkway_clearance_um: 900_000,
            sockets,
            collider: PrefabColliderSpec::Capsule {
                half_cylinder_height_um: 560_000,
                radius_um: 350_000,
            },
            rigging: RiggingProfile::HumanoidMakeItAnimatable,
            joint_constraints: vec![
                JointAxisConstraint {
                    joint_name: "neck".to_owned(),
                    axis: JointAxis::YawY,
                    min_millidegrees: -75_000,
                    max_millidegrees: 75_000,
                },
                JointAxisConstraint {
                    joint_name: "left_elbow".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: 0,
                    max_millidegrees: 145_000,
                },
                JointAxisConstraint {
                    joint_name: "right_knee".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: 0,
                    max_millidegrees: 140_000,
                },
            ],
            audio2face_blendshapes: true,
            style_bible: StyleBibleProfile {
                microsurface_tier: MicroSurfaceTier::CloseUp10Cm8K,
                require_delighted_albedo: true,
                metallic_range_permille: (0, 880),
                roughness_range_permille: (250, 900),
            },
            default_fields: BTreeMap::new(),
        }
    }

    fn sample_quadruped_warhorse_spec() -> AssetSpecDocument {
        let mut sockets = BTreeMap::new();
        sockets.insert(
            "saddle_rider_mount".to_owned(),
            SemanticSocket {
                name: "saddle_rider_mount".to_owned(),
                local_offset_um: [0, 1_540_000, 80_000],
                local_yaw_micro_rad: 0,
            },
        );
        sockets.insert(
            "rein_bit_left".to_owned(),
            SemanticSocket {
                name: "rein_bit_left".to_owned(),
                local_offset_um: [-160_000, 1_650_000, -1_020_000],
                local_yaw_micro_rad: 0,
            },
        );

        AssetSpecDocument {
            asset_id: "song_armored_warhorse_v1".to_owned(),
            prefab_uri: PrefabRef::try_new("cas://qinghe_1122/mounts/song_warhorse_v1").unwrap(),
            pipeline: AssetPipelineRoute::HybridWatertightAssembly,
            commercial_fallback: Some(CommercialFallbackChannel::RodinGen25),
            bounds_um: BoundsUm {
                min_um: [-480_000, 0, -1_250_000],
                max_um: [480_000, 2_050_000, 1_150_000],
            },
            walkway_clearance_um: 1_200_000,
            sockets,
            collider: PrefabColliderSpec::Box {
                half_extents_um: [480_000, 1_025_000, 1_200_000],
            },
            rigging: RiggingProfile::QuadrupedUniRig,
            joint_constraints: vec![
                JointAxisConstraint {
                    joint_name: "neck_base".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: -45_000,
                    max_millidegrees: 55_000,
                },
                JointAxisConstraint {
                    joint_name: "front_left_knee".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: -115_000,
                    max_millidegrees: 15_000,
                },
                JointAxisConstraint {
                    joint_name: "hind_right_hock".to_owned(),
                    axis: JointAxis::PitchX,
                    min_millidegrees: -95_000,
                    max_millidegrees: 35_000,
                },
            ],
            audio2face_blendshapes: false,
            style_bible: StyleBibleProfile {
                microsurface_tier: MicroSurfaceTier::MidRange4K,
                require_delighted_albedo: true,
                metallic_range_permille: (0, 850),
                roughness_range_permille: (220, 920),
            },
            default_fields: BTreeMap::new(),
        }
    }

    #[test]
    fn hard_surface_weapon_10cm_8k_ron_roundtrip_and_prefab_registration() {
        let spec = sample_hard_surface_weapon_spec();
        let ron_text = spec.to_ron_pretty().expect("serialize weapon asset_spec");
        assert!(!ron_text.contains("Quat"));

        let parsed = AssetSpecDocument::from_ron_str(&ron_text).expect("parse weapon asset_spec");
        assert_eq!(parsed, spec);

        let plan = validate_asset_spec(&parsed).expect("validate weapon spec");
        assert_eq!(plan.target_texture_resolution_px, 8_192);
        assert_eq!(plan.expected_blendshape_count, 0);
        assert_eq!(plan.spec_blake3.len(), 64);
        assert_eq!(plan.spec_blake3, parsed.compute_blake3());
        assert_eq!(
            plan.stages,
            vec![
                AssetCompileStage::BlenderGeoNodesHardSurface,
                AssetCompileStage::QuadWildQuadRetopology,
                AssetCompileStage::MeshOptimizerClusterize64v124t,
                AssetCompileStage::HunyuanPaintMaterialAnythingDelight,
                AssetCompileStage::OpenPbrStyleBibleMicroSurface,
                AssetCompileStage::MagicArticulateMechanicalRig,
                AssetCompileStage::StudioQcThreeStageGate,
                AssetCompileStage::CasPrefabEmit,
            ]
        );

        let mut catalog = PrefabCatalog::new();
        let prefab_def = plan.to_prefab_definition();
        catalog
            .register(prefab_def.clone())
            .expect("register weapon prefab");
        let registered = catalog.get(&spec.prefab_uri).expect("prefab present");
        assert_eq!(registered.sockets.len(), 3);
        assert_eq!(
            registered.default_fields.get("mass_grams"),
            Some(&IrValue::Int(3_250))
        );
        assert_eq!(
            registered.default_fields.get("microsurface_tier"),
            Some(&IrValue::Symbol("closeup_10cm_8k".to_owned()))
        );
    }

    #[test]
    fn static_hard_surface_architecture_skips_quadwild() {
        let mut spec = sample_hard_surface_weapon_spec();
        spec.asset_id = "song_watchtower_beam_v1".to_owned();
        spec.prefab_uri = PrefabRef::try_new("cas://qinghe_1122/arch/watchtower_beam_v1").unwrap();
        spec.rigging = RiggingProfile::StaticMeshOptimizerOnly;
        spec.joint_constraints.clear();
        spec.walkway_clearance_um = 1_500_000;
        spec.style_bible.microsurface_tier = MicroSurfaceTier::Vista2K;

        let plan = validate_asset_spec(&spec).expect("valid static architecture spec");
        assert_eq!(plan.target_texture_resolution_px, 2_048);
        assert!(!plan.stages.contains(&AssetCompileStage::QuadWildQuadRetopology));
        assert!(plan
            .stages
            .contains(&AssetCompileStage::MeshOptimizerClusterize64v124t));
    }

    #[test]
    fn humanoid_52_blendshapes_ron_roundtrip_and_plan() {
        let spec = sample_humanoid_character_spec();
        let ron_text = spec.to_ron_pretty().expect("serialize humanoid spec");
        let parsed = AssetSpecDocument::from_ron_str(&ron_text).expect("parse humanoid spec");
        assert_eq!(parsed, spec);

        let plan = validate_asset_spec(&parsed).expect("validate humanoid spec");
        assert_eq!(plan.expected_blendshape_count, AUDIO2FACE_BLENDSHAPE_COUNT);
        assert_eq!(plan.target_texture_resolution_px, 8_192);
        assert_eq!(
            plan.commercial_fallback,
            Some(CommercialFallbackChannel::RodinGen25)
        );
        assert_eq!(
            plan.stages,
            vec![
                AssetCompileStage::Trellis2PartCrafterOrganic,
                AssetCompileStage::QuadWildQuadRetopology,
                AssetCompileStage::MeshOptimizerClusterize64v124t,
                AssetCompileStage::HunyuanPaintMaterialAnythingDelight,
                AssetCompileStage::OpenPbrStyleBibleMicroSurface,
                AssetCompileStage::MakeItAnimatableHumanoidRig,
                AssetCompileStage::Audio2Face3DV3Blendshapes52,
                AssetCompileStage::StudioQcThreeStageGate,
                AssetCompileStage::CasPrefabEmit,
            ]
        );

        let mut catalog = PrefabCatalog::new();
        catalog
            .register(plan.to_prefab_definition())
            .expect("register humanoid prefab");
        assert_eq!(
            catalog
                .get(&spec.prefab_uri)
                .unwrap()
                .default_fields
                .get("audio2face_blendshapes"),
            Some(&IrValue::Int(52))
        );
    }

    #[test]
    fn quadruped_warhorse_unirig_ron_roundtrip_and_plan() {
        let spec = sample_quadruped_warhorse_spec();
        let ron_text = spec.to_ron_pretty().expect("serialize warhorse spec");
        let parsed = AssetSpecDocument::from_ron_str(&ron_text).expect("parse warhorse spec");
        assert_eq!(parsed, spec);

        let plan = validate_asset_spec(&parsed).expect("validate warhorse spec");
        assert_eq!(plan.expected_blendshape_count, 0);
        assert_eq!(plan.target_texture_resolution_px, 4_096);
        assert_eq!(
            plan.stages,
            vec![
                AssetCompileStage::BlenderGeoNodesHardSurface,
                AssetCompileStage::Trellis2PartCrafterOrganic,
                AssetCompileStage::HybridWatertightAssemblyMerge,
                AssetCompileStage::QuadWildQuadRetopology,
                AssetCompileStage::MeshOptimizerClusterize64v124t,
                AssetCompileStage::HunyuanPaintMaterialAnythingDelight,
                AssetCompileStage::OpenPbrStyleBibleMicroSurface,
                AssetCompileStage::UniRigQuadrupedRig,
                AssetCompileStage::StudioQcThreeStageGate,
                AssetCompileStage::CasPrefabEmit,
            ]
        );

        let mut catalog = PrefabCatalog::new();
        catalog
            .register(plan.to_prefab_definition())
            .expect("register warhorse prefab");
        assert!(catalog.get(&spec.prefab_uri).is_some());
    }

    #[test]
    fn validation_catches_all_anti_hallucination_contract_violations() {
        // 1. Non-cas:// URI
        let mut bad_uri = sample_hard_surface_weapon_spec();
        bad_uri.prefab_uri = PrefabRef("https://cdn.example/bad.glb".to_owned());
        assert!(matches!(
            validate_asset_spec(&bad_uri),
            Err(AssetSpecError::InvalidPrefabUri(_))
        ));

        // 2. Degenerate zero-volume bounds
        let mut flat = sample_hard_surface_weapon_spec();
        flat.bounds_um.max_um[1] = flat.bounds_um.min_um[1];
        assert!(matches!(
            validate_asset_spec(&flat),
            Err(AssetSpecError::DegenerateBounds { .. })
        ));

        // 3. Socket hallucinated far outside expanded hull
        let mut bad_socket = sample_hard_surface_weapon_spec();
        bad_socket.sockets.insert(
            "hallucinated_floating_mount".to_owned(),
            SemanticSocket {
                name: "hallucinated_floating_mount".to_owned(),
                local_offset_um: [0, 2_500_000, 0],
                local_yaw_micro_rad: 0,
            },
        );
        assert!(matches!(
            validate_asset_spec(&bad_socket),
            Err(AssetSpecError::SocketOutsideExpandedHull {
                axis: 1,
                ..
            })
        ));

        // 4. Inverted joint angle range
        let mut bad_joint = sample_humanoid_character_spec();
        bad_joint.joint_constraints[0].min_millidegrees = 90_000;
        bad_joint.joint_constraints[0].max_millidegrees = -10_000;
        assert!(matches!(
            validate_asset_spec(&bad_joint),
            Err(AssetSpecError::InvalidJointConstraint { .. })
        ));

        // 5. Duplicate joint axis
        let mut dup_joint = sample_humanoid_character_spec();
        let clone_jc = dup_joint.joint_constraints[0].clone();
        dup_joint.joint_constraints.push(clone_jc);
        assert!(matches!(
            validate_asset_spec(&dup_joint),
            Err(AssetSpecError::DuplicateJointAxisConstraint { .. })
        ));

        // 6. De-lighted albedo disabled
        let mut lit_albedo = sample_humanoid_character_spec();
        lit_albedo.style_bible.require_delighted_albedo = false;
        assert_eq!(
            validate_asset_spec(&lit_albedo),
            Err(AssetSpecError::DelightedAlbedoRequired)
        );

        // 7. Static mesh with Audio2Face 52 blendshapes
        let mut static_a2f = sample_hard_surface_weapon_spec();
        static_a2f.rigging = RiggingProfile::StaticMeshOptimizerOnly;
        static_a2f.joint_constraints.clear();
        static_a2f.audio2face_blendshapes = true;
        assert_eq!(
            validate_asset_spec(&static_a2f),
            Err(AssetSpecError::Audio2FaceRequiresRiggedAsset)
        );

        // 8. Static mesh with joint constraints
        let mut static_joints = sample_hard_surface_weapon_spec();
        static_joints.rigging = RiggingProfile::StaticMeshOptimizerOnly;
        assert!(matches!(
            validate_asset_spec(&static_joints),
            Err(AssetSpecError::StaticAssetHasJointConstraints { count: 2 })
        ));

        // 9. Out-of-bounds PBR roughness range
        let mut bad_pbr = sample_quadruped_warhorse_spec();
        bad_pbr.style_bible.roughness_range_permille = (900, 1_100);
        assert!(matches!(
            validate_asset_spec(&bad_pbr),
            Err(AssetSpecError::InvalidPbrRange {
                channel: "roughness",
                ..
            })
        ));

        // 10. Negative walkway clearance
        let mut neg_walk = sample_quadruped_warhorse_spec();
        neg_walk.walkway_clearance_um = -50_000;
        assert_eq!(
            validate_asset_spec(&neg_walk),
            Err(AssetSpecError::NegativeWalkwayClearance(-50_000))
        );
    }
}
