//! Quadruped Warhorse Gallop — Motion Matching + `JoltKccWorld` + Over-The-Shoulder Spring-Arm
//! + Presentation-Domain Mane/Tail `SpringBoneChain` One-Way Firewall Proof.
//!
//! Demonstrates that the exact same `nomos_*` microkernel seamlessly supports quadruped mounts
//! and third-person action cameras with zero kernel coupling:
//! 1. Embeds & validates `assets/song_warhorse.asset_spec.ron` (`RiggingProfile::QuadrupedUniRig`,
//!    4 hoof `SemanticSocket`s, leg `JointAxisConstraint`s).
//! 2. Builds a real quadruped [`AnimGraphDocument`] and bakes a deterministic
//!    [`MotionMatchingDatabase`] (`Idle`, `Trot`, `Canter`, `Gallop`) driving a real
//!    [`JoltKccWorld`] (`oxijolt` `CharacterVirtual`) stepping over a 25 cm obstacle curb and
//!    climbing a walkable inclined ramp at `1,000 km` LWC (`CellId(15_625, 0, -15_625)`).
//! 3. Resolves a real [`CameraPerspectiveMode::OverTheShoulder`] spring-arm anti-clipping camera
//!    via [`resolve_camera_rig_with_physics`] ignoring the warhorse owner body while clamping
//!    cleanly in front of a stone archway wall.
//! 4. Drives Presentation-domain [`SpringBoneChain`] mane & tail physics consuming ONLY
//!    `&SimWorldView<'_>`, proving bit-exact 120-tick BLAKE3 parity and zero
//!    `PresentationWorld -> SimWorld` feedback.

use std::collections::{BTreeMap, BTreeSet};

use glam::I64Vec3;
use nomos_anim::{
    evaluate_blended_pose, extract_root_motion_step, AnimClipSpec, AnimError, AnimGraphDocument,
    AnimKeyframe, BlendLayerSpec, BoneLocalTransform, BoneSpec, LayerPlaybackState,
    MotionMatchWeights, MotionMatchingDatabase, SkeletonRig, SpringBoneChain, SpringBoneConfig,
    TrajectoryQueryPoint,
};
use nomos_character::{
    resolve_camera_rig_with_physics, CameraPerspectiveMode, CameraRigInput, CharacterError,
    JoltKccWorld, KccConfig, KccGroundState, KccHandle, KccStepOutput, ResolvedCameraRig,
};
use nomos_core::{
    math::DetMath, CellId, Tick, WorldPos, MICROMETERS_PER_CENTIMETER, MICROMETERS_PER_METER,
};
use nomos_ecs::{
    define_pod_component, EcsError, EntityId, PresentationWorld, SimTransform, SimWorld,
    SimWorldView,
};
use nomos_physics::{
    BodyCreateDesc, BodyId, BodyMotionKind, ColliderShape, JoltPhysicsWorld, PhysicsError,
    PhysicsStepConfig,
};
use nomos_world_ir::{
    rotate_xz_um_by_yaw, validate_asset_spec, AssetCompilePlan, AssetSpecDocument, AssetSpecError,
    PrefabCatalog, WorldIrError,
};
use thiserror::Error;

/// Embedded declarative `.asset_spec.ron` for the Northern Song armored quadruped warhorse.
pub const SONG_WARHORSE_ASSET_SPEC_RON: &str =
    include_str!("../assets/song_warhorse.asset_spec.ron");

/// Non-zero LWC spatial cell (`1,000 km` from origin along `+X` and `-Z`: `15_625 * 64 m = 1,000,000 m`).
pub const WARHORSE_LWC_CELL: CellId = CellId::new(15_625, 0, -15_625);

/// Fixed simulation step duration (`60 Hz`).
pub const WARHORSE_DT_60HZ: f32 = 1.0_f32 / 60.0_f32;

/// Number of deterministic ticks simulated in the gallop benchmark (`2.0 s` at `60 Hz`).
pub const WARHORSE_BENCHMARK_TICKS: u64 = 120;

/// Quadruped gait classification selected by [`MotionMatchingDatabase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum WarhorseGait {
    Idle = 0,
    Trot = 1,
    Canter = 2,
    Gallop = 3,
}

impl WarhorseGait {
    /// Canonical animation clip identifier in the warhorse [`AnimGraphDocument`].
    #[inline]
    pub const fn clip_id(self) -> &'static str {
        match self {
            Self::Idle => "warhorse_idle",
            Self::Trot => "warhorse_trot",
            Self::Canter => "warhorse_canter",
            Self::Gallop => "warhorse_gallop",
        }
    }

    /// Maps a selected clip ID back to its gait enum.
    pub fn from_clip_id(clip_id: &str) -> Self {
        match clip_id {
            "warhorse_trot" => Self::Trot,
            "warhorse_canter" => Self::Canter,
            "warhorse_gallop" => Self::Gallop,
            _ => Self::Idle,
        }
    }
}

define_pod_component! {
    /// Authoritative POD component recording warhorse locomotion & Motion Matching state inside `SimWorld`.
    pub struct WarhorseSimState (
        name = "cartridge_fps_showcase::WarhorseSimState",
        version = 1,
    ) {
        /// Selected Motion Matching frame index inside the active gait clip.
        pub matched_frame_index: u32,
        /// Forward speed along `-Z` in millimeters/second.
        pub forward_speed_mm_s: i32,
        /// Motion Matching integer selection cost (clamped to `u64`).
        pub match_cost: u64,
        /// Active gait tag (`0=Idle, 1=Trot, 2=Canter, 3=Gallop`).
        pub gait_tag: u8,
        /// KCC ground contact state (`0=Grounded, 1=SlidingSteepSlope, 2=Airborne`).
        pub ground_state_tag: u8,
        /// Explicit zeroed ABI padding (`24` bytes total, `8`-byte aligned).
        pub _pad: [u8; 6],
    }
}

/// Errors produced by the quadruped warhorse simulation & presentation pipeline.
#[derive(Debug, Error)]
pub enum WarhorseError {
    #[error("warhorse asset_spec validation error: {0}")]
    AssetSpec(#[from] AssetSpecError),
    #[error("World IR catalog error: {0}")]
    WorldIr(#[from] WorldIrError),
    #[error("animation graph / spring-bone error: {0}")]
    Anim(#[from] AnimError),
    #[error("character KCC / camera error: {0}")]
    Character(#[from] CharacterError),
    #[error("physics world error: {0}")]
    Physics(#[from] PhysicsError),
    #[error("ECS error: {0}")]
    Ecs(#[from] EcsError),
    #[error("missing required warhorse socket '{0}'")]
    MissingSocket(&'static str),
    #[error("coordinate arithmetic overflow")]
    CoordinateOverflow,
}

/// Parses and validates `assets/song_warhorse.asset_spec.ron` via `nomos_world_ir::validate_asset_spec`.
pub fn load_and_validate_song_warhorse() -> Result<AssetCompilePlan, AssetSpecError> {
    let doc = AssetSpecDocument::from_ron_str(SONG_WARHORSE_ASSET_SPEC_RON)?;
    validate_asset_spec(&doc)
}

/// Builds the 12-bone quadruped [`AnimGraphDocument`] (`Idle`, `Trot`, `Canter`, `Gallop`) and
/// bakes its deterministic [`MotionMatchingDatabase`].
pub fn build_warhorse_anim_graph_and_db(
) -> Result<(AnimGraphDocument, MotionMatchingDatabase), AnimError> {
    let skeleton = SkeletonRig {
        name: "song_warhorse_unirig_v1".to_owned(),
        bones: vec![
            BoneSpec {
                name: "root".to_owned(),
                parent: None,
                bind_local: BoneLocalTransform::IDENTITY,
            },
            BoneSpec {
                name: "pelvis".to_owned(),
                parent: Some(0),
                bind_local: BoneLocalTransform {
                    translation_um: [0, 1_360_000, 320_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "spine".to_owned(),
                parent: Some(1),
                bind_local: BoneLocalTransform {
                    translation_um: [0, 120_000, -560_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "neck_base".to_owned(),
                parent: Some(2),
                bind_local: BoneLocalTransform {
                    translation_um: [0, 260_000, -480_000],
                    euler_micro_rad: [0, 180_000, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "front_left_shoulder".to_owned(),
                parent: Some(2),
                bind_local: BoneLocalTransform {
                    translation_um: [-220_000, -280_000, -340_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "front_left_knee".to_owned(),
                parent: Some(4),
                bind_local: BoneLocalTransform {
                    translation_um: [0, -540_000, 0],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "front_right_shoulder".to_owned(),
                parent: Some(2),
                bind_local: BoneLocalTransform {
                    translation_um: [220_000, -280_000, -340_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "front_right_knee".to_owned(),
                parent: Some(6),
                bind_local: BoneLocalTransform {
                    translation_um: [0, -540_000, 0],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "hind_left_hip".to_owned(),
                parent: Some(1),
                bind_local: BoneLocalTransform {
                    translation_um: [-230_000, -220_000, 380_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "hind_left_hock".to_owned(),
                parent: Some(8),
                bind_local: BoneLocalTransform {
                    translation_um: [0, -560_000, 0],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "hind_right_hip".to_owned(),
                parent: Some(1),
                bind_local: BoneLocalTransform {
                    translation_um: [230_000, -220_000, 380_000],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
            BoneSpec {
                name: "hind_right_hock".to_owned(),
                parent: Some(10),
                bind_local: BoneLocalTransform {
                    translation_um: [0, -560_000, 0],
                    euler_micro_rad: [0, 0, 0],
                    scale_permille: [1_000, 1_000, 1_000],
                },
            },
        ],
    };

    // 4 looping gait stride clips at 60 Hz with distinct deterministic speeds along -Z:
    // Idle = 0.0 m/s, Trot = 3.5 m/s, Canter = 6.5 m/s, Gallop = 11.0 m/s.
    let mut clips = BTreeMap::new();
    clips.insert(
        "warhorse_idle".to_owned(),
        build_stride_clip("warhorse_idle", 60, 0, 40_000, 60_000),
    );
    clips.insert(
        "warhorse_trot".to_owned(),
        build_stride_clip("warhorse_trot", 40, -2_333_333, 350_000, 520_000),
    );
    clips.insert(
        "warhorse_canter".to_owned(),
        build_stride_clip("warhorse_canter", 32, -3_466_667, 540_000, 780_000),
    );
    clips.insert(
        "warhorse_gallop".to_owned(),
        build_stride_clip("warhorse_gallop", 24, -4_400_000, 780_000, 1_050_000),
    );

    let doc = AnimGraphDocument {
        graph_id: "song_warhorse_quadruped_locomotion".to_owned(),
        skeleton,
        clips,
        masks: BTreeMap::new(),
        layers: vec![BlendLayerSpec {
            layer_id: "gait_primary".to_owned(),
            clip_id: "warhorse_gallop".to_owned(),
            weight_permille: 1_000,
            mask_name: None,
            use_slerp: true,
        }],
    };
    doc.validate()?;

    let db = MotionMatchingDatabase::from_anim_graph(
        &doc,
        &[10, 20, 30],
        MotionMatchWeights::default(),
    );
    Ok((doc, db))
}

fn build_stride_clip(
    clip_id: &str,
    duration_ticks: u32,
    stride_delta_z_um: i64,
    shoulder_swing_urad: i32,
    knee_flex_urad: i32,
) -> AnimClipSpec {
    let mid = duration_ticks / 2;

    let mut kf0_bones = BTreeMap::new();
    kf0_bones.insert(
        4,
        BoneLocalTransform {
            translation_um: [-220_000, -280_000, -340_000],
            euler_micro_rad: [0, shoulder_swing_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );
    kf0_bones.insert(
        5,
        BoneLocalTransform {
            translation_um: [0, -540_000, 0],
            euler_micro_rad: [0, -knee_flex_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );
    kf0_bones.insert(
        10,
        BoneLocalTransform {
            translation_um: [230_000, -220_000, 380_000],
            euler_micro_rad: [0, -shoulder_swing_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );

    let mut kf_mid_bones = BTreeMap::new();
    kf_mid_bones.insert(
        6,
        BoneLocalTransform {
            translation_um: [220_000, -280_000, -340_000],
            euler_micro_rad: [0, shoulder_swing_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );
    kf_mid_bones.insert(
        7,
        BoneLocalTransform {
            translation_um: [0, -540_000, 0],
            euler_micro_rad: [0, -knee_flex_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );
    kf_mid_bones.insert(
        8,
        BoneLocalTransform {
            translation_um: [-230_000, -220_000, 380_000],
            euler_micro_rad: [0, -shoulder_swing_urad, 0],
            scale_permille: [1_000, 1_000, 1_000],
        },
    );

    AnimClipSpec {
        clip_id: clip_id.to_owned(),
        sample_rate_hz: 60,
        duration_ticks,
        looping: true,
        keyframes: vec![
            AnimKeyframe {
                tick_offset: 0,
                bone_transforms: kf0_bones.clone(),
                root_pos_um: [0, 0, 0],
                root_yaw_micro_rad: 0,
            },
            AnimKeyframe {
                tick_offset: mid,
                bone_transforms: kf_mid_bones,
                root_pos_um: [0, 0, stride_delta_z_um / 2],
                root_yaw_micro_rad: 0,
            },
            AnimKeyframe {
                tick_offset: duration_ticks,
                bone_transforms: kf0_bones,
                root_pos_um: [0, 0, stride_delta_z_um],
                root_yaw_micro_rad: 0,
            },
        ],
    }
}

/// Configuration for Presentation-domain warhorse mane/tail spring-bone simulation.
///
/// Used to prove that mutating presentation parameters NEVER feeds back into [`SimWorld`].
#[derive(Clone, Debug)]
pub struct WarhorsePresentationTuning {
    pub initial_camera_origin: WorldPos,
    pub mane_config: SpringBoneConfig,
    pub tail_config: SpringBoneConfig,
}

impl Default for WarhorsePresentationTuning {
    fn default() -> Self {
        Self {
            initial_camera_origin: WARHORSE_LWC_CELL.origin_world_pos(),
            mane_config: SpringBoneConfig {
                segment_lengths_um: vec![160_000, 160_000, 160_000],
                stiffness: 0.14,
                damping: 0.20,
                gravity_m_s2: [0.0, -9.81, 0.0],
                rest_direction: [0.0, -0.8, 0.6],
                constraint_iterations: 6,
            },
            tail_config: SpringBoneConfig {
                segment_lengths_um: vec![220_000, 220_000, 220_000, 220_000],
                stiffness: 0.10,
                damping: 0.16,
                gravity_m_s2: [0.0, -9.81, 0.0],
                rest_direction: [0.0, -0.9, 0.435],
                constraint_iterations: 6,
            },
        }
    }
}

/// Snapshot emitted strictly by the Presentation-domain [`WarhorsePresentationRig`].
#[derive(Clone, Debug)]
pub struct WarhorsePresentationSnapshot {
    pub synced_tick: Tick,
    pub mane_tip_offset_m: [f32; 3],
    pub tail_tip_offset_m: [f32; 3],
    pub max_segment_length_drift_mm: f32,
    pub tail_motion_energy_sq: f32,
}

/// **PRESENTATION-DOMAIN ONLY** warhorse visual rig owning [`PresentationWorld`] and two
/// [`SpringBoneChain`]s (mane + tail).
///
/// Type-system firewall: [`Self::sync_from_sim_view`] ONLY accepts `&SimWorldView<'_>`,
/// making reverse writes into `SimWorld` a compile-time impossibility.
pub struct WarhorsePresentationRig {
    presentation: PresentationWorld,
    mane_socket_local_um: [i64; 3],
    tail_socket_local_um: [i64; 3],
    mane_chain: SpringBoneChain,
    tail_chain: SpringBoneChain,
    mane_rest_lengths_m: Vec<f32>,
    tail_rest_lengths_m: Vec<f32>,
}

impl WarhorsePresentationRig {
    /// Initializes the Presentation-only mane/tail chains anchored at the read-only initial pose.
    pub fn new(
        sim: &SimWorldView<'_>,
        warhorse_entity: EntityId,
        plan: &AssetCompilePlan,
        tuning: WarhorsePresentationTuning,
    ) -> Result<Self, WarhorseError> {
        let mane_socket_local_um = plan
            .spec
            .sockets
            .get("mane_crest_anchor")
            .ok_or(WarhorseError::MissingSocket("mane_crest_anchor"))?
            .local_offset_um;
        let tail_socket_local_um = plan
            .spec
            .sockets
            .get("tail_dock_anchor")
            .ok_or(WarhorseError::MissingSocket("tail_dock_anchor"))?
            .local_offset_um;

        let tf = sim
            .get_component::<SimTransform>(warhorse_entity)
            .unwrap_or_default();
        let mane_anchor = socket_world_pos(tf.position, mane_socket_local_um, tf.yaw_micro_rad);
        let tail_anchor = socket_world_pos(tf.position, tail_socket_local_um, tf.yaw_micro_rad);

        let mane_rest_lengths_m = tuning
            .mane_config
            .segment_lengths_um
            .iter()
            .map(|&l| DetMath::canonicalize_f32((l as f32) * 1e-6_f32))
            .collect();
        let tail_rest_lengths_m = tuning
            .tail_config
            .segment_lengths_um
            .iter()
            .map(|&l| DetMath::canonicalize_f32((l as f32) * 1e-6_f32))
            .collect();

        let mane_chain = SpringBoneChain::new(mane_anchor, tuning.mane_config)?;
        let tail_chain = SpringBoneChain::new(tail_anchor, tuning.tail_config)?;
        let mut presentation = PresentationWorld::new(tuning.initial_camera_origin);
        presentation.sync_from_sim(sim);

        Ok(Self {
            presentation,
            mane_socket_local_um,
            tail_socket_local_um,
            mane_chain,
            tail_chain,
            mane_rest_lengths_m,
            tail_rest_lengths_m,
        })
    }

    /// One-way Presentation update consuming **ONLY** `&SimWorldView<'_>`.
    pub fn sync_from_sim_view(
        &mut self,
        sim: &SimWorldView<'_>,
        warhorse_entity: EntityId,
        camera_origin: WorldPos,
        dt_s: f32,
    ) -> WarhorsePresentationSnapshot {
        self.presentation.set_camera_origin(camera_origin);
        let report = self.presentation.sync_from_sim(sim);

        if let Some(tf) = sim.get_component::<SimTransform>(warhorse_entity) {
            let mane_anchor =
                socket_world_pos(tf.position, self.mane_socket_local_um, tf.yaw_micro_rad);
            let tail_anchor =
                socket_world_pos(tf.position, self.tail_socket_local_um, tf.yaw_micro_rad);
            self.mane_chain.step(mane_anchor, dt_s);
            self.tail_chain.step(tail_anchor, dt_s);
        }

        let mane_offs = self.mane_chain.anchor_relative_offsets_m();
        let tail_offs = self.tail_chain.anchor_relative_offsets_m();
        let max_drift_m = max_chain_length_drift_m(mane_offs, &self.mane_rest_lengths_m)
            .max(max_chain_length_drift_m(tail_offs, &self.tail_rest_lengths_m));

        WarhorsePresentationSnapshot {
            synced_tick: report.synced_tick,
            mane_tip_offset_m: *mane_offs.last().unwrap_or(&[0.0, 0.0, 0.0]),
            tail_tip_offset_m: *tail_offs.last().unwrap_or(&[0.0, 0.0, 0.0]),
            max_segment_length_drift_mm: DetMath::canonicalize_f32(max_drift_m * 1_000.0),
            tail_motion_energy_sq: self.tail_chain.motion_energy_sq(),
        }
    }

    /// Borrows the downstream [`PresentationWorld`].
    #[inline]
    pub fn presentation_world(&self) -> &PresentationWorld {
        &self.presentation
    }
}

/// Complete telemetry report emitted after a 120-tick quadruped warhorse gallop run.
#[derive(Clone, Debug)]
pub struct WarhorseGallopReport {
    pub asset_spec_blake3: String,
    pub lwc_cell: CellId,
    pub ticks_simulated: u64,
    pub start_pos: WorldPos,
    pub mid_obstacle_pos: WorldPos,
    pub end_pos: WorldPos,
    pub forward_distance_m: f64,
    pub total_elevation_gain_m: f64,
    pub selected_gaits: Vec<WarhorseGait>,
    pub final_ground_state: KccGroundState,
    pub camera_occluded_by_wall: bool,
    pub camera_wall_occluder_body: Option<BodyId>,
    pub camera_open_after_wall: bool,
    pub camera_occluded_boom_fraction: f32,
    pub last_presentation: Option<WarhorsePresentationSnapshot>,
    pub pose_digest_blake3: [u8; 32],
    pub kcc_state_blake3: [u8; 32],
    pub sim_world_blake3: [u8; 32],
    pub trajectory_blake3: [u8; 32],
}

/// End-to-end deterministic quadruped warhorse simulation harness.
pub struct WarhorseGallopHarness {
    plan: AssetCompilePlan,
    catalog: PrefabCatalog,
    anim_graph: AnimGraphDocument,
    motion_db: MotionMatchingDatabase,
    kcc_world: JoltKccWorld,
    kcc_handle: KccHandle,
    camera_physics: JoltPhysicsWorld,
    owner_body: BodyId,
    wall_body: BodyId,
    sim: SimWorld,
    warhorse_entity: EntityId,
    origin: WorldPos,
}

impl WarhorseGallopHarness {
    /// Constructs a deterministic 1,000 km LWC quadruped warhorse arena featuring:
    /// - Flat courtyard floor (`y = 0`),
    /// - 25 cm stone curb obstacle (`z ∈ [-6.0 m, -2.5 m]`, `y = 0.25 m`),
    /// - 11.46° walkable inclined ramp (`z ∈ [-5.7 m, -11.7 m]`),
    /// - Elevated ridge plateau (`y = 1.45 m`, `z <= -11.5 m`),
    /// - Masonry gatehouse wall behind the starting yard (`z = +1.8 m`) for Over-The-Shoulder
    ///   spring-arm anti-clipping verification.
    pub fn new() -> Result<Self, WarhorseError> {
        let plan = load_and_validate_song_warhorse()?;
        let mut catalog = PrefabCatalog::new();
        catalog.register(plan.to_prefab_definition())?;

        for required_socket in [
            "hoof_front_left",
            "hoof_front_right",
            "hoof_hind_left",
            "hoof_hind_right",
            "saddle_rider_mount",
            "mane_crest_anchor",
            "tail_dock_anchor",
        ] {
            if !plan.spec.sockets.contains_key(required_socket) {
                return Err(WarhorseError::MissingSocket(required_socket));
            }
        }

        let (anim_graph, motion_db) = build_warhorse_anim_graph_and_db()?;
        let origin = WARHORSE_LWC_CELL.origin_world_pos();
        let m = MICROMETERS_PER_METER;
        let cm = MICROMETERS_PER_CENTIMETER;

        let mut kcc_world = JoltKccWorld::new(WARHORSE_LWC_CELL)?;
        let kcc_cfg = KccConfig {
            capsule_radius_um: 50 * cm,
            capsule_half_height_um: 60 * cm,
            max_step_up_um: 35 * cm, // Easily climbs 25 cm obstacle curb
            max_walkable_slope_micro_rad: 785_398, // ~45 deg
        };
        let kcc_handle = kcc_world.create_humanoid_kcc(kcc_cfg, origin)?;

        // 1. Base ground floor (top at y = 0.0 m, spanning z in [-30m, +10m]).
        kcc_world.add_static_box_collider(
            translate_checked(origin, I64Vec3::new(0, -500_000, -10 * m))?,
            I64Vec3::new(10 * m, 500_000, 20 * m),
        )?;
        // 2. 25 cm stone curb obstacle (z in [-6.0 m, -2.5 m], top at y = 0.25 m).
        kcc_world.add_static_box_collider(
            translate_checked(origin, I64Vec3::new(0, 125_000, -4_250_000))?,
            I64Vec3::new(5 * m, 125_000, 1_750_000),
        )?;
        // 3. Walkable ~11.46° (200_000 μrad pitch around +X) inclined ramp rising along -Z.
        kcc_world.add_oriented_static_box_collider(
            translate_checked(origin, I64Vec3::new(0, 850_000, -9_960_000))?,
            I64Vec3::new(5 * m, 250_000, 4_500_000),
            0,
            200_000,
            0,
        )?;
        // 4. Elevated ridge plateau (top at y = 1.45 m, z in [-25 m, -11.5 m]).
        kcc_world.add_static_box_collider(
            translate_checked(origin, I64Vec3::new(0, 1_200_000, -18_250_000))?,
            I64Vec3::new(5 * m, 250_000, 6_750_000),
        )?;
        kcc_world.optimize_broad_phase();
        kcc_world.refresh_contacts(kcc_handle)?;

        // Dedicated camera spring-arm occlusion physics world anchored at the exact same LWC cell.
        let mut camera_physics = JoltPhysicsWorld::new(PhysicsStepConfig {
            anchor_cell: WARHORSE_LWC_CELL,
            ..PhysicsStepConfig::default()
        })?;
        // Owner warhorse kinematic collider at starting yard (MUST be ignored by spring arm).
        let owner_body = camera_physics.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Kinematic,
            shape: ColliderShape::Box {
                half_extents_um: I64Vec3::new(480_000, 1_040_000, 1_230_000),
            },
            position: translate_checked(origin, I64Vec3::new(0, 1_040_000, 0))?,
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.5,
            restitution: 0.0,
            allow_sleeping: false,
        })?;
        // Masonry gatehouse wall behind the starting yard: center z = +2.3 m, half_z = 0.5 m -> front face z = +1.8 m.
        let wall_body = camera_physics.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape: ColliderShape::Box {
                half_extents_um: I64Vec3::new(6 * m, 2_500_000, 500_000),
            },
            position: translate_checked(origin, I64Vec3::new(0, 2_500_000, 2_300_000))?,
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.6,
            restitution: 0.0,
            allow_sleeping: true,
        })?;
        camera_physics.optimize_broad_phase();

        let mut sim = SimWorld::new();
        let warhorse_entity = sim.spawn();
        sim.insert_component(
            warhorse_entity,
            SimTransform {
                position: origin,
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )?;
        sim.insert_component(warhorse_entity, WarhorseSimState::default())?;

        Ok(Self {
            plan,
            catalog,
            anim_graph,
            motion_db,
            kcc_world,
            kcc_handle,
            camera_physics,
            owner_body,
            wall_body,
            sim,
            warhorse_entity,
            origin,
        })
    }

    /// Validated warhorse `.asset_spec.ron` compilation plan.
    #[inline]
    pub fn compile_plan(&self) -> &AssetCompilePlan {
        &self.plan
    }

    /// Registered warhorse [`PrefabCatalog`].
    #[inline]
    pub fn prefab_catalog(&self) -> &PrefabCatalog {
        &self.catalog
    }

    /// Authoritative warhorse [`EntityId`].
    #[inline]
    pub const fn warhorse_entity(&self) -> EntityId {
        self.warhorse_entity
    }

    /// Wall occluder [`BodyId`] in the camera spring-arm physics world.
    #[inline]
    pub const fn wall_body(&self) -> BodyId {
        self.wall_body
    }

    /// Owner warhorse [`BodyId`] ignored by the camera spring arm.
    #[inline]
    pub const fn owner_body(&self) -> BodyId {
        self.owner_body
    }

    /// Resolves the [`CameraPerspectiveMode::OverTheShoulder`] spring-arm camera rig for `warhorse_pos`.
    pub fn resolve_over_the_shoulder_camera(
        &self,
        warhorse_pos: WorldPos,
        yaw_micro_rad: i32,
    ) -> Result<ResolvedCameraRig, WarhorseError> {
        let saddle_pivot = translate_checked(warhorse_pos, I64Vec3::new(0, 1_850_000, 0))?;
        let input = CameraRigInput::new(
            CameraPerspectiveMode::OverTheShoulder {
                arm_length_um: 3_600_000,     // 3.6 m trailing boom
                shoulder_offset_um: 650_000,  // 0.65 m rider shoulder offset
            },
            saddle_pivot,
            yaw_micro_rad,
            -80_000, // slight downward framing toward horse & terrain ahead
        )
        .with_ignored_owner_body(Some(self.owner_body))
        .with_anti_clip_margin_um(150_000);
        Ok(resolve_camera_rig_with_physics(&input, &self.camera_physics)?)
    }

    /// Runs the full 120-tick quadruped gallop benchmark (`Idle -> Trot -> Canter -> Gallop`).
    ///
    /// When `presentation_tuning` is `Some(tuning)`, drives the downstream Presentation-domain
    /// [`WarhorsePresentationRig`] (mane & tail [`SpringBoneChain`]s) strictly through
    /// `&SimWorldView<'_>`. When `None`, skips presentation entirely to prove zero feedback.
    pub fn run_120_tick_gallop(
        &mut self,
        presentation_tuning: Option<WarhorsePresentationTuning>,
    ) -> Result<WarhorseGallopReport, WarhorseError> {
        let mut pres_rig = match presentation_tuning {
            Some(tuning) => Some(WarhorsePresentationRig::new(
                &self.sim.view(),
                self.warhorse_entity,
                &self.plan,
                tuning,
            )?),
            None => None,
        };
        self.sim.clear_dirty_tracking();

        let start_pos = self.kcc_world.snapshot(self.kcc_handle)?.position;
        let mut mid_obstacle_pos = start_pos;
        let mut last_kcc: KccStepOutput = self.kcc_world.snapshot(self.kcc_handle)?;

        let mut traj_hasher = blake3::Hasher::new();
        traj_hasher.update(b"NOMOS_WARHORSE_GALLOP_120_V1");

        let mut gaits_seen = BTreeSet::new();
        let mut camera_occluded_by_wall = false;
        let mut camera_wall_occluder_body = None;
        let mut camera_occluded_boom_fraction = 1.0_f32;
        let mut camera_open_after_wall = false;
        let mut last_presentation = None;
        let mut final_pose_digest = [0_u8; 32];

        for tick_idx in 0..WARHORSE_BENCHMARK_TICKS {
            // Deterministic target speed ramp along -Z covering all 4 gait bands:
            // [0..15): Idle 0.0 m/s, [15..45): Trot 3.5 m/s, [45..75): Canter 6.5 m/s, [75..120): Gallop 11.0 m/s.
            let target_speed_mps: f32 = if tick_idx < 15 {
                0.0
            } else if tick_idx < 45 {
                3.5
            } else if tick_idx < 75 {
                6.5
            } else {
                11.0
            };

            let target_vel_z_um_s =
                DetMath::round_f64(-f64::from(target_speed_mps) * 1_000_000.0) as i64;
            let future_query = [
                TrajectoryQueryPoint {
                    future_offset_ticks: 10,
                    target_pos: WorldPos::from_micrometers(0, 0, (target_vel_z_um_s * 10) / 60),
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 20,
                    target_pos: WorldPos::from_micrometers(0, 0, (target_vel_z_um_s * 20) / 60),
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 30,
                    target_pos: WorldPos::from_micrometers(0, 0, (target_vel_z_um_s * 30) / 60),
                    facing_yaw_micro_rad: 0,
                },
            ];

            let matched = self
                .motion_db
                .query_best_frame(&future_query, [0, 0, target_vel_z_um_s])
                .ok_or_else(|| {
                    WarhorseError::Anim(AnimError::InvalidGraph(
                        "empty motion matching database".to_owned(),
                    ))
                })?;
            let gait = WarhorseGait::from_clip_id(&matched.clip_id);
            gaits_seen.insert(gait);

            // Extract authoritative root-motion displacement for the matched gait stride clip.
            let clip = &self.anim_graph.clips[&matched.clip_id];
            let next_frame = (matched.frame_index + 1) % clip.duration_ticks;
            let root_step = extract_root_motion_step(
                clip,
                Tick(tick_idx),
                matched.frame_index,
                next_frame,
            )?;
            // Convert tick root-motion delta to m/s velocity for real oxijolt CharacterVirtual KCC.
            let kcc_vz_mps =
                DetMath::canonicalize_f32(((root_step.delta_pos_um[2] as f64) * 60.0 * 1e-6) as f32);

            last_kcc = self
                .kcc_world
                .step_kcc(self.kcc_handle, [0.0, 0.0, kcc_vz_mps], WARHORSE_DT_60HZ)?;

            // Capture mid-run elevation right on the 25 cm stone curb obstacle (around z ≈ -4m, tick 62).
            if tick_idx == 62 {
                mid_obstacle_pos = last_kcc.position;
            }

            // Evaluate deterministic skeletal pose for the final tick to hash full quadruped bone rig.
            if tick_idx + 1 == WARHORSE_BENCHMARK_TICKS {
                let pose = evaluate_blended_pose(
                    &self.anim_graph,
                    &[LayerPlaybackState::new("gait_primary", matched.frame_index)],
                )?;
                final_pose_digest = pose.blake3_digest();
            }

            // Update authoritative SimWorld.
            let sim_tick = self.sim.advance_tick()?;
            let ground_tag = match last_kcc.ground_state {
                KccGroundState::Grounded => 0,
                KccGroundState::SlidingSteepSlope => 1,
                KccGroundState::Airborne => 2,
            };
            self.sim.insert_component(
                self.warhorse_entity,
                SimTransform {
                    position: last_kcc.position,
                    yaw_micro_rad: 0,
                    pitch_micro_rad: 0,
                },
            )?;
            self.sim.insert_component(
                self.warhorse_entity,
                WarhorseSimState {
                    matched_frame_index: matched.frame_index,
                    forward_speed_mm_s: DetMath::round_f32(-kcc_vz_mps * 1_000.0) as i32,
                    match_cost: matched.cost.min(u128::from(u64::MAX)) as u64,
                    gait_tag: gait as u8,
                    ground_state_tag: ground_tag,
                    _pad: [0; 6],
                },
            )?;

            // Resolve OverTheShoulder spring-arm camera rig (anti-clipping against stone wall).
            let cam = self.resolve_over_the_shoulder_camera(last_kcc.position, 0)?;
            if cam.occluded && !camera_occluded_by_wall {
                camera_occluded_by_wall = true;
                camera_wall_occluder_body = cam.occluding_body;
                camera_occluded_boom_fraction = cam.boom_fraction;
            }
            if tick_idx >= 80 && !cam.occluded && cam.boom_fraction == 1.0 {
                camera_open_after_wall = true;
            }

            // Downstream Presentation-domain mane/tail SpringBoneChain update strictly via &SimWorldView<'_>.
            if let Some(ref mut rig) = pres_rig {
                let snap = rig.sync_from_sim_view(
                    &self.sim.view(),
                    self.warhorse_entity,
                    cam.state.resolved_eye,
                    WARHORSE_DT_60HZ,
                );
                last_presentation = Some(snap);
            }
            self.sim.clear_dirty_tracking();

            // Hash authoritative tick trajectory (strictly SimWorld + KCC + MotionMatching only!).
            traj_hasher.update(&sim_tick.0.to_le_bytes());
            traj_hasher.update(&[gait as u8, ground_tag]);
            traj_hasher.update(&matched.frame_index.to_le_bytes());
            traj_hasher.update(bytemuck::bytes_of(&last_kcc.position));
            for v in last_kcc.linear_velocity_mps {
                traj_hasher.update(&v.to_bits().to_le_bytes());
            }
        }

        let end_pos = last_kcc.position;
        let rel_end = end_pos.region_relative_meters_f64(start_pos);
        let forward_distance_m = DetMath::canonicalize_f64(-rel_end.z);
        let total_elevation_gain_m = DetMath::canonicalize_f64(rel_end.y);

        Ok(WarhorseGallopReport {
            asset_spec_blake3: self.plan.spec_blake3.clone(),
            lwc_cell: self.origin.cell_id(),
            ticks_simulated: WARHORSE_BENCHMARK_TICKS,
            start_pos,
            mid_obstacle_pos,
            end_pos,
            forward_distance_m,
            total_elevation_gain_m,
            selected_gaits: gaits_seen.into_iter().collect(),
            final_ground_state: last_kcc.ground_state,
            camera_occluded_by_wall,
            camera_wall_occluder_body,
            camera_open_after_wall,
            camera_occluded_boom_fraction,
            last_presentation,
            pose_digest_blake3: final_pose_digest,
            kcc_state_blake3: self.kcc_world.state_digest(self.kcc_handle)?,
            sim_world_blake3: self.sim.state_hash_blake3(),
            trajectory_blake3: *traj_hasher.finalize().as_bytes(),
        })
    }
}

/// Runs the default 120-tick quadruped warhorse gallop showcase with full presentation spring-bones.
pub fn run_warhorse_gallop_showcase() -> Result<WarhorseGallopReport, WarhorseError> {
    let mut harness = WarhorseGallopHarness::new()?;
    harness.run_120_tick_gallop(Some(WarhorsePresentationTuning::default()))
}

fn translate_checked(base: WorldPos, delta: I64Vec3) -> Result<WorldPos, WarhorseError> {
    base.checked_translate(delta)
        .ok_or(WarhorseError::CoordinateOverflow)
}

fn socket_world_pos(root: WorldPos, local_um: [i64; 3], yaw_micro_rad: i32) -> WorldPos {
    let [rx, ry, rz] = rotate_xz_um_by_yaw(local_um, yaw_micro_rad);
    root.saturating_translate(I64Vec3::new(rx, ry, rz))
}

fn max_chain_length_drift_m(offsets: &[[f32; 3]], rest_lengths_m: &[f32]) -> f32 {
    let mut max_drift = 0.0_f32;
    for (idx, seg) in offsets.windows(2).enumerate() {
        let dx = seg[1][0] - seg[0][0];
        let dy = seg[1][1] - seg[0][1];
        let dz = seg[1][2] - seg[0][2];
        let len = DetMath::sqrt_f32(dx * dx + dy * dy + dz * dz);
        let rest = rest_lengths_m.get(idx).copied().unwrap_or(0.0);
        let drift = (len - rest).abs();
        if drift > max_drift {
            max_drift = drift;
        }
    }
    DetMath::canonicalize_f32(max_drift)
}

#[cfg(test)]
mod tests {
    use nomos_world_ir::{
        AssetCompileStage, AssetPipelineRoute, CommercialFallbackChannel, MicroSurfaceTier,
        RiggingProfile,
    };

    use super::*;

    #[test]
    fn song_warhorse_asset_spec_validates_quadruped_unirig_4_hooves_and_leg_joints() {
        assert!(
            !SONG_WARHORSE_ASSET_SPEC_RON.contains("Quat"),
            ".asset_spec.ron must contain zero raw quaternions"
        );
        let plan = load_and_validate_song_warhorse().expect("validate song_warhorse.asset_spec.ron");
        assert_eq!(plan.asset_id, "song_warhorse_quadruped_v1");
        assert_eq!(plan.pipeline, AssetPipelineRoute::HybridWatertightAssembly);
        assert_eq!(
            plan.commercial_fallback,
            Some(CommercialFallbackChannel::RodinGen25)
        );
        assert_eq!(plan.rigging, RiggingProfile::QuadrupedUniRig);
        assert_eq!(
            plan.spec.style_bible.microsurface_tier,
            MicroSurfaceTier::MidRange4K
        );
        assert!(plan.spec.style_bible.require_delighted_albedo);
        assert!(plan.stages.contains(&AssetCompileStage::UniRigQuadrupedRig));

        // All 4 hoof sockets + saddle + mane + tail sockets exist.
        for hoof in [
            "hoof_front_left",
            "hoof_front_right",
            "hoof_hind_left",
            "hoof_hind_right",
            "saddle_rider_mount",
            "mane_crest_anchor",
            "tail_dock_anchor",
        ] {
            assert!(
                plan.spec.sockets.contains_key(hoof),
                "missing required warhorse socket '{hoof}'"
            );
        }
        // Leg joints + neck joint constraints.
        assert!(plan.spec.joint_constraints.len() >= 9);

        let mut catalog = PrefabCatalog::new();
        catalog
            .register(plan.to_prefab_definition())
            .expect("register warhorse prefab");
        assert!(catalog.get(&plan.prefab_uri).is_some());
    }

    #[test]
    fn motion_matching_selects_all_four_quadruped_gaits_deterministically() {
        let (_graph, db) = build_warhorse_anim_graph_and_db().expect("build warhorse motion DB");
        assert!(db.len() >= 150);

        for (speed_mps, expected_clip) in [
            (0.0_f64, "warhorse_idle"),
            (3.5_f64, "warhorse_trot"),
            (6.5_f64, "warhorse_canter"),
            (11.0_f64, "warhorse_gallop"),
        ] {
            let vz = DetMath::round_f64(-speed_mps * 1_000_000.0) as i64;
            let query = [
                TrajectoryQueryPoint {
                    future_offset_ticks: 10,
                    target_pos: WorldPos::from_micrometers(0, 0, (vz * 10) / 60),
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 20,
                    target_pos: WorldPos::from_micrometers(0, 0, (vz * 20) / 60),
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 30,
                    target_pos: WorldPos::from_micrometers(0, 0, (vz * 30) / 60),
                    facing_yaw_micro_rad: 0,
                },
            ];
            let best = db.query_best_frame(&query, [0, 0, vz]).expect("match gait");
            assert_eq!(best.clip_id, expected_clip);
        }
    }

    #[test]
    fn warhorse_120_tick_gallop_obstacle_slope_spring_arm_and_zero_presentation_feedback() {
        // Run A: full PresentationWorld + mane/tail SpringBoneChains enabled.
        let mut harness_a = WarhorseGallopHarness::new().expect("init harness A");
        let expected_wall = harness_a.wall_body();
        let report_a = harness_a
            .run_120_tick_gallop(Some(WarhorsePresentationTuning::default()))
            .expect("run 120-tick gallop A");

        // Run B: NO PresentationWorld or SpringBoneChain stepping at all!
        let mut harness_b = WarhorseGallopHarness::new().expect("init harness B");
        let report_b = harness_b
            .run_120_tick_gallop(None)
            .expect("run 120-tick gallop B");

        // Run C: violently perturbed PresentationWorld (different camera origin + extreme spring gravity/stiffness)!
        let mut harness_c = WarhorseGallopHarness::new().expect("init harness C");
        let perturbed_tuning = WarhorsePresentationTuning {
            initial_camera_origin: WorldPos::from_micrometers(9_999_000_000, 50_000_000, 0),
            mane_config: SpringBoneConfig {
                segment_lengths_um: vec![160_000, 160_000, 160_000],
                stiffness: 0.85,
                damping: 0.05,
                gravity_m_s2: [12.0, -35.0, 20.0],
                rest_direction: [1.0, 0.0, 0.0],
                constraint_iterations: 8,
            },
            tail_config: SpringBoneConfig {
                segment_lengths_um: vec![220_000, 220_000, 220_000, 220_000],
                stiffness: 0.02,
                damping: 0.40,
                gravity_m_s2: [-8.0, -25.0, 15.0],
                rest_direction: [0.0, 0.0, 1.0],
                constraint_iterations: 8,
            },
        };
        let report_c = harness_c
            .run_120_tick_gallop(Some(perturbed_tuning))
            .expect("run 120-tick gallop C");

        // 1. Zero PresentationWorld -> SimWorld feedback & bit-exact 120-tick BLAKE3 parity!
        assert_eq!(report_a.trajectory_blake3, report_b.trajectory_blake3);
        assert_eq!(report_a.trajectory_blake3, report_c.trajectory_blake3);
        assert_eq!(report_a.sim_world_blake3, report_b.sim_world_blake3);
        assert_eq!(report_a.sim_world_blake3, report_c.sim_world_blake3);
        assert_eq!(report_a.kcc_state_blake3, report_b.kcc_state_blake3);
        assert_eq!(report_a.kcc_state_blake3, report_c.kcc_state_blake3);
        assert_eq!(report_a.pose_digest_blake3, report_b.pose_digest_blake3);

        // 2. All 4 gaits exercised deterministically by MotionMatchingDatabase.
        assert_eq!(
            report_a.selected_gaits,
            vec![
                WarhorseGait::Idle,
                WarhorseGait::Trot,
                WarhorseGait::Canter,
                WarhorseGait::Gallop,
            ]
        );

        // 3. Real oxijolt CharacterVirtual climbed the 25 cm obstacle curb AND the walkable slope in 1,000 km LWC!
        assert_eq!(report_a.lwc_cell, WARHORSE_LWC_CELL);
        assert_eq!(report_a.final_ground_state, KccGroundState::Grounded);
        assert!(
            report_a.forward_distance_m > 10.5,
            "expected > 10.5 m gallop travel along -Z, got {} m",
            report_a.forward_distance_m
        );
        let mid_elev_m =
            report_a.mid_obstacle_pos.region_relative_meters_f64(report_a.start_pos).y;
        assert!(
            mid_elev_m > 0.20,
            "expected warhorse to step onto 25 cm curb obstacle (>0.20 m), got {mid_elev_m} m"
        );
        assert!(
            report_a.total_elevation_gain_m > 1.20,
            "expected warhorse to ascend ramp onto 1.45 m ridge plateau (>1.20 m), got {} m",
            report_a.total_elevation_gain_m
        );

        // 4. OverTheShoulder spring-arm anti-clipping clamped against stone wall and cleared afterwards.
        assert!(report_a.camera_occluded_by_wall);
        assert_eq!(report_a.camera_wall_occluder_body, Some(expected_wall));
        assert!(report_a.camera_occluded_boom_fraction < 0.60);
        assert!(report_a.camera_open_after_wall);

        // 5. Presentation-domain mane/tail SpringBoneChains trailed backward (+Z) during -Z gallop
        //    and preserved segment lengths within < 1.0 mm!
        let pres = report_a
            .last_presentation
            .expect("presentation snapshot present");
        assert!(
            pres.tail_tip_offset_m[2] > 0.35,
            "expected tail spring chain to stream behind (+Z) at gallop, got {:?}",
            pres.tail_tip_offset_m
        );
        assert!(
            pres.mane_tip_offset_m[2] > 0.15,
            "expected mane spring chain to stream behind (+Z) at gallop, got {:?}",
            pres.mane_tip_offset_m
        );
        assert!(
            pres.max_segment_length_drift_mm < 1.0,
            "expected spring segment length drift < 1 mm, got {} mm",
            pres.max_segment_length_drift_mm
        );
        // Confirm perturbed presentation actually changed presentation visuals while SimWorld stayed bit-exact!
        let pres_c = report_c
            .last_presentation
            .expect("perturbed presentation snapshot");
        assert_ne!(pres.mane_tip_offset_m, pres_c.mane_tip_offset_m);

        // 6. Verify owner_body is strictly ignored by OverTheShoulder spring-arm even when looking +Z
        //    right from the starting yard (boom extends -Z through open space, zero self-clipping).
        let open_yard_cam = harness_a
            .resolve_over_the_shoulder_camera(report_a.start_pos, 3_141_593)
            .expect("resolve open-yard OTS camera");
        assert!(!open_yard_cam.occluded);
        assert_eq!(open_yard_cam.occluding_body, None);
        assert_eq!(open_yard_cam.state.ignored_owner_body, Some(harness_a.owner_body()));
        assert_eq!(open_yard_cam.boom_fraction, 1.0);
    }
}
