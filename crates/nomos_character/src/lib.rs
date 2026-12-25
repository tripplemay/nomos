#![forbid(unsafe_code)]
//! `nomos_character` — Universal Kinematic Character Controller (KCC) & Camera Rigs.
//!
//! Supports arbitrary genre perspectives without coupling genre gameplay rules into the kernel:
//! - Real `oxijolt` (`CharacterVirtual`) KCC with step-up climbing, steep-slope sliding,
//!   `RVec3(f64)` <-> [`WorldPos`] (`I64Vec3` μm) bridging, rollback snapshots, and BLAKE3 digests,
//! - 10cm close-up FPS inspection (`5cm` near-plane),
//! - Over-the-shoulder 3A action with deterministic `JoltPhysicsWorld` spring-arm anti-clipping,
//! - Tactical isometric / bird's-eye cutaway,
//! - Free-flight 6-DoF director inspection.

pub mod camera;
pub mod kcc;

use nomos_core::{WorldPos, MICROMETERS_PER_CENTIMETER};
use nomos_physics::BodyId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use camera::{
    resolve_camera_rig, resolve_camera_rig_with_physics, step_free_director, CameraRigInput,
    ResolvedCameraRig, DEFAULT_CAMERA_NEAR_PLANE_UM, DEFAULT_SPRING_ARM_SAFETY_MARGIN_UM,
    FIRST_PERSON_CLOSEUP_NEAR_PLANE_UM, MAX_PITCH_MICRO_RAD,
};
pub use kcc::{
    CharacterVirtualController, JoltKccWorld, KccHandle, KccRollbackState, KccStepOutput,
    DEFAULT_GRAVITY_MPS2,
};

/// Errors returned by `nomos_character` KCC and camera rig operations.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CharacterError {
    #[error("invalid KCC configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("invalid character/camera input: {0}")]
    InvalidInput(&'static str),
    #[error("unknown KCC handle: {0:?}")]
    UnknownHandle(KccHandle),
    #[error("coordinate outside authoritative WorldPos i64 micrometer range")]
    CoordinateOutOfRange,
    #[error("oxijolt error: {0}")]
    Jolt(String),
    #[error("physics query error: {0}")]
    Physics(String),
}

/// Authoritative ground contact state for `CharacterVirtual` KCC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KccGroundState {
    Grounded,
    SlidingSteepSlope,
    Airborne,
}

/// Micrometer-exact KCC capsule & traversal parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KccConfig {
    pub capsule_radius_um: i64,
    pub capsule_half_height_um: i64,
    pub max_step_up_um: i64,
    pub max_walkable_slope_micro_rad: i32,
}

impl Default for KccConfig {
    fn default() -> Self {
        Self {
            capsule_radius_um: 35 * MICROMETERS_PER_CENTIMETER,
            capsule_half_height_um: 55 * MICROMETERS_PER_CENTIMETER,
            max_step_up_um: 30 * MICROMETERS_PER_CENTIMETER,
            max_walkable_slope_micro_rad: 785_398, // ~45 deg
        }
    }
}

/// Genre-agnostic camera perspective modes supported by Nomos.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraPerspectiveMode {
    /// 10cm close-up first-person view (`near_plane_um = 50,000` = 5cm).
    FirstPersonCloseUp,
    /// Third-person over-the-shoulder spring-arm anti-clipping rig.
    OverTheShoulder {
        arm_length_um: i64,
        shoulder_offset_um: i64,
    },
    /// Tactical elevated cutaway camera (e.g., Qinghe Stronghold stealth sandbox).
    TacticalSandbox {
        boom_distance_um: i64,
        pitch_micro_rad: i32,
    },
    /// Free-flying 6-DoF architectural / 3D-SoM director camera.
    FreeDirector,
}

/// Deterministic spring-arm camera anchor state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraRigState {
    pub mode: CameraPerspectiveMode,
    pub pivot: WorldPos,
    pub resolved_eye: WorldPos,
    pub ignored_owner_body: Option<BodyId>,
}

#[cfg(test)]
mod tests {
    use glam::I64Vec3;
    use nomos_core::{CellId, MICROMETERS_PER_METER};
    use nomos_physics::{
        BodyCreateDesc, BodyMotionKind, ColliderShape, JoltPhysicsWorld, PhysicsStepConfig,
    };

    use super::*;

    const DT_60HZ: f32 = 1.0 / 60.0;

    #[test]
    fn kcc_lands_cleanly_on_static_floor() {
        let mut kcc = CharacterVirtualController::create_humanoid_kcc(
            KccConfig::default(),
            WorldPos::from_micrometers(0, 2_000_000, 0),
            CellId::ZERO,
        )
        .unwrap();
        // Floor top at y = 0.0 m
        kcc.add_static_box_collider(
            WorldPos::from_micrometers(0, -500_000, 0),
            I64Vec3::new(20_000_000, 500_000, 20_000_000),
        )
        .unwrap();
        kcc.optimize_broad_phase();

        assert_eq!(kcc.ground_state().unwrap(), KccGroundState::Airborne);

        let mut last = kcc.snapshot().unwrap();
        for _ in 0..120 {
            last = kcc.step_kcc([0.0, 0.0, 0.0], DT_60HZ).unwrap();
        }

        assert_eq!(last.ground_state, KccGroundState::Grounded);
        // Jolt places foot position ~0.02 m (character_padding) above y = 0.0 m.
        assert!(
            last.position.0.y >= -5_000 && last.position.0.y <= 35_000,
            "expected foot position near y=0..2cm, got {} um",
            last.position.0.y
        );
    }

    #[test]
    fn kcc_climbs_25cm_stair_step_within_max_step_up() {
        let config = KccConfig::default(); // max_step_up_um = 300_000 (30cm)
        let mut kcc = CharacterVirtualController::create_humanoid_kcc(
            config,
            WorldPos::from_micrometers(0, 0, 0),
            CellId::ZERO,
        )
        .unwrap();
        // Floor top at y = 0.0 m
        kcc.add_static_box_collider(
            WorldPos::from_micrometers(0, -500_000, 0),
            I64Vec3::new(20_000_000, 500_000, 20_000_000),
        )
        .unwrap();
        // 25 cm high step starting at x = 1.0 m (center at x = 2.5 m, half_x = 1.5 m -> x in [1.0, 4.0], y in [0.0, 0.25])
        kcc.add_static_box_collider(
            WorldPos::from_micrometers(2_500_000, 125_000, 0),
            I64Vec3::new(1_500_000, 125_000, 3_000_000),
        )
        .unwrap();
        kcc.optimize_broad_phase();
        kcc.refresh_contacts().unwrap();
        assert_eq!(kcc.ground_state().unwrap(), KccGroundState::Grounded);

        let mut last = kcc.snapshot().unwrap();
        for _ in 0..90 {
            last = kcc.step_kcc([2.0, 0.0, 0.0], DT_60HZ).unwrap();
        }

        assert_eq!(last.ground_state, KccGroundState::Grounded);
        assert!(
            last.position.0.x > 1_200_000,
            "expected character to advance onto step (x > 1.2m), got {} um",
            last.position.0.x
        );
        assert!(
            (last.position.0.y - 250_000).abs() <= 35_000,
            "expected character on 25cm step (~250_000 um), got {} um",
            last.position.0.y
        );
    }

    #[test]
    fn kcc_slides_and_blocks_on_steep_60_degree_slope() {
        let config = KccConfig::default(); // max_walkable_slope = ~45 deg
        // 60 deg in microradians = 1_047_198
        let slope_60_deg_micro_rad: i32 = 1_047_198;

        // Tilted ramp around +Z by +60 deg: ramp rises toward -X, slopes down toward +X.
        // Normal = (-sin(60), cos(60), 0) = (-0.866, 0.5, 0) -> angle to +Y is 60 deg > 45 deg!
        //Wait: with roll = +60 deg around +Z, (0, 1, 0) rotates to (-sin(60), cos(60), 0).
        // Let's spawn character right above the ramp center so it contacts the 60 deg face.
        let mut kcc = CharacterVirtualController::create_humanoid_kcc(
            config,
            WorldPos::from_micrometers(0, 1_100_000, 0),
            CellId::ZERO,
        )
        .unwrap();
        // Steep 60-degree ramp centered at (0, 0, 0), half-extents (6m, 0.5m, 4m).
        // Top face at x=0 is y = 0.5 / cos(60°) = 1.0 m!
        kcc.add_oriented_static_box_collider(
            WorldPos::ZERO,
            I64Vec3::new(6_000_000, 500_000, 4_000_000),
            0,
            0,
            slope_60_deg_micro_rad,
        )
        .unwrap();
        kcc.optimize_broad_phase();

        // First let character settle onto the steep ramp while attempting to walk uphill (+X is uphill?
        // Wait: normal.x = -sin(60°) < 0, so uphill is +X and downhill is -X!).
        let mut saw_steep_state = false;
        let mut start_x_on_ramp: Option<i64> = None;
        let mut last = kcc.snapshot().unwrap();
        for _ in 0..90 {
            // Try walking uphill (+2.0 m/s along +X) against the 60° ramp.
            last = kcc.step_kcc([2.0, 0.0, 0.0], DT_60HZ).unwrap();
            if last.ground_state == KccGroundState::SlidingSteepSlope {
                saw_steep_state = true;
                if start_x_on_ramp.is_none() {
                    start_x_on_ramp = Some(last.position.0.x);
                }
            }
        }

        assert!(
            saw_steep_state,
            "character must report SlidingSteepSlope on 60 deg ramp (last state: {:?})",
            last.ground_state
        );
        let initial_x = start_x_on_ramp.unwrap();
        assert!(
            last.position.0.x < initial_x - 200_000,
            "character must slide downhill (-X) instead of climbing 60 deg ramp: start={initial_x} um, end={} um",
            last.position.0.x
        );
        assert!(
            last.position.0.y < 1_000_000,
            "character must lose elevation while sliding down 60 deg ramp: end_y={} um",
            last.position.0.y
        );
    }

    #[test]
    fn kcc_character_state_rollback_is_bit_identical() {
        let cell = CellId::new(12, 0, -7);
        let origin = cell.origin_world_pos();
        let mut kcc = CharacterVirtualController::create_humanoid_kcc(
            KccConfig::default(),
            origin
                .checked_translate(I64Vec3::new(0, 500_000, 0))
                .unwrap(),
            cell,
        )
        .unwrap();
        // Floor & 20 cm step inside non-zero LWC cell (12, 0, -7)
        kcc.add_static_box_collider(
            origin
                .checked_translate(I64Vec3::new(0, -500_000, 0))
                .unwrap(),
            I64Vec3::new(20_000_000, 500_000, 20_000_000),
        )
        .unwrap();
        kcc.add_static_box_collider(
            origin
                .checked_translate(I64Vec3::new(2_000_000, 100_000, 0))
                .unwrap(),
            I64Vec3::new(1_500_000, 100_000, 3_000_000),
        )
        .unwrap();
        kcc.optimize_broad_phase();

        for _ in 0..30 {
            kcc.step_kcc([1.5, 0.0, -0.5], DT_60HZ).unwrap();
        }
        let saved = kcc.save_state().unwrap();
        assert!(!saved.jolt_state_bytes().is_empty());

        for tick_idx in 0..60 {
            let jump = if tick_idx == 25 { 4.2 } else { 0.0 };
            kcc.step_kcc([2.4, jump, -0.8], DT_60HZ).unwrap();
        }
        let digest_a = kcc.state_digest().unwrap();
        let snap_a = kcc.snapshot().unwrap();
        let jolt_bytes_a = kcc.save_state().unwrap().jolt_state_bytes();

        kcc.restore_state(&saved).unwrap();
        assert_eq!(kcc.tick(), saved.tick);

        for tick_idx in 0..60 {
            let jump = if tick_idx == 25 { 4.2 } else { 0.0 };
            kcc.step_kcc([2.4, jump, -0.8], DT_60HZ).unwrap();
        }
        let digest_b = kcc.state_digest().unwrap();
        let snap_b = kcc.snapshot().unwrap();
        let jolt_bytes_b = kcc.save_state().unwrap().jolt_state_bytes();

        assert_eq!(digest_a, digest_b);
        assert_eq!(snap_a.position, snap_b.position);
        assert_eq!(snap_a.ground_state, snap_b.ground_state);
        assert_eq!(jolt_bytes_a, jolt_bytes_b);
    }

    #[test]
    fn over_the_shoulder_spring_arm_pulls_in_against_wall_and_ignores_owner_body() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        // Owner capsule right at the pivot origin (must be ignored by camera boom ray!).
        let owner_body = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Kinematic,
                shape: ColliderShape::Capsule {
                    half_cylinder_height_um: 550_000,
                    radius_um: 350_000,
                },
                position: WorldPos::from_micrometers(0, 900_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: false,
            })
            .unwrap();
        // Solid wall behind the player: center at z = 2.0 m, half_z = 0.5 m -> front face at z = 1.5 m.
        let wall_body = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::new(5_000_000, 3_000_000, 500_000),
                },
                position: WorldPos::from_micrometers(0, 1_500_000, 2_000_000),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();
        phys.optimize_broad_phase();

        let pivot = WorldPos::from_micrometers(0, 1_600_000, 0);
        let input = CameraRigInput::new(
            CameraPerspectiveMode::OverTheShoulder {
                arm_length_um: 3_000_000,      // 3.0 m back along +Z
                shoulder_offset_um: 500_000,   // 0.5 m right along +X
            },
            pivot,
            0, // looking -Z
            0,
        )
        .with_ignored_owner_body(Some(owner_body))
        .with_anti_clip_margin_um(150_000); // 15 cm wall clearance

        let resolved = resolve_camera_rig_with_physics(&input, &phys).unwrap();
        assert!(resolved.occluded, "wall at z=1.5m must occlude 3.0m boom");
        assert_eq!(resolved.occluding_body, Some(wall_body));
        assert_eq!(resolved.state.ignored_owner_body, Some(owner_body));
        assert_eq!(
            resolved.desired_eye,
            WorldPos::from_micrometers(500_000, 1_600_000, 3_000_000)
        );
        // Wall front face is at z = 1_500_000 um; with 150_000 um clearance along the boom,
        // resolved_eye.z must sit strictly in front of the wall (~1_352_000 um).
        assert!(
            resolved.state.resolved_eye.0.z < 1_400_000 && resolved.state.resolved_eye.0.z > 1_200_000,
            "expected spring-arm eye pulled cleanly in front of z=1.5m wall, got z={} um",
            resolved.state.resolved_eye.0.z
        );
        assert!(resolved.boom_fraction > 0.40 && resolved.boom_fraction < 0.50);

        // Now look toward +Z (yaw = π) so boom extends toward -Z (open space behind, no wall):
        // owner body must still be ignored and boom stays unoccluded at full length!
        let open_input = CameraRigInput::new(
            CameraPerspectiveMode::OverTheShoulder {
                arm_length_um: 3_000_000,
                shoulder_offset_um: 500_000,
            },
            pivot,
            3_141_593, // ~pi rad
            0,
        )
        .with_ignored_owner_body(Some(owner_body));
        let open_resolved = resolve_camera_rig_with_physics(&open_input, &phys).unwrap();
        assert!(!open_resolved.occluded);
        assert_eq!(open_resolved.occluding_body, None);
        assert_eq!(open_resolved.boom_fraction, 1.0);
        assert_eq!(open_resolved.state.resolved_eye, open_resolved.desired_eye);
    }

    #[test]
    fn first_person_closeup_tactical_sandbox_and_free_director_rigs() {
        // 1. FirstPersonCloseUp at 5,000 km LWC coordinates inspecting an artifact 10 cm ahead (-Z)
        let far_base = 5_000_000_i64 * MICROMETERS_PER_METER;
        let eye = WorldPos::from_micrometers(far_base, 1_700_000, -far_base);
        let artifact = WorldPos::from_micrometers(far_base + 500, 1_700_000, -far_base - 100_000);
        let fps = resolve_camera_rig(&CameraRigInput::new(
            CameraPerspectiveMode::FirstPersonCloseUp,
            eye,
            0,
            0,
        ))
        .unwrap();
        assert_eq!(fps.near_plane_um, 50_000);
        assert_eq!(fps.state.resolved_eye, eye);
        assert!(fps.is_beyond_near_plane(artifact));
        let rel = fps.relative_target_meters_f32(artifact);
        assert!((rel.x - 0.0005).abs() < 1e-7);
        assert!((rel.z - (-0.10)).abs() < 1e-7);

        // 2. TacticalSandbox elevated 45° isometric boom at 10 m distance
        let tactical_pos = resolve_camera_rig(&CameraRigInput::new(
            CameraPerspectiveMode::TacticalSandbox {
                boom_distance_um: 10_000_000,
                pitch_micro_rad: 785_398, // +45 deg elevation convention
            },
            WorldPos::ZERO,
            0,
            0,
        ))
        .unwrap();
        let tactical_neg = resolve_camera_rig(&CameraRigInput::new(
            CameraPerspectiveMode::TacticalSandbox {
                boom_distance_um: 10_000_000,
                pitch_micro_rad: -785_398, // -45 deg camera pitch convention
            },
            WorldPos::ZERO,
            0,
            0,
        ))
        .unwrap();
        assert_eq!(
            tactical_pos.state.resolved_eye,
            tactical_neg.state.resolved_eye
        );
        assert!(
            (tactical_pos.state.resolved_eye.0.y - 7_071_068).abs() <= 50,
            "expected ~7.071m Y elevation, got {} um",
            tactical_pos.state.resolved_eye.0.y
        );
        assert!(
            (tactical_pos.state.resolved_eye.0.z - 7_071_068).abs() <= 50,
            "expected ~7.071m +Z offset, got {} um",
            tactical_pos.state.resolved_eye.0.z
        );
        assert!(tactical_pos.forward[1] < -0.70);

        // 3. FreeDirector 6-DoF movement forward (-Z) and strafe right (+X)
        let mut dir_in = CameraRigInput::new(
            CameraPerspectiveMode::FreeDirector,
            WorldPos::from_micrometers(0, 5_000_000, 0),
            0,
            0,
        );
        let dir = step_free_director(&mut dir_in, [2.0, 1.0, 4.0], 0, 0, 0.5).unwrap();
        assert_eq!(
            dir.state.resolved_eye,
            WorldPos::from_micrometers(1_000_000, 5_500_000, -2_000_000)
        );
    }

    #[test]
    fn kcc_respects_zero_step_up_and_validates_config() {
        // Invalid configs are rejected cleanly
        let bad_radius = KccConfig {
            capsule_radius_um: 0,
            ..KccConfig::default()
        };
        assert!(matches!(
            CharacterVirtualController::create_humanoid_kcc(bad_radius, WorldPos::ZERO, CellId::ZERO),
            Err(CharacterError::InvalidConfig(_))
        ));

        // With max_step_up_um = 0, a 25 cm step blocks the character instead of being climbed
        let no_step_cfg = KccConfig {
            max_step_up_um: 0,
            ..KccConfig::default()
        };
        let mut kcc = CharacterVirtualController::create_humanoid_kcc(
            no_step_cfg,
            WorldPos::ZERO,
            CellId::ZERO,
        )
        .unwrap();
        kcc.add_static_box_collider(
            WorldPos::from_micrometers(0, -500_000, 0),
            I64Vec3::new(20_000_000, 500_000, 20_000_000),
        )
        .unwrap();
        kcc.add_static_box_collider(
            WorldPos::from_micrometers(2_500_000, 125_000, 0),
            I64Vec3::new(1_500_000, 125_000, 3_000_000),
        )
        .unwrap();
        kcc.optimize_broad_phase();
        kcc.refresh_contacts().unwrap();

        let mut last = kcc.snapshot().unwrap();
        for _ in 0..90 {
            last = kcc.step_kcc([2.0, 0.0, 0.0], DT_60HZ).unwrap();
        }
        assert!(
            last.position.0.x < 1_000_000 && last.position.0.y < 100_000,
            "expected character blocked in front of 25cm step when max_step_up_um=0, got {:?}",
            last.position
        );
    }
}
