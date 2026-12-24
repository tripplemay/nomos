#![forbid(unsafe_code)]
//! `nomos_character` — Universal Kinematic Character Controller (KCC) & Camera Rigs.
//!
//! Supports arbitrary genre perspectives without coupling genre gameplay rules into the kernel:
//! - 10cm close-up FPS inspection,
//! - Over-the-shoulder 3A action,
//! - Tactical isometric / bird's-eye cutaway,
//! - Free-flight director inspection.

use nomos_core::{WorldPos, MICROMETERS_PER_CENTIMETER};
use nomos_physics::BodyId;
use serde::{Deserialize, Serialize};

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
