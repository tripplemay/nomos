//! Universal Genre-Agnostic Camera Rigs & Deterministic Spring-Arm Anti-Clipping.
//!
//! Supports all four Nomos v2.0 perspectives in right-handed (`+Y` Up, `-Z` Forward, `+X` Right)
//! micrometer [`WorldPos`] coordinates using strictly software `DetMath` trigonometry:
//! 1. [`CameraPerspectiveMode::FirstPersonCloseUp`] (`5 cm` near-plane = `50,000 μm`, sub-millimeter
//!    `10 cm` inspection clarity at arbitrary Large World Coordinates via `i128` deltas),
//! 2. [`CameraPerspectiveMode::OverTheShoulder`] with real [`JoltPhysicsWorld`] raycast spring-arm
//!    anti-clipping ignoring `ignored_owner_body`,
//! 3. [`CameraPerspectiveMode::TacticalSandbox`] elevated isometric cutaway boom via
//!    [`DetMath::sin_cos_f64`],
//! 4. [`CameraPerspectiveMode::FreeDirector`] 6-DoF yaw/pitch camera.

use glam::{DVec3, I64Vec3, Vec3};
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_CENTIMETER};
use nomos_physics::{BodyId, JoltPhysicsWorld};
use serde::{Deserialize, Serialize};

use crate::{CameraPerspectiveMode, CameraRigState, CharacterError};

/// Near-plane distance for [`CameraPerspectiveMode::FirstPersonCloseUp`] (`5 cm = 50,000 μm`),
/// guaranteeing crystal-clear `10 cm` close-up inspection without near-plane clipping.
pub const FIRST_PERSON_CLOSEUP_NEAR_PLANE_UM: i64 = 5 * MICROMETERS_PER_CENTIMETER;

/// Standard near-plane distance for third-person / tactical / director cameras (`10 cm = 100,000 μm`).
pub const DEFAULT_CAMERA_NEAR_PLANE_UM: i64 = 10 * MICROMETERS_PER_CENTIMETER;

/// Default spring-arm clearance kept in front of occluding walls (`15 cm = 150,000 μm`).
pub const DEFAULT_SPRING_ARM_SAFETY_MARGIN_UM: i64 = 15 * MICROMETERS_PER_CENTIMETER;

/// Maximum pitch magnitude (`±π/2` rad in microradians).
pub const MAX_PITCH_MICRO_RAD: i32 = 1_570_796;

/// Deterministic input specification for resolving any of the 4 universal camera rigs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraRigInput {
    pub mode: CameraPerspectiveMode,
    /// Authoritative world-space anchor/pivot (head pivot, focal ground point, or director eye).
    pub pivot: WorldPos,
    /// Yaw around `+Y` in microradians (`0` faces `-Z` Forward; `+π/2` faces `-X` West).
    pub yaw_micro_rad: i32,
    /// Pitch around local `+X` in microradians (`0` horizon, `+` up, `-` down).
    pub pitch_micro_rad: i32,
    /// Optional physics body ignored by spring-arm anti-clipping rays (e.g., player capsule).
    pub ignored_owner_body: Option<BodyId>,
    /// Minimum safety margin pulled forward from an occluding wall (micrometers).
    pub anti_clip_margin_um: i64,
}

impl CameraRigInput {
    /// Constructs a [`CameraRigInput`] with default spring-arm safety margin (`15 cm`).
    #[inline]
    pub const fn new(
        mode: CameraPerspectiveMode,
        pivot: WorldPos,
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
    ) -> Self {
        Self {
            mode,
            pivot,
            yaw_micro_rad,
            pitch_micro_rad,
            ignored_owner_body: None,
            anti_clip_margin_um: DEFAULT_SPRING_ARM_SAFETY_MARGIN_UM,
        }
    }

    /// Rebuilds a [`CameraRigInput`] from an existing [`CameraRigState`] and orientation.
    #[inline]
    pub const fn from_state(
        state: &CameraRigState,
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
    ) -> Self {
        Self {
            mode: state.mode,
            pivot: state.pivot,
            yaw_micro_rad,
            pitch_micro_rad,
            ignored_owner_body: state.ignored_owner_body,
            anti_clip_margin_um: DEFAULT_SPRING_ARM_SAFETY_MARGIN_UM,
        }
    }

    /// Sets the body ignored by spring-arm occlusion rays.
    #[inline]
    pub const fn with_ignored_owner_body(mut self, body: Option<BodyId>) -> Self {
        self.ignored_owner_body = body;
        self
    }

    /// Sets the spring-arm safety clearance margin in micrometers.
    #[inline]
    pub const fn with_anti_clip_margin_um(mut self, margin_um: i64) -> Self {
        self.anti_clip_margin_um = margin_um;
        self
    }
}

/// Resolved camera rig output containing updated [`CameraRigState`], basis vectors, near plane,
/// and spring-arm occlusion diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedCameraRig {
    pub state: CameraRigState,
    pub desired_eye: WorldPos,
    pub near_plane_um: i64,
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub occluded: bool,
    pub boom_fraction: f32,
    pub occluding_body: Option<BodyId>,
}

impl ResolvedCameraRig {
    /// Computes the camera-relative `f32` render-space vector for `target` strictly via `i128`
    /// subtraction from `resolved_eye`, preserving sub-millimeter precision for `10 cm` close-up
    /// inspection at arbitrary Large World Coordinates.
    #[inline]
    pub fn relative_target_meters_f32(&self, target: WorldPos) -> Vec3 {
        target.camera_relative_meters_f32(self.state.resolved_eye)
    }

    /// Computes exact double-precision signed forward depth (meters) from `resolved_eye` to
    /// `target` using `i128` micrometer deltas.
    #[inline]
    pub fn forward_depth_meters_f64(&self, target: WorldPos) -> f64 {
        let rel = target.region_relative_meters_f64(self.state.resolved_eye);
        let depth = rel.x * f64::from(self.forward[0])
            + rel.y * f64::from(self.forward[1])
            + rel.z * f64::from(self.forward[2]);
        DetMath::canonicalize_f64(depth)
    }

    /// Returns `true` if `target` lies strictly beyond the rig's `near_plane_um` along `forward`.
    #[inline]
    pub fn is_beyond_near_plane(&self, target: WorldPos) -> bool {
        let near_m = (self.near_plane_um as f64) / 1_000_000.0;
        self.forward_depth_meters_f64(target) > near_m
    }
}

struct BasisF64 {
    right: DVec3,
    up: DVec3,
    forward: DVec3,
}

/// Computes right-handed (`+Y` Up, `-Z` Forward, `+X` Right) orthonormal basis `R_y(yaw) * R_x(pitch)`
/// strictly using deterministic `DetMath::sin_cos_f64`.
fn compute_basis_f64(yaw_micro_rad: i32, pitch_micro_rad: i32) -> BasisF64 {
    let yaw_rad = f64::from(yaw_micro_rad) * 1e-6_f64;
    let pitch_rad = f64::from(pitch_micro_rad) * 1e-6_f64;
    let (sy, cy) = DetMath::sin_cos_f64(yaw_rad);
    let (sp, cp) = DetMath::sin_cos_f64(pitch_rad);

    BasisF64 {
        right: DVec3::new(cy, 0.0, -sy),
        up: DVec3::new(sy * sp, cp, cy * sp),
        forward: DVec3::new(-sy * cp, sp, -cy * cp),
    }
}

#[inline]
fn dvec3_to_canonical_f32_array(v: DVec3) -> [f32; 3] {
    [
        DetMath::canonicalize_f32(v.x as f32),
        DetMath::canonicalize_f32(v.y as f32),
        DetMath::canonicalize_f32(v.z as f32),
    ]
}

/// Resolves any of the 4 universal camera rigs without physics occlusion queries.
///
/// For `OverTheShoulder` spring-arm anti-clipping against world geometry, call
/// [`resolve_camera_rig_with_physics`].
pub fn resolve_camera_rig(input: &CameraRigInput) -> Result<ResolvedCameraRig, CharacterError> {
    if input.anti_clip_margin_um < 0 {
        return Err(CharacterError::InvalidInput(
            "anti_clip_margin_um must be >= 0",
        ));
    }

    match input.mode {
        CameraPerspectiveMode::FirstPersonCloseUp => {
            let pitch = input
                .pitch_micro_rad
                .clamp(-MAX_PITCH_MICRO_RAD, MAX_PITCH_MICRO_RAD);
            let basis = compute_basis_f64(input.yaw_micro_rad, pitch);
            let desired_eye = input.pivot;
            Ok(ResolvedCameraRig {
                state: CameraRigState {
                    mode: input.mode,
                    pivot: input.pivot,
                    resolved_eye: desired_eye,
                    ignored_owner_body: input.ignored_owner_body,
                },
                desired_eye,
                near_plane_um: FIRST_PERSON_CLOSEUP_NEAR_PLANE_UM,
                forward: dvec3_to_canonical_f32_array(basis.forward),
                right: dvec3_to_canonical_f32_array(basis.right),
                up: dvec3_to_canonical_f32_array(basis.up),
                yaw_micro_rad: input.yaw_micro_rad,
                pitch_micro_rad: pitch,
                occluded: false,
                boom_fraction: 1.0,
                occluding_body: None,
            })
        }
        CameraPerspectiveMode::OverTheShoulder {
            arm_length_um,
            shoulder_offset_um,
        } => {
            if arm_length_um < 0 {
                return Err(CharacterError::InvalidInput(
                    "OverTheShoulder arm_length_um must be >= 0",
                ));
            }
            let pitch = input
                .pitch_micro_rad
                .clamp(-MAX_PITCH_MICRO_RAD, MAX_PITCH_MICRO_RAD);
            let basis = compute_basis_f64(input.yaw_micro_rad, pitch);

            let arm_f = arm_length_um as f64;
            let shoulder_f = shoulder_offset_um as f64;
            let offset_um = I64Vec3::new(
                DetMath::round_f64(basis.right.x * shoulder_f - basis.forward.x * arm_f) as i64,
                DetMath::round_f64(basis.right.y * shoulder_f - basis.forward.y * arm_f) as i64,
                DetMath::round_f64(basis.right.z * shoulder_f - basis.forward.z * arm_f) as i64,
            );
            let desired_eye = input
                .pivot
                .checked_translate(offset_um)
                .ok_or(CharacterError::CoordinateOutOfRange)?;

            Ok(ResolvedCameraRig {
                state: CameraRigState {
                    mode: input.mode,
                    pivot: input.pivot,
                    resolved_eye: desired_eye,
                    ignored_owner_body: input.ignored_owner_body,
                },
                desired_eye,
                near_plane_um: DEFAULT_CAMERA_NEAR_PLANE_UM,
                forward: dvec3_to_canonical_f32_array(basis.forward),
                right: dvec3_to_canonical_f32_array(basis.right),
                up: dvec3_to_canonical_f32_array(basis.up),
                yaw_micro_rad: input.yaw_micro_rad,
                pitch_micro_rad: pitch,
                occluded: false,
                boom_fraction: 1.0,
                occluding_body: None,
            })
        }
        CameraPerspectiveMode::TacticalSandbox {
            boom_distance_um,
            pitch_micro_rad,
        } => {
            if boom_distance_um < 0 {
                return Err(CharacterError::InvalidInput(
                    "TacticalSandbox boom_distance_um must be >= 0",
                ));
            }
            // Magnitude defines the downward depression / elevation angle in [0, π/2] so both
            // positive elevation (+45°) and negative camera pitch (-45°) resolve to an elevated
            // isometric boom looking down at `pivot`.
            let elev_micro_rad = (pitch_micro_rad
                .unsigned_abs()
                .min(MAX_PITCH_MICRO_RAD as u32)) as i32;
            let look_pitch = -elev_micro_rad;
            let basis = compute_basis_f64(input.yaw_micro_rad, look_pitch);

            let boom_f = boom_distance_um as f64;
            let offset_um = I64Vec3::new(
                DetMath::round_f64(-basis.forward.x * boom_f) as i64,
                DetMath::round_f64(-basis.forward.y * boom_f) as i64,
                DetMath::round_f64(-basis.forward.z * boom_f) as i64,
            );
            let desired_eye = input
                .pivot
                .checked_translate(offset_um)
                .ok_or(CharacterError::CoordinateOutOfRange)?;

            Ok(ResolvedCameraRig {
                state: CameraRigState {
                    mode: input.mode,
                    pivot: input.pivot,
                    resolved_eye: desired_eye,
                    ignored_owner_body: input.ignored_owner_body,
                },
                desired_eye,
                near_plane_um: DEFAULT_CAMERA_NEAR_PLANE_UM,
                forward: dvec3_to_canonical_f32_array(basis.forward),
                right: dvec3_to_canonical_f32_array(basis.right),
                up: dvec3_to_canonical_f32_array(basis.up),
                yaw_micro_rad: input.yaw_micro_rad,
                pitch_micro_rad: look_pitch,
                occluded: false,
                boom_fraction: 1.0,
                occluding_body: None,
            })
        }
        CameraPerspectiveMode::FreeDirector => {
            let pitch = input
                .pitch_micro_rad
                .clamp(-MAX_PITCH_MICRO_RAD, MAX_PITCH_MICRO_RAD);
            let basis = compute_basis_f64(input.yaw_micro_rad, pitch);
            let desired_eye = input.pivot;
            Ok(ResolvedCameraRig {
                state: CameraRigState {
                    mode: input.mode,
                    pivot: input.pivot,
                    resolved_eye: desired_eye,
                    ignored_owner_body: input.ignored_owner_body,
                },
                desired_eye,
                near_plane_um: DEFAULT_CAMERA_NEAR_PLANE_UM,
                forward: dvec3_to_canonical_f32_array(basis.forward),
                right: dvec3_to_canonical_f32_array(basis.right),
                up: dvec3_to_canonical_f32_array(basis.up),
                yaw_micro_rad: input.yaw_micro_rad,
                pitch_micro_rad: pitch,
                occluded: false,
                boom_fraction: 1.0,
                occluding_body: None,
            })
        }
    }
}

/// Resolves a camera rig with deterministic [`JoltPhysicsWorld`] spring-arm anti-clipping.
///
/// For [`CameraPerspectiveMode::OverTheShoulder`], casts a deterministic ray from `pivot` to
/// `desired_eye`, ignores `ignored_owner_body`, and if an occluding collider hits the boom,
/// pulls `resolved_eye` forward toward `pivot` by `anti_clip_margin_um`.
pub fn resolve_camera_rig_with_physics(
    input: &CameraRigInput,
    physics: &JoltPhysicsWorld,
) -> Result<ResolvedCameraRig, CharacterError> {
    let mut resolved = resolve_camera_rig(input)?;
    if !matches!(input.mode, CameraPerspectiveMode::OverTheShoulder { .. }) {
        return Ok(resolved);
    }

    let boom_delta_um = resolved.desired_eye.delta_um_i128(input.pivot);
    let boom_m = DVec3::new(
        (boom_delta_um[0] as f64) / 1_000_000.0,
        (boom_delta_um[1] as f64) / 1_000_000.0,
        (boom_delta_um[2] as f64) / 1_000_000.0,
    );
    let boom_len_m =
        DetMath::sqrt_f64(boom_m.x * boom_m.x + boom_m.y * boom_m.y + boom_m.z * boom_m.z);
    if boom_len_m <= 1e-6_f64 {
        return Ok(resolved);
    }

    let ray_dir_m = Vec3::new(boom_m.x as f32, boom_m.y as f32, boom_m.z as f32);
    let hits = physics
        .cast_ray_deterministic(input.pivot, ray_dir_m)
        .map_err(|e| CharacterError::Physics(e.to_string()))?;

    let closest_occluder = hits.into_iter().find(|hit| {
        Some(hit.body_id) != input.ignored_owner_body
            && hit.hit_fraction >= 0.0
            && hit.hit_fraction <= 1.0
    });

    if let Some(hit) = closest_occluder {
        let margin_m = (input.anti_clip_margin_um as f64) / 1_000_000.0;
        let hit_dist_m = f64::from(hit.hit_fraction) * boom_len_m;
        let safe_dist_m = (hit_dist_m - margin_m).max(0.0);
        let safe_fraction = (safe_dist_m / boom_len_m).clamp(0.0, 1.0);

        let pulled_offset_um = I64Vec3::new(
            DetMath::round_f64((boom_delta_um[0] as f64) * safe_fraction) as i64,
            DetMath::round_f64((boom_delta_um[1] as f64) * safe_fraction) as i64,
            DetMath::round_f64((boom_delta_um[2] as f64) * safe_fraction) as i64,
        );
        let pulled_eye = input
            .pivot
            .checked_translate(pulled_offset_um)
            .ok_or(CharacterError::CoordinateOutOfRange)?;

        resolved.state.resolved_eye = pulled_eye;
        resolved.occluded = true;
        resolved.boom_fraction = DetMath::canonicalize_f32(safe_fraction as f32);
        resolved.occluding_body = Some(hit.body_id);
    }

    Ok(resolved)
}

/// Deterministic 6-DoF flight step for [`CameraPerspectiveMode::FreeDirector`].
///
/// `local_velocity_mps` is `[strafe_right, ascend_up, dolly_forward]` in meters/second.
/// Updates `input.yaw_micro_rad`, `input.pitch_micro_rad`, and `input.pivot` in exact integer
/// micrometers using `DetMath`, then returns the newly resolved camera rig.
pub fn step_free_director(
    input: &mut CameraRigInput,
    local_velocity_mps: [f32; 3],
    yaw_delta_micro_rad: i32,
    pitch_delta_micro_rad: i32,
    dt_s: f32,
) -> Result<ResolvedCameraRig, CharacterError> {
    if !matches!(input.mode, CameraPerspectiveMode::FreeDirector) {
        return Err(CharacterError::InvalidInput(
            "step_free_director requires CameraPerspectiveMode::FreeDirector",
        ));
    }
    if !(dt_s.is_finite() && dt_s >= 0.0) {
        return Err(CharacterError::InvalidInput("dt_s must be finite and >= 0"));
    }
    if !local_velocity_mps.iter().all(|v| v.is_finite()) {
        return Err(CharacterError::InvalidInput(
            "local_velocity_mps must be finite",
        ));
    }

    input.yaw_micro_rad = input.yaw_micro_rad.wrapping_add(yaw_delta_micro_rad);
    input.pitch_micro_rad = input
        .pitch_micro_rad
        .saturating_add(pitch_delta_micro_rad)
        .clamp(-MAX_PITCH_MICRO_RAD, MAX_PITCH_MICRO_RAD);

    let basis = compute_basis_f64(input.yaw_micro_rad, input.pitch_micro_rad);
    let dt = f64::from(dt_s);
    let right_m = f64::from(local_velocity_mps[0]) * dt;
    let up_m = f64::from(local_velocity_mps[1]) * dt;
    let fwd_m = f64::from(local_velocity_mps[2]) * dt;

    let world_move_m = basis.right * right_m + basis.up * up_m + basis.forward * fwd_m;
    let delta_um = I64Vec3::new(
        DetMath::round_f64(world_move_m.x * 1_000_000.0) as i64,
        DetMath::round_f64(world_move_m.y * 1_000_000.0) as i64,
        DetMath::round_f64(world_move_m.z * 1_000_000.0) as i64,
    );
    input.pivot = input
        .pivot
        .checked_translate(delta_um)
        .ok_or(CharacterError::CoordinateOutOfRange)?;

    resolve_camera_rig(input)
}
