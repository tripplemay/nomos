//! Universal 4-rig camera controller and deterministic LWC transform helpers.
//!
//! All camera origins, targets, and motion updates stay strictly in authoritative
//! [`WorldPos`] (`I64Vec3` micrometers) using `nomos_character::resolve_camera_rig`
//! and `nomos_core::math::DetMath`.

use glam::{DVec3, I64Vec3, Mat4, Vec4};
use nomos_character::{
    resolve_camera_rig, step_free_director, CameraPerspectiveMode, CameraRigInput,
    MAX_PITCH_MICRO_RAD,
};
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_METER};
use nomos_mcp::{DEFAULT_PERSPECTIVE_Z_FAR, DEFAULT_PERSPECTIVE_Z_NEAR};
use nomos_rhi::SceneCameraView;
use nomos_world_ir::normalize_yaw_micro_rad;

/// Four universal genre-agnostic camera perspectives switchable live with keys `1`..`4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraRigMode {
    Tactical,
    OverTheShoulder,
    FirstPerson,
    FreeFlight,
}

impl CameraRigMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tactical => "TACTICAL",
            Self::OverTheShoulder => "OTS",
            Self::FirstPerson => "FPS",
            Self::FreeFlight => "FREE",
        }
    }
}

/// Interactive 4-rig camera controller for Mission 01 (*《清河寨：1122》*).
#[derive(Clone, Debug)]
pub struct QingheCameraController {
    pub mode: CameraRigMode,
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub tactical_boom_um: i64,
    pub ots_arm_um: i64,
    pub free_input: CameraRigInput,
    pub fov_y_rad: f32,
}

impl Default for QingheCameraController {
    fn default() -> Self {
        Self::new()
    }
}

impl QingheCameraController {
    /// Initializes an elevated SE-to-NW tactical camera framing the entire Qinghe courtyard.
    pub fn new() -> Self {
        let initial_free_eye =
            WorldPos::from_micrometers(15 * MICROMETERS_PER_METER, 14 * MICROMETERS_PER_METER, 9 * MICROMETERS_PER_METER);
        Self {
            mode: CameraRigMode::Tactical,
            yaw_micro_rad: 660_000,   // ~+37.8 deg (eye SE looking NW over courtyard)
            pitch_micro_rad: 520_000, // ~30 deg depression angle in TacticalSandbox
            tactical_boom_um: 28 * MICROMETERS_PER_METER,
            ots_arm_um: 4_800_000, // 4.8 m trailing OTS boom
            free_input: CameraRigInput::new(
                CameraPerspectiveMode::FreeDirector,
                initial_free_eye,
                660_000,
                -480_000,
            ),
            fov_y_rad: 0.85,
        }
    }

    /// Switches camera rig cleanly, seeding orientation/origin from the current pose.
    pub fn switch_mode(
        &mut self,
        next: CameraRigMode,
        scout_pos: WorldPos,
        scout_yaw_micro_rad: i32,
        crouched: bool,
    ) {
        if self.mode == next {
            return;
        }
        let prev_view = self.scene_camera_view(scout_pos, crouched);
        match next {
            CameraRigMode::Tactical => {
                self.yaw_micro_rad = 660_000;
                self.pitch_micro_rad = 520_000;
                self.tactical_boom_um = 28 * MICROMETERS_PER_METER;
            }
            CameraRigMode::OverTheShoulder => {
                if self.mode != CameraRigMode::FirstPerson {
                    self.yaw_micro_rad = scout_yaw_micro_rad;
                }
                self.pitch_micro_rad = -180_000;
                self.ots_arm_um = 4_800_000;
            }
            CameraRigMode::FirstPerson => {
                // Preserve live camera yaw when toggling OTS <-> First-Person so strafing never
                // snaps the player's gaze away from the courtyard target.
                if self.mode != CameraRigMode::OverTheShoulder {
                    self.yaw_micro_rad = scout_yaw_micro_rad;
                }
                self.pitch_micro_rad = -60_000;
            }
            CameraRigMode::FreeFlight => {
                let delta = prev_view.target.delta_um_i128(prev_view.origin);
                let dx = (delta[0] as f64) * 1e-6;
                let dy = (delta[1] as f64) * 1e-6;
                let dz = (delta[2] as f64) * 1e-6;
                let horiz = DetMath::sqrt_f64(dx * dx + dz * dz).max(1e-6);
                let yaw = normalize_yaw_micro_rad(
                    DetMath::round_f64(DetMath::atan2_f64(-dx, -dz) * 1_000_000.0) as i64,
                );
                let pitch = (DetMath::round_f64(DetMath::atan2_f64(dy, horiz) * 1_000_000.0) as i32)
                    .clamp(-1_350_000, 1_350_000);
                self.free_input = CameraRigInput::new(
                    CameraPerspectiveMode::FreeDirector,
                    prev_view.origin,
                    yaw,
                    pitch,
                );
            }
        }
        self.mode = next;
    }

    /// Applies yaw/pitch orbit deltas in microradians.
    pub fn orbit(&mut self, dyaw_micro_rad: i32, dpitch_micro_rad: i32) {
        match self.mode {
            CameraRigMode::Tactical => {
                self.yaw_micro_rad =
                    normalize_yaw_micro_rad(i64::from(self.yaw_micro_rad) + i64::from(dyaw_micro_rad));
                // Elevation depression angle in TacticalSandbox: [15 deg .. 80 deg]
                self.pitch_micro_rad = self
                    .pitch_micro_rad
                    .saturating_add(dpitch_micro_rad)
                    .clamp(260_000, 1_390_000);
            }
            CameraRigMode::OverTheShoulder | CameraRigMode::FirstPerson => {
                self.yaw_micro_rad =
                    normalize_yaw_micro_rad(i64::from(self.yaw_micro_rad) + i64::from(dyaw_micro_rad));
                self.pitch_micro_rad = self
                    .pitch_micro_rad
                    .saturating_add(dpitch_micro_rad)
                    .clamp(-950_000, 850_000);
            }
            CameraRigMode::FreeFlight => {
                self.free_input.yaw_micro_rad = normalize_yaw_micro_rad(
                    i64::from(self.free_input.yaw_micro_rad) + i64::from(dyaw_micro_rad),
                );
                self.free_input.pitch_micro_rad = self
                    .free_input
                    .pitch_micro_rad
                    .saturating_add(dpitch_micro_rad)
                    .clamp(-MAX_PITCH_MICRO_RAD + 50_000, MAX_PITCH_MICRO_RAD - 50_000);
            }
        }
    }

    /// Applies mouse-wheel or `=`/`-` zoom steps (`positive` zooms in, `negative` zooms out).
    pub fn zoom(&mut self, steps: f32) {
        let delta_um = DetMath::round_f64(f64::from(steps) * 1_600_000.0) as i64;
        match self.mode {
            CameraRigMode::Tactical => {
                self.tactical_boom_um = self
                    .tactical_boom_um
                    .saturating_sub(delta_um)
                    .clamp(10 * MICROMETERS_PER_METER, 48 * MICROMETERS_PER_METER);
            }
            CameraRigMode::OverTheShoulder => {
                let ots_delta = DetMath::round_f64(f64::from(steps) * 450_000.0) as i64;
                self.ots_arm_um = self
                    .ots_arm_um
                    .saturating_sub(ots_delta)
                    .clamp(2_000_000, 11_000_000);
            }
            CameraRigMode::FirstPerson => {
                self.fov_y_rad = (self.fov_y_rad - steps * 0.04).clamp(0.45, 1.15);
            }
            CameraRigMode::FreeFlight => {
                let _ = step_free_director(
                    &mut self.free_input,
                    [0.0, 0.0, steps * 12.0],
                    0,
                    0,
                    0.1,
                );
            }
        }
    }

    /// Steps 6-DoF Free-Flight movement when `mode == CameraRigMode::FreeFlight`.
    pub fn step_free_flight(&mut self, right_mps: f32, up_mps: f32, forward_mps: f32, dt_s: f32) {
        if self.mode != CameraRigMode::FreeFlight {
            return;
        }
        let _ = step_free_director(
            &mut self.free_input,
            [right_mps, up_mps, forward_mps],
            0,
            0,
            dt_s,
        );
    }

    /// Active horizontal camera yaw used to orient camera-relative `WASD` movement.
    pub const fn active_yaw_micro_rad(&self) -> i32 {
        match self.mode {
            CameraRigMode::FreeFlight => self.free_input.yaw_micro_rad,
            _ => self.yaw_micro_rad,
        }
    }

    /// Converts camera-relative `(right_input, forward_input)` in `[-1, 1]` to world XZ
    /// `QuantizedInputFrame` permille axes `[-1000, 1000]`.
    pub fn camera_relative_move_permille(
        &self,
        right_input: f64,
        forward_input: f64,
    ) -> (i16, i16) {
        if right_input == 0.0 && forward_input == 0.0 {
            return (0, 0);
        }
        let yaw_rad = f64::from(self.active_yaw_micro_rad()) * 1e-6_f64;
        let (sy, cy) = DetMath::sin_cos_f64(yaw_rad);
        // RH Y-Up, -Z Forward: forward = (-sin(yaw), -cos(yaw)), right = (cos(yaw), -sin(yaw)).
        let mut wx = forward_input * (-sy) + right_input * cy;
        let mut wz = forward_input * (-cy) + right_input * (-sy);
        let mag = DetMath::sqrt_f64(wx * wx + wz * wz);
        if mag > 1.0 {
            wx /= mag;
            wz /= mag;
        }
        let mx = DetMath::round_f64(wx * 1000.0).clamp(-1000.0, 1000.0) as i16;
        let mz = DetMath::round_f64(wz * 1000.0).clamp(-1000.0, 1000.0) as i16;
        (mx, mz)
    }

    /// Resolves the live camera view strictly in `WorldPos` micrometers using `nomos_character`.
    pub fn scene_camera_view(&self, scout_pos: WorldPos, crouched: bool) -> SceneCameraView {
        match self.mode {
            CameraRigMode::Tactical => {
                // Blend pivot gently between scout and courtyard center so architecture & sentries remain framed.
                let px = (i128::from(scout_pos.0.x) * 45 / 100) as i64;
                let pz = ((i128::from(scout_pos.0.z) * 45 - 10_000_000_i128 * 100) / 100) as i64;
                let pivot = WorldPos::from_micrometers(px, 1_500_000, pz.clamp(-16_000_000, -4_000_000));
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::TacticalSandbox {
                        boom_distance_um: self.tactical_boom_um,
                        pitch_micro_rad: self.pitch_micro_rad,
                    },
                    pivot,
                    self.yaw_micro_rad,
                    -self.pitch_micro_rad,
                );
                let resolved = resolve_camera_rig(&input).expect("valid tactical rig");
                SceneCameraView {
                    origin: resolved.state.resolved_eye,
                    target: pivot,
                    fov_y_rad: self.fov_y_rad,
                    z_near: DEFAULT_PERSPECTIVE_Z_NEAR,
                    z_far: DEFAULT_PERSPECTIVE_Z_FAR,
                }
            }
            CameraRigMode::OverTheShoulder => {
                let eye_h = if crouched { 1_100_000 } else { 1_600_000 };
                let pivot = scout_pos.saturating_translate(I64Vec3::new(0, eye_h, 0));
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::OverTheShoulder {
                        arm_length_um: self.ots_arm_um,
                        shoulder_offset_um: 850_000,
                    },
                    pivot,
                    self.yaw_micro_rad,
                    self.pitch_micro_rad,
                );
                let resolved = resolve_camera_rig(&input).expect("valid OTS rig");
                let target = offset_along_dir_m(resolved.state.resolved_eye, resolved.forward, 14.0);
                SceneCameraView {
                    origin: resolved.state.resolved_eye,
                    target,
                    fov_y_rad: self.fov_y_rad,
                    z_near: DEFAULT_PERSPECTIVE_Z_NEAR,
                    z_far: DEFAULT_PERSPECTIVE_Z_FAR,
                }
            }
            CameraRigMode::FirstPerson => {
                let eye_h = if crouched { 1_020_000 } else { 1_620_000 };
                let eye_base = scout_pos.saturating_translate(I64Vec3::new(0, eye_h, 0));
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::FirstPersonCloseUp,
                    eye_base,
                    self.yaw_micro_rad,
                    self.pitch_micro_rad,
                );
                let resolved = resolve_camera_rig(&input).expect("valid FPS rig");
                // Step 0.45 m forward along gaze so the scout's own box does not obstruct FPS vision.
                let origin = offset_along_dir_m(resolved.state.resolved_eye, resolved.forward, 0.45);
                let target = offset_along_dir_m(origin, resolved.forward, 14.0);
                SceneCameraView {
                    origin,
                    target,
                    fov_y_rad: self.fov_y_rad,
                    z_near: DEFAULT_PERSPECTIVE_Z_NEAR,
                    z_far: DEFAULT_PERSPECTIVE_Z_FAR,
                }
            }
            CameraRigMode::FreeFlight => {
                let resolved = resolve_camera_rig(&self.free_input).expect("valid free rig");
                let target = offset_along_dir_m(resolved.state.resolved_eye, resolved.forward, 14.0);
                SceneCameraView {
                    origin: resolved.state.resolved_eye,
                    target,
                    fov_y_rad: self.fov_y_rad,
                    z_near: DEFAULT_PERSPECTIVE_Z_NEAR,
                    z_far: DEFAULT_PERSPECTIVE_Z_FAR,
                }
            }
        }
    }
}

/// Translates `origin` along unit vector `dir` by `distance_m` meters in exact `WorldPos` micrometers.
pub fn offset_along_dir_m(origin: WorldPos, dir: [f32; 3], distance_m: f64) -> WorldPos {
    let local = DVec3::new(
        f64::from(dir[0]) * distance_m,
        f64::from(dir[1]) * distance_m,
        f64::from(dir[2]) * distance_m,
    );
    WorldPos::from_region_relative_meters_f64(origin, local).unwrap_or(origin)
}

/// Builds a pure L1-deterministic right-handed rotation matrix `R_y(yaw) * R_x(pitch) * R_z(roll)`
/// using `DetMath::sin_cos_f32` (zero hardware trig intrinsics).
pub fn det_rotation_yxz_f32(yaw_rad: f32, pitch_rad: f32, roll_rad: f32) -> Mat4 {
    let (sy, cy) = DetMath::sin_cos_f32(yaw_rad);
    let (sp, cp) = DetMath::sin_cos_f32(pitch_rad);
    let (sr, cr) = DetMath::sin_cos_f32(roll_rad);
    let ry = Mat4::from_cols(
        Vec4::new(cy, 0.0, -sy, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(sy, 0.0, cy, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    let rx = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, cp, sp, 0.0),
        Vec4::new(0.0, -sp, cp, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    let rz = Mat4::from_cols(
        Vec4::new(cr, sr, 0.0, 0.0),
        Vec4::new(-sr, cr, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    ry * rx * rz
}
