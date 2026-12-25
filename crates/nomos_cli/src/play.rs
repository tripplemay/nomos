//! Universal Engine Native Interactive Sandbox Window (`nomos play` — macOS Metal 4 & Windows/Linux Vulkan 1.4).
//!
//! Genre-agnostic interactive 3D viewport for ANY resolved `.ron` scene:
//! - Real `oxijolt` (`CharacterVirtual`) KCC grounded on scene floor + static box colliders,
//! - All 4 universal camera rigs (`1`=Tactical, `2`=Over-The-Shoulder with Jolt spring-arm
//!   anti-clipping, `3`=First-Person `5cm` near-plane, `4`=Free-Flight 6-DoF),
//! - Live `GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK` toggle (`R`),
//! - Spacebar-pause 3D-SoM mouse raycast selection (`Space` + Left-Click -> `director_anchor.json`),
//! - Live 4-in-1 `3D-SoM` capture (`I`), PNG snapshot (`F12`), and `<500ms` `.ron`/`.slang` hot-reload.
//!
//! Zero reverse dependency on `cartridges/*` or `tools/*`: default scene path is a runtime string.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{mpsc, Arc};

use glam::{I64Vec3, Mat4, Vec3};
use nomos_character::{
    resolve_camera_rig, resolve_camera_rig_with_physics, step_free_director, CameraPerspectiveMode,
    CameraRigInput, JoltKccWorld, KccConfig, KccGroundState, KccHandle, KccStepOutput,
    ResolvedCameraRig, MAX_PITCH_MICRO_RAD,
};
use nomos_core::{
    math::DetMath, Tick, WorldPos, MICROMETERS_PER_CENTIMETER, MICROMETERS_PER_METER,
};
use nomos_mcp::{
    inspect_scene, project_world_pos_to_pixel, raycast_select_entity, DirectorSpatialAnchor,
    Rgba8, RgbaCanvas, WorldAabbUm,
};
use nomos_physics::{
    BodyCreateDesc, BodyMotionKind, ColliderShape, JoltPhysicsWorld, PhysicsStepConfig,
};
#[cfg(target_os = "macos")]
use nomos_rhi::{CompiledMetalHwRtShader, MetalRayTracingBackend, MetalRtFrameConfig};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use nomos_rhi::{CompiledVulkanHwRtShaders, VulkanRayTracingBackend, VulkanRtFrameConfig};
use nomos_rhi::{
    CompiledShaderPair, GeometryVisibilityMask, MetalRtCutawayRoof, SceneCameraView,
    SceneRenderSnapshot, SlangCompiler, WindowSurfaceBackend,
};
use nomos_world_ir::{
    resolve_scene_directory, rotate_xz_um_by_yaw, IrValue, PrefabColliderSpec,
    ResolvedEntityRecord, ResolvedSceneLockfile,
};
use notify::{Event, RecursiveMode, Watcher};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(target_os = "macos")]
use crate::rt_probe::resolve_metal_hw_rt_shader_path;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use crate::rt_probe::resolve_vulkan_hw_rt_shader_path;
use crate::{parse_size_arg, resolve_default_shader_path};

pub(crate) const DEFAULT_PLAY_SCENE_DIR: &str = "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
pub(crate) const DEFAULT_PLAY_WIDTH: u32 = 1280;
pub(crate) const DEFAULT_PLAY_HEIGHT: u32 = 720;
pub(crate) const DEFAULT_PLAY_CAPTURE_DIR: &str = "target/nomos_preview/play_smoke";
pub(crate) const DIRECTOR_ANCHOR_JSON_PATH: &str = "target/nomos_preview/director_anchor.json";
const SOM_CAPTURE_DIR: &str = "target/nomos_preview/som";
const SCREENSHOT_OUT_DIR: &str = "target/nomos_preview/play_screenshots";

const FIXED_DT_S: f32 = 1.0 / 60.0;
const HUD_LOGICAL_WIDTH: u32 = 640;
const HUD_LOGICAL_HEIGHT: u32 = 360;
const PLAY_FOV_Y_RAD: f32 = 0.85;
const WALK_SPEED_MPS: f32 = 4.6;
const SPRINT_SPEED_MPS: f32 = 7.6;
const CROUCH_SPEED_MPS: f32 = 2.3;
const FREE_FLY_SPEED_MPS: f32 = 9.0;
const ORBIT_ARROW_SPEED_URAD_PER_S: f32 = 1_550_000.0;
const ORBIT_MOUSE_SENS_URAD_PER_PX: f64 = 4_500.0;

/// Parsed CLI options for `nomos play`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlayOptions {
    pub scene_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub rt_enabled: bool,
    pub smoke_window: bool,
    pub capture_dir: PathBuf,
}

impl Default for PlayOptions {
    fn default() -> Self {
        Self {
            scene_dir: PathBuf::from(DEFAULT_PLAY_SCENE_DIR),
            width: DEFAULT_PLAY_WIDTH,
            height: DEFAULT_PLAY_HEIGHT,
            rt_enabled: false,
            smoke_window: false,
            capture_dir: PathBuf::from(DEFAULT_PLAY_CAPTURE_DIR),
        }
    }
}

pub(crate) fn parse_play_args(args: &[String]) -> Result<PlayOptions, String> {
    let mut opts = PlayOptions::default();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--scene" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --scene".to_owned())?;
                opts.scene_dir = PathBuf::from(val);
                idx += 2;
            }
            "--size" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --size".to_owned())?;
                let (w, h) = parse_size_arg(val)?;
                opts.width = w;
                opts.height = h;
                idx += 2;
            }
            "--rt" => {
                opts.rt_enabled = true;
                idx += 1;
            }
            "--smoke-window" => {
                opts.smoke_window = true;
                idx += 1;
            }
            "--capture-dir" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --capture-dir".to_owned())?;
                opts.capture_dir = PathBuf::from(val);
                idx += 2;
            }
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos play`.\nUsage: nomos play [--scene <dir>] [--size <WxH>] [--rt] [--smoke-window] [--capture-dir <dir>]"
                ));
            }
        }
    }
    Ok(opts)
}

/// Active universal camera rig selector (`1`–`4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraMode {
    Tactical,
    OverTheShoulder,
    FirstPerson,
    FreeFlight,
}

impl CameraMode {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Tactical => "1:TACTICAL",
            Self::OverTheShoulder => "2:OTS",
            Self::FirstPerson => "3:FPS",
            Self::FreeFlight => "4:FREE",
        }
    }
}

/// Authoritative `oxijolt` KCC + parallel static `JoltPhysicsWorld` for OTS spring-arm anti-clipping.
pub(crate) struct SandboxPhysics {
    pub kcc_world: JoltKccWorld,
    pub kcc_handle: KccHandle,
    pub camera_physics: JoltPhysicsWorld,
    pub static_collider_count: usize,
    pub spawn_pos: WorldPos,
    pub last_kcc: KccStepOutput,
}

fn entity_static_box_collider(rec: &ResolvedEntityRecord) -> Option<(WorldPos, I64Vec3, i32)> {
    let PrefabColliderSpec::Box { half_extents_um } = rec.collider? else {
        return None;
    };
    let lx = (rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) / 2;
    let ly = (rec.bounds_um.min_um[1] + rec.bounds_um.max_um[1]) / 2;
    let lz = (rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) / 2;
    let rot_xz = rotate_xz_um_by_yaw([lx, 0, lz], rec.yaw_micro_rad);
    let center = rec
        .world_pos
        .saturating_translate(I64Vec3::new(rot_xz[0], ly, rot_xz[2]));
    let half = I64Vec3::new(
        half_extents_um[0].max(50_000),
        half_extents_um[1].max(50_000),
        half_extents_um[2].max(50_000),
    );
    Some((center, half, rec.yaw_micro_rad))
}

fn point_overlaps_any_box(pos: WorldPos, boxes: &[(WorldPos, I64Vec3, i32)]) -> bool {
    let margin_um = 650_000_i128; // 65cm capsule clearance margin
    for &(center, half, yaw) in boxes {
        let [dx, dy, dz] = pos.delta_um_i128(center);
        // Only check boxes overlapping humanoid vertical span [0.0m, 1.8m] around pos.y
        let box_bottom_rel = -i128::from(half.y);
        let box_top_rel = i128::from(half.y);
        if dy + 1_800_000 < box_bottom_rel || dy > box_top_rel {
            continue;
        }
        // Transform horizontal offset into box local space via inverse yaw (-yaw)
        let clamped_dx = dx.clamp(i128::from(i64::MIN / 2), i128::from(i64::MAX / 2)) as i64;
        let clamped_dz = dz.clamp(i128::from(i64::MIN / 2), i128::from(i64::MAX / 2)) as i64;
        let local = rotate_xz_um_by_yaw([clamped_dx, 0, clamped_dz], -yaw);
        if i128::from(local[0]).abs() <= i128::from(half.x) + margin_um
            && i128::from(local[2]).abs() <= i128::from(half.z) + margin_um
        {
            return true;
        }
    }
    false
}

fn compute_scene_spawn_and_floor_center(
    lockfile: &ResolvedSceneLockfile,
    boxes: &[(WorldPos, I64Vec3, i32)],
) -> (WorldPos, WorldPos) {
    let anchor_origin = lockfile.anchor_cell.origin_world_pos();
    if lockfile.entities.is_empty() {
        return (
            anchor_origin.saturating_translate(I64Vec3::new(0, 50_000, 0)),
            anchor_origin,
        );
    }

    let mut min_x = i128::MAX;
    let mut max_x = i128::MIN;
    let mut min_z = i128::MAX;
    let mut max_z = i128::MIN;
    for rec in &lockfile.entities {
        let aabb = WorldAabbUm::from_record(rec);
        min_x = min_x.min(aabb.min_um[0]);
        max_x = max_x.max(aabb.max_um[0]);
        min_z = min_z.min(aabb.min_um[2]);
        max_z = max_z.max(aabb.max_um[2]);
    }
    let mid_x = ((min_x + max_x) / 2).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
    let mid_z = ((min_z + max_z) / 2).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
    let floor_center = WorldPos::from_micrometers(mid_x, -500_000, mid_z);

    // Place sandbox avatar near open courtyard south of center so the whole scene frames ahead (-Z).
    let span_z = (max_z - min_z).max(4_000_000);
    let south_offset = ((span_z / 4).min(6_000_000)) as i64;
    let mut candidate = WorldPos::from_micrometers(mid_x, 50_000, mid_z.saturating_add(south_offset));
    for _ in 0..16 {
        if !point_overlaps_any_box(candidate, boxes) {
            break;
        }
        candidate = candidate.saturating_translate(I64Vec3::new(0, 0, 2 * MICROMETERS_PER_METER));
    }
    (candidate, floor_center)
}

impl SandboxPhysics {
    pub(crate) fn from_lockfile(
        lockfile: &ResolvedSceneLockfile,
        preserve_pos: Option<WorldPos>,
    ) -> Result<Self, String> {
        let mut boxes = Vec::new();
        for rec in &lockfile.entities {
            if let Some(b) = entity_static_box_collider(rec) {
                boxes.push(b);
            }
        }
        let (default_spawn, floor_center) = compute_scene_spawn_and_floor_center(lockfile, &boxes);
        let spawn_pos = preserve_pos.unwrap_or(default_spawn);

        let mut kcc_world =
            JoltKccWorld::new(lockfile.anchor_cell).map_err(|e| format!("JoltKccWorld init: {e}"))?;
        let mut camera_physics = JoltPhysicsWorld::new(PhysicsStepConfig {
            anchor_cell: lockfile.anchor_cell,
            ..PhysicsStepConfig::default()
        })
        .map_err(|e| format!("JoltPhysicsWorld init: {e}"))?;

        let floor_half = I64Vec3::new(128 * MICROMETERS_PER_METER, 500_000, 128 * MICROMETERS_PER_METER);
        kcc_world
            .add_static_box_collider(floor_center, floor_half)
            .map_err(|e| format!("KCC floor collider: {e}"))?;
        camera_physics
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: floor_half,
                },
                position: floor_center,
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.6,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .map_err(|e| format!("Camera physics floor: {e}"))?;

        for &(center, half, yaw) in &boxes {
            kcc_world
                .add_oriented_static_box_collider(center, half, yaw, 0, 0)
                .map_err(|e| format!("KCC static box: {e}"))?;
            camera_physics
                .add_body(&BodyCreateDesc {
                    motion: BodyMotionKind::Static,
                    shape: ColliderShape::Box {
                        half_extents_um: half,
                    },
                    position: center,
                    yaw_micro_rad: yaw,
                    linear_velocity_mps: [0.0; 3],
                    friction: 0.6,
                    restitution: 0.0,
                    allow_sleeping: true,
                })
                .map_err(|e| format!("Camera physics box: {e}"))?;
        }
        kcc_world.optimize_broad_phase();
        camera_physics.optimize_broad_phase();

        let kcc_handle = kcc_world
            .create_humanoid_kcc(KccConfig::default(), spawn_pos)
            .map_err(|e| format!("create_humanoid_kcc: {e}"))?;

        // Settle avatar onto ground cleanly so initial state reports Grounded.
        let mut last_kcc = kcc_world
            .snapshot(kcc_handle)
            .map_err(|e| format!("kcc snapshot: {e}"))?;
        for _ in 0..16 {
            last_kcc = kcc_world
                .step_kcc(kcc_handle, [0.0, 0.0, 0.0], FIXED_DT_S)
                .map_err(|e| format!("kcc settle step: {e}"))?;
            if last_kcc.ground_state == KccGroundState::Grounded {
                break;
            }
        }

        Ok(Self {
            kcc_world,
            kcc_handle,
            camera_physics,
            static_collider_count: boxes.len() + 1,
            spawn_pos: last_kcc.position,
            last_kcc,
        })
    }

    pub(crate) fn step_velocity(&mut self, vel_mps: [f32; 3], dt_s: f32) -> Result<KccStepOutput, String> {
        let out = self
            .kcc_world
            .step_kcc(self.kcc_handle, vel_mps, dt_s)
            .map_err(|e| format!("step_kcc: {e}"))?;
        self.last_kcc = out;
        Ok(out)
    }
}

/// Universal 4-rig camera controller state driving `nomos_character::camera`.
#[derive(Clone, Debug)]
pub(crate) struct SandboxCamera {
    pub mode: CameraMode,
    pub yaw_micro_rad: i32,
    pub tactical_pitch_micro_rad: i32,
    pub tactical_boom_um: i64,
    pub ots_arm_um: i64,
    pub ots_shoulder_um: i64,
    pub ots_pitch_micro_rad: i32,
    pub fps_pitch_micro_rad: i32,
    pub free_input: CameraRigInput,
}

impl SandboxCamera {
    pub(crate) fn new_for_origin(initial_pivot: WorldPos) -> Self {
        let yaw_micro_rad = 620_000; // ~+35.5 deg SE overview facing NW across the scene
        let tactical_pitch_micro_rad = 560_000; // ~32 deg elevated isometric pitch
        Self {
            mode: CameraMode::Tactical,
            yaw_micro_rad,
            tactical_pitch_micro_rad,
            tactical_boom_um: 24 * MICROMETERS_PER_METER,
            ots_arm_um: 4_200_000,
            ots_shoulder_um: 65 * MICROMETERS_PER_CENTIMETER,
            ots_pitch_micro_rad: -200_000,
            fps_pitch_micro_rad: -50_000,
            free_input: CameraRigInput::new(
                CameraPerspectiveMode::FreeDirector,
                initial_pivot.saturating_translate(I64Vec3::new(
                    12 * MICROMETERS_PER_METER,
                    11 * MICROMETERS_PER_METER,
                    14 * MICROMETERS_PER_METER,
                )),
                yaw_micro_rad,
                -420_000,
            ),
        }
    }

    pub(crate) fn switch_mode(&mut self, next: CameraMode, current_rig: &ResolvedCameraRig) {
        if next == CameraMode::FreeFlight && self.mode != CameraMode::FreeFlight {
            self.free_input = CameraRigInput::new(
                CameraPerspectiveMode::FreeDirector,
                current_rig.state.resolved_eye,
                current_rig.yaw_micro_rad,
                current_rig.pitch_micro_rad,
            );
        }
        self.mode = next;
    }

    pub(crate) fn orbit(&mut self, yaw_delta_urad: i32, pitch_delta_urad: i32) {
        match self.mode {
            CameraMode::Tactical => {
                self.yaw_micro_rad = self.yaw_micro_rad.wrapping_add(yaw_delta_urad);
                self.tactical_pitch_micro_rad = self
                    .tactical_pitch_micro_rad
                    .saturating_add(pitch_delta_urad)
                    .clamp(220_000, 1_380_000);
            }
            CameraMode::OverTheShoulder => {
                self.yaw_micro_rad = self.yaw_micro_rad.wrapping_add(yaw_delta_urad);
                self.ots_pitch_micro_rad = self
                    .ots_pitch_micro_rad
                    .saturating_add(pitch_delta_urad)
                    .clamp(-1_050_000, 850_000);
            }
            CameraMode::FirstPerson => {
                self.yaw_micro_rad = self.yaw_micro_rad.wrapping_add(yaw_delta_urad);
                self.fps_pitch_micro_rad = self
                    .fps_pitch_micro_rad
                    .saturating_add(pitch_delta_urad)
                    .clamp(-1_350_000, 1_350_000);
            }
            CameraMode::FreeFlight => {
                self.free_input.yaw_micro_rad =
                    self.free_input.yaw_micro_rad.wrapping_add(yaw_delta_urad);
                self.free_input.pitch_micro_rad = self
                    .free_input
                    .pitch_micro_rad
                    .saturating_add(pitch_delta_urad)
                    .clamp(-MAX_PITCH_MICRO_RAD + 20_000, MAX_PITCH_MICRO_RAD - 20_000);
                self.yaw_micro_rad = self.free_input.yaw_micro_rad;
            }
        }
    }

    pub(crate) fn zoom(&mut self, scroll_lines: f32) {
        let delta_um = DetMath::round_f64(f64::from(scroll_lines) * 1_600_000.0) as i64;
        match self.mode {
            CameraMode::Tactical => {
                self.tactical_boom_um = self
                    .tactical_boom_um
                    .saturating_sub(delta_um)
                    .clamp(6 * MICROMETERS_PER_METER, 64 * MICROMETERS_PER_METER);
            }
            CameraMode::OverTheShoulder => {
                self.ots_arm_um = self
                    .ots_arm_um
                    .saturating_sub(delta_um / 3)
                    .clamp(1_400_000, 10 * MICROMETERS_PER_METER);
            }
            CameraMode::FirstPerson | CameraMode::FreeFlight => {}
        }
    }

    pub(crate) fn resolve(
        &self,
        avatar_pos: WorldPos,
        crouched: bool,
        camera_physics: &JoltPhysicsWorld,
    ) -> Result<(ResolvedCameraRig, SceneCameraView), String> {
        let eye_h_um = if crouched { 980_000 } else { 1_600_000 };
        let head_pivot = avatar_pos.saturating_translate(I64Vec3::new(0, eye_h_um, 0));

        let rig = match self.mode {
            CameraMode::Tactical => {
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::TacticalSandbox {
                        boom_distance_um: self.tactical_boom_um,
                        pitch_micro_rad: self.tactical_pitch_micro_rad,
                    },
                    head_pivot,
                    self.yaw_micro_rad,
                    0,
                );
                resolve_camera_rig(&input).map_err(|e| e.to_string())?
            }
            CameraMode::OverTheShoulder => {
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::OverTheShoulder {
                        arm_length_um: self.ots_arm_um,
                        shoulder_offset_um: self.ots_shoulder_um,
                    },
                    head_pivot,
                    self.yaw_micro_rad,
                    self.ots_pitch_micro_rad,
                );
                resolve_camera_rig_with_physics(&input, camera_physics).map_err(|e| e.to_string())?
            }
            CameraMode::FirstPerson => {
                let input = CameraRigInput::new(
                    CameraPerspectiveMode::FirstPersonCloseUp,
                    head_pivot,
                    self.yaw_micro_rad,
                    self.fps_pitch_micro_rad,
                );
                resolve_camera_rig(&input).map_err(|e| e.to_string())?
            }
            CameraMode::FreeFlight => {
                resolve_camera_rig(&self.free_input).map_err(|e| e.to_string())?
            }
        };

        let target = match self.mode {
            CameraMode::Tactical => rig.state.pivot,
            CameraMode::OverTheShoulder | CameraMode::FirstPerson | CameraMode::FreeFlight => {
                let look_dist_um = 12_000_000.0_f64;
                let delta = I64Vec3::new(
                    DetMath::round_f64(f64::from(rig.forward[0]) * look_dist_um) as i64,
                    DetMath::round_f64(f64::from(rig.forward[1]) * look_dist_um) as i64,
                    DetMath::round_f64(f64::from(rig.forward[2]) * look_dist_um) as i64,
                );
                rig.state.resolved_eye.saturating_translate(delta)
            }
        };

        let view = SceneCameraView {
            origin: rig.state.resolved_eye,
            target,
            fov_y_rad: PLAY_FOV_Y_RAD,
            z_near: (rig.near_plane_um as f32) / 1_000_000.0,
            z_far: 250.0,
        };
        Ok((rig, view))
    }
}

/// Selected entity metadata produced by Spacebar-pause 3D-SoM mouse raycast selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SelectedEntityInfo {
    pub ir_node_id: String,
    pub anchor: DirectorSpatialAnchor,
}

/// Complete HUD rendering parameters passed into [`render_play_hud`].
pub(crate) struct HudState<'a> {
    pub scene_id: &'a str,
    pub tick: Tick,
    pub fps: f32,
    pub camera_mode: CameraMode,
    pub spring_arm_occluded: bool,
    pub kcc_pos: WorldPos,
    pub ground_state: KccGroundState,
    pub crouched: bool,
    pub sprinting: bool,
    pub roof_cutaway: bool,
    pub rt_enabled: bool,
    pub paused: bool,
    pub selected: Option<&'a SelectedEntityInfo>,
    pub cursor_norm: (f32, f32),
    pub entity_count: usize,
    pub collider_count: usize,
    pub backend_label: &'a str,
    pub toast: Option<&'a str>,
}

/// Builds the 3D scene snapshot with interactive camera, cutaway, selection gold beacon, and KCC avatar.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_play_snapshot(
    lockfile: &ResolvedSceneLockfile,
    camera_view: SceneCameraView,
    width: u32,
    height: u32,
    roof_cutaway_active: bool,
    selected_entity_id: Option<&str>,
    camera_mode: CameraMode,
    avatar_pos: WorldPos,
    avatar_yaw_micro_rad: i32,
    crouched: bool,
) -> SceneRenderSnapshot {
    let mut snapshot = SceneRenderSnapshot::from_resolved_scene_with_camera(
        lockfile,
        camera_view,
        width,
        height,
        roof_cutaway_active,
        selected_entity_id,
    );

    if camera_mode != CameraMode::FirstPerson {
        let (torso_h, head_y, torso_col) = if crouched {
            (0.80_f32, 0.98_f32, [0.12, 0.58, 0.74, 1.0])
        } else {
            (1.30_f32, 1.50_f32, [0.16, 0.80, 0.94, 1.0])
        };
        // Torso / lower body capsule silhouette
        snapshot.append_world_box(
            camera_view.origin,
            avatar_pos,
            avatar_yaw_micro_rad,
            Vec3::new(0.56, torso_h, 0.42),
            Vec3::new(0.0, torso_h * 0.5, 0.0),
            torso_col,
            [0.20, 0.42, 0.0, 7.0],
        );
        // Head block
        snapshot.append_world_box(
            camera_view.origin,
            avatar_pos,
            avatar_yaw_micro_rad,
            Vec3::new(0.34, 0.34, 0.34),
            Vec3::new(0.0, head_y, 0.0),
            [0.92, 0.80, 0.66, 1.0],
            [0.05, 0.55, 0.0, 7.0],
        );
        // Facing visor indicator (-Z local forward)
        snapshot.append_world_box(
            camera_view.origin,
            avatar_pos,
            avatar_yaw_micro_rad,
            Vec3::new(0.26, 0.10, 0.12),
            Vec3::new(0.0, head_y + 0.03, -0.18),
            [1.60, 1.25, 0.25, 1.0],
            [0.10, 0.25, 0.0, 8.0],
        );
    }

    snapshot
}

/// Computes universal hardware BVH [`MetalRtCutawayRoof`] occluders (`ROOF_CUTAWAY_NO_LEAK` = `0b10`)
/// matching every hidden roof layer and sliced upper structural volume in `lockfile`.
pub(crate) fn build_play_cutaway_roofs(
    lockfile: &ResolvedSceneLockfile,
    camera_origin: WorldPos,
) -> Vec<MetalRtCutawayRoof> {
    let mut roofs = Vec::new();
    for rec in &lockfile.entities {
        if rec.bounds_um.is_zero_volume() {
            continue;
        }
        let size = rec.bounds_um.size_um();
        let sx = (size[0].max(100_000) as f64 / 1e6) as f32;
        let sy = (size[1].max(100_000) as f64 / 1e6) as f32;
        let sz = (size[2].max(100_000) as f64 / 1e6) as f32;
        let min_y_m = (rec.bounds_um.min_um[1] as f64 / 1e6) as f32;
        let max_y_m = (rec.bounds_um.max_um[1] as f64 / 1e6) as f32;
        let cx = ((rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) as f64 / 2e6) as f32;
        let cy = ((rec.bounds_um.min_um[1] + rec.bounds_um.max_um[1]) as f64 / 2e6) as f32;
        let cz = ((rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) as f64 / 2e6) as f32;

        let is_cutaway_layer = matches!(
            rec.merged_fields.get("cutaway_layer"),
            Some(IrValue::Int(layer)) if *layer > 0
        ) || rec.id.to_ascii_lowercase().contains("roof");

        let base_tf =
            rec.world_pos
                .camera_relative_transform_f32(camera_origin, rec.yaw_micro_rad, 0);

        if is_cutaway_layer {
            let model = (base_tf
                * Mat4::from_translation(Vec3::new(cx, cy, cz))
                * Mat4::from_scale(Vec3::new(sx, sy, sz)))
            .to_cols_array_2d();
            roofs.push(MetalRtCutawayRoof {
                model,
                base_color: [0.42, 0.34, 0.26, 1.0],
                visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
            });
        } else if rec.bounds_um.max_um[1] > 2_800_000 && min_y_m < 2.55 {
            let upper_h = (max_y_m - 2.6_f32).max(0.15);
            let upper_cy = 2.6_f32 + upper_h * 0.5;
            let model = (base_tf
                * Mat4::from_translation(Vec3::new(cx, upper_cy, cz))
                * Mat4::from_scale(Vec3::new(sx, upper_h, sz)))
            .to_cols_array_2d();
            roofs.push(MetalRtCutawayRoof {
                model,
                base_color: [0.46, 0.38, 0.28, 1.0],
                visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
            });
        }
    }
    roofs
}

/// Renders crisp semi-transparent 2D HUD bars + golden pause/anchor banner onto `RgbaCanvas`.
pub(crate) fn render_play_hud(state: &HudState<'_>) -> RgbaCanvas {
    let w = HUD_LOGICAL_WIDTH;
    let h = HUD_LOGICAL_HEIGHT;
    let mut canvas = RgbaCanvas::new(w, h, Rgba8::rgba(0, 0, 0, 0));

    let bar_bg = Rgba8::rgba(10, 16, 26, 212);
    let border_cyan = Rgba8::rgba(72, 168, 228, 225);
    let text_hi = Rgba8::rgb(240, 246, 255);
    let text_dim = Rgba8::rgb(172, 194, 218);
    let gold = Rgba8::rgb(248, 200, 62);
    let emerald = Rgba8::rgb(68, 216, 146);
    let amber = Rgba8::rgb(245, 166, 52);

    // Top bar
    canvas.fill_rect(0, 0, w as i32, 30, bar_bg);
    canvas.fill_rect(0, 29, w as i32, 1, border_cyan);

    let scene_short: String = state.scene_id.chars().take(32).collect();
    let fps_i = DetMath::round_f32(state.fps.clamp(0.0, 999.0)) as i32;
    let line1 = format!(
        "NOMOS PLAY | {} | TICK:{} | {:>3} FPS",
        scene_short, state.tick.0, fps_i
    );
    canvas.draw_text(8, 5, &line1, 1, text_hi);

    let ground_str = match state.ground_state {
        KccGroundState::Grounded => "GROUND",
        KccGroundState::SlidingSteepSlope => "SLIDE",
        KccGroundState::Airborne => "AIR",
    };
    let stance = if state.crouched {
        "CROUCH"
    } else if state.sprinting {
        "SPRINT"
    } else {
        "STAND"
    };
    let clip_tag = if state.spring_arm_occluded { " CLIP" } else { "" };
    let line2 = format!(
        "CAM:{}{} | KCC:{} {} | MASK:{:#04b}",
        state.camera_mode.label(),
        clip_tag,
        ground_str,
        stance,
        if state.roof_cutaway {
            GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
        } else {
            GeometryVisibilityMask::STANDARD_OPAQUE.0
        }
    );
    canvas.draw_text(8, 17, &line2, 1, text_dim);

    // Top-right cutaway + hardware RT status badges
    let (badge_txt, badge_bg, badge_border) = if state.roof_cutaway {
        ("CUTAWAY:ON", Rgba8::rgba(68, 42, 8, 235), amber)
    } else {
        ("CUTAWAY:OFF", Rgba8::rgba(14, 40, 32, 230), emerald)
    };
    let (bw, bh) = RgbaCanvas::measure_badge_pill(badge_txt, 1);
    let cutaway_x = (w as i32) - bw - 8;
    canvas.draw_badge_pill(
        nomos_mcp::PixelRect::new(cutaway_x, 7, bw, bh),
        badge_txt,
        1,
        badge_bg,
        badge_border,
        text_hi,
    );

    let (rt_txt, rt_bg, rt_border) = if state.rt_enabled {
        #[cfg(target_os = "macos")]
        let rt_label = "RT:METAL-HW+FX";
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let rt_label = "RT:VK1.4-HW";
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        let rt_label = "RT:HW";
        (
            rt_label,
            Rgba8::rgba(8, 52, 66, 238),
            Rgba8::rgb(56, 224, 240),
        )
    } else {
        ("RASTER", Rgba8::rgba(22, 32, 48, 224), border_cyan)
    };
    let (rt_bw, rt_bh) = RgbaCanvas::measure_badge_pill(rt_txt, 1);
    canvas.draw_badge_pill(
        nomos_mcp::PixelRect::new(cutaway_x - rt_bw - 6, 7, rt_bw, rt_bh),
        rt_txt,
        1,
        rt_bg,
        rt_border,
        text_hi,
    );

    // Golden Spacebar Pause / Director 3D-SoM Anchor Banner
    if state.paused {
        let bx = 36;
        let by = 36;
        let bwidth = (w as i32) - 72;
        let bheight = 36;
        canvas.fill_rect(bx, by, bwidth, bheight, Rgba8::rgba(36, 26, 6, 232));
        canvas.stroke_rect(bx, by, bwidth, bheight, 2, gold);
        canvas.draw_text(
            bx + 10,
            by + 6,
            "[PAUSED] DIRECTOR 3D-SOM RAYCAST MODE - LEFT-CLICK ENTITY",
            1,
            gold,
        );
        let detail = if let Some(sel) = state.selected {
            let p = sel.anchor.hit_world_pos;
            format!(
                "ANCHOR [#{}] {} AT ({:.2}, {:.2}, {:.2})m -> director_anchor.json",
                sel.anchor.selected_som_badge_id,
                sel.ir_node_id,
                p.0.x as f64 / 1e6,
                p.0.y as f64 / 1e6,
                p.0.z as f64 / 1e6
            )
        } else {
            "NO ANCHOR SELECTED - CLICK ANY 3D ENTITY TO WRITE director_anchor.json".to_owned()
        };
        canvas.draw_text(bx + 10, by + 20, &detail, 1, text_hi);

        // Golden cursor reticle for raycast aiming
        let cx = DetMath::round_f32(state.cursor_norm.0.clamp(0.0, 1.0) * (w as f32)) as i32;
        let cy = DetMath::round_f32(state.cursor_norm.1.clamp(0.0, 1.0) * (h as f32)) as i32;
        canvas.stroke_circle(cx, cy, 7, gold);
        canvas.draw_line(cx - 11, cy, cx - 3, cy, gold);
        canvas.draw_line(cx + 3, cy, cx + 11, cy, gold);
        canvas.draw_line(cx, cy - 11, cx, cy - 3, gold);
        canvas.draw_line(cx, cy + 3, cx, cy + 11, gold);
    } else if matches!(
        state.camera_mode,
        CameraMode::FirstPerson | CameraMode::OverTheShoulder
    ) {
        let cx = (w / 2) as i32;
        let cy = (h / 2) as i32;
        let ret = Rgba8::rgba(225, 242, 255, 185);
        canvas.draw_line(cx - 6, cy, cx - 2, cy, ret);
        canvas.draw_line(cx + 2, cy, cx + 6, cy, ret);
        canvas.draw_line(cx, cy - 6, cx, cy - 2, ret);
        canvas.draw_line(cx, cy + 2, cx, cy + 6, ret);
    }

    // Bottom info & controls bar
    let bot_y = (h as i32) - 30;
    canvas.fill_rect(0, bot_y, w as i32, 30, bar_bg);
    canvas.fill_rect(0, bot_y, w as i32, 1, border_cyan);

    let cell = state.kcc_pos.cell_id().0;
    let info_line = if let Some(msg) = state.toast {
        msg.to_owned()
    } else {
        format!(
            "POS:({:.2},{:.2},{:.2})m | CELL:({},{},{}) | ENT:{} COL:{} | {}",
            state.kcc_pos.0.x as f64 / 1e6,
            state.kcc_pos.0.y as f64 / 1e6,
            state.kcc_pos.0.z as f64 / 1e6,
            cell.x,
            cell.y,
            cell.z,
            state.entity_count,
            state.collider_count,
            state.backend_label
        )
    };
    let info_col = if state.toast.is_some() { gold } else { emerald };
    canvas.draw_text(8, bot_y + 5, &info_line, 1, info_col);
    canvas.draw_text(
        8,
        bot_y + 17,
        "WASD:Move Shift:Run C:Crouch 1-4:Cam RMB:Orbit R:Cut T:RT-GI Space:Pause+Click I:SoM F12:Snap Esc:Quit",
        1,
        text_dim,
    );

    canvas
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Formats a [`DirectorSpatialAnchor`] as deterministic, strictly valid JSON.
pub(crate) fn format_director_anchor_json(
    scene_id: &str,
    ir_node_id: &str,
    anchor: &DirectorSpatialAnchor,
) -> String {
    let p = anchor.hit_world_pos.0;
    let mut s = String::with_capacity(384);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"scene_id\": \"{}\",", json_escape(scene_id));
    let _ = writeln!(s, "  \"ir_node_id\": \"{}\",", json_escape(ir_node_id));
    let _ = writeln!(s, "  \"paused_at_tick\": {},", anchor.paused_at_tick.0);
    let _ = writeln!(
        s,
        "  \"selected_som_badge_id\": {},",
        anchor.selected_som_badge_id
    );
    let _ = writeln!(s, "  \"selected_entity\": {{");
    let _ = writeln!(s, "    \"index\": {},", anchor.selected_entity.index);
    let _ = writeln!(
        s,
        "    \"generation\": {}",
        anchor.selected_entity.generation
    );
    let _ = writeln!(s, "  }},");
    let _ = writeln!(
        s,
        "  \"hit_world_pos_um\": [{}, {}, {}],",
        p.x, p.y, p.z
    );
    let _ = writeln!(
        s,
        "  \"hit_world_pos_m\": [{:.6}, {:.6}, {:.6}],",
        p.x as f64 / 1e6,
        p.y as f64 / 1e6,
        p.z as f64 / 1e6
    );
    let _ = writeln!(
        s,
        "  \"director_note\": \"{}\"",
        json_escape(&anchor.director_note)
    );
    let _ = writeln!(s, "}}");
    s
}

fn write_director_anchor_json(
    path: &Path,
    scene_id: &str,
    ir_node_id: &str,
    anchor: &DirectorSpatialAnchor,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let payload = format_director_anchor_json(scene_id, ir_node_id, anchor);
    fs::write(path, payload).map_err(|e| format!("write {}: {e}", path.display()))
}

fn is_relevant_hot_reload_path(path: &Path) -> Option<(bool, bool)> {
    let file_name = path.file_name().and_then(|n| n.to_str())?;
    if file_name == "scene.resolved.ron"
        || file_name.ends_with(".resolved.ron")
        || file_name.ends_with(".tmp")
        || file_name.starts_with("._")
    {
        return None;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some("ron") => Some((true, false)),
        Some("slang") => Some((false, true)),
        _ => None,
    }
}

struct HotReloadWatcher {
    _watcher: notify::RecommendedWatcher,
    rx: mpsc::Receiver<notify::Result<Event>>,
}

impl HotReloadWatcher {
    fn start(scene_dir: &Path, shader_path: &Path) -> Result<Self, String> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|e| format!("notify watcher init: {e}"))?;
        watcher
            .watch(scene_dir, RecursiveMode::Recursive)
            .map_err(|e| format!("watch {}: {e}", scene_dir.display()))?;
        let shader_parent = shader_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        watcher
            .watch(shader_parent, RecursiveMode::NonRecursive)
            .map_err(|e| format!("watch {}: {e}", shader_parent.display()))?;
        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    fn poll_changes(&self) -> (bool, bool) {
        let mut need_scene = false;
        let mut need_shader = false;
        while let Ok(item) = self.rx.try_recv() {
            if let Ok(event) = item {
                for p in &event.paths {
                    if let Some((s, sh)) = is_relevant_hot_reload_path(p) {
                        need_scene |= s;
                        need_shader |= sh;
                    }
                }
            }
        }
        (need_scene, need_shader)
    }
}

/// Picks the best visible non-cutaway entity inside the frustum for automated smoke verification
/// without hardcoding any genre/cartridge-specific entity IDs.
fn select_best_visible_entity_for_smoke(
    lockfile: &ResolvedSceneLockfile,
    camera: SceneCameraView,
    width: u32,
    height: u32,
    roof_cutaway_active: bool,
    paused_at_tick: Tick,
) -> Option<(SelectedEntityInfo, (f32, f32))> {
    let mut candidates: Vec<(i128, usize)> = Vec::new();
    for (idx, rec) in lockfile.entities.iter().enumerate() {
        if rec.bounds_um.is_zero_volume() {
            continue;
        }
        if roof_cutaway_active
            && (matches!(rec.merged_fields.get("cutaway_layer"), Some(IrValue::Int(l)) if *l > 0)
                || rec.id.to_ascii_lowercase().contains("roof"))
        {
            continue;
        }
        let sz = rec.bounds_um.size_um();
        let vol = i128::from(sz[0].max(1)) * i128::from(sz[1].max(1)) * i128::from(sz[2].max(1));
        candidates.push((vol, idx));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for &(_, idx) in &candidates {
        let rec = &lockfile.entities[idx];
        let aabb = WorldAabbUm::from_record(rec);
        let center = aabb.center_world_pos();
        let Some((px, py, _)) = project_world_pos_to_pixel(
            center,
            camera.origin,
            camera.target,
            camera.fov_y_rad,
            width,
            height,
        ) else {
            continue;
        };
        if px < 16.0
            || px > (width as f32) - 16.0
            || py < 36.0
            || py > (height as f32) - 36.0
        {
            continue;
        }
        let note = format!(
            "nomos play Spacebar-pause 3D-SoM raycast selection on {}",
            rec.id
        );
        if let Some(anchor) = raycast_select_entity(
            lockfile,
            camera.origin,
            camera.target,
            camera.fov_y_rad,
            width,
            height,
            px,
            py,
            paused_at_tick,
            note,
        ) {
            let hit_idx = anchor.selected_som_badge_id.saturating_sub(1) as usize;
            let ir_node_id = lockfile
                .entities
                .get(hit_idx)
                .map_or_else(|| rec.id.clone(), |e| e.id.clone());
            return Some((
                SelectedEntityInfo { ir_node_id, anchor },
                (px / (width as f32), py / (height as f32)),
            ));
        }
    }
    None
}

struct PlayApp {
    opts: PlayOptions,
    shader_path: PathBuf,
    lockfile: ResolvedSceneLockfile,
    shaders: CompiledShaderPair,
    physics: SandboxPhysics,
    camera: SandboxCamera,
    watcher: Option<HotReloadWatcher>,
    window: Option<Arc<Window>>,
    surface: Option<WindowSurfaceBackend>,

    // Cross-platform Hardware RT live toggle state (macOS Metal 4 + MetalFX / Windows & Linux Vulkan 1.4)
    rt_enabled: bool,
    #[cfg(target_os = "macos")]
    rt_shader_path: PathBuf,
    #[cfg(target_os = "macos")]
    rt_shader: Option<CompiledMetalHwRtShader>,
    #[cfg(target_os = "macos")]
    rt_backend: Option<MetalRayTracingBackend>,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_shader_path: PathBuf,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_shader: Option<CompiledVulkanHwRtShaders>,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_backend: Option<VulkanRayTracingBackend>,
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    rt_frame_index: u32,
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    rt_reset_pending: bool,

    // Interactive input & simulation state
    keys_held: BTreeSet<KeyCode>,
    right_mouse_down: bool,
    cursor_px: (f64, f64),
    last_drag_px: Option<(f64, f64)>,
    avatar_yaw_micro_rad: i32,
    crouched: bool,
    roof_cutaway: bool,
    paused: bool,
    selected: Option<SelectedEntityInfo>,
    tick: Tick,
    sim_accum_s: f32,
    fps_smoothed: f32,
    toast_text: Option<String>,
    toast_ticks_left: u32,

    #[allow(clippy::disallowed_types)]
    last_frame_instant: Option<std::time::Instant>,

    // Smoke-window automation state
    smoke_step: u32,
    smoke_rigs_visited: u8,
    smoke_done: bool,
    exit_error: Option<String>,
}

impl PlayApp {
    fn new(opts: PlayOptions) -> Result<Self, String> {
        let lockfile = resolve_scene_directory(&opts.scene_dir)
            .map_err(|e| format!("resolve scene '{}': {e}", opts.scene_dir.display()))?;
        let shader_path = resolve_default_shader_path();
        let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&shader_path)
            .map_err(|e| format!("compile shaders '{}': {e}", shader_path.display()))?;
        let physics = SandboxPhysics::from_lockfile(&lockfile, None)?;
        let camera = SandboxCamera::new_for_origin(physics.spawn_pos);
        let watcher = if opts.smoke_window {
            None
        } else {
            HotReloadWatcher::start(&opts.scene_dir, &shader_path).ok()
        };

        #[cfg(target_os = "macos")]
        let rt_shader_path = resolve_metal_hw_rt_shader_path();
        #[cfg(target_os = "macos")]
        let (rt_enabled, rt_shader, rt_backend) = if opts.rt_enabled {
            let compiled = SlangCompiler::compile_metal_hw_rt_with_fallback(&rt_shader_path)
                .map_err(|e| format!("compile HW RT shader '{}': {e}", rt_shader_path.display()))?;
            let backend = MetalRayTracingBackend::new_headless()
                .map_err(|e| format!("init MetalRayTracingBackend: {e}"))?;
            if !backend.capabilities().supports_raytracing {
                return Err(format!(
                    "Metal device '{}' does not support hardware ray tracing",
                    backend.device_name()
                ));
            }
            (true, Some(compiled), Some(backend))
        } else {
            (false, None, None)
        };
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let rt_shader_path = resolve_vulkan_hw_rt_shader_path();
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let (rt_enabled, rt_shader, rt_backend) = if opts.rt_enabled {
            let compiled = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&rt_shader_path)
                .map_err(|e| {
                    format!(
                        "compile Vulkan HW RT shader '{}': {e}",
                        rt_shader_path.display()
                    )
                })?;
            let backend = VulkanRayTracingBackend::new_headless()
                .map_err(|e| format!("init VulkanRayTracingBackend: {e}"))?;
            let caps = backend.capabilities();
            if !(caps.supports_ray_query && caps.supports_acceleration_structure) {
                return Err(format!(
                    "Vulkan device '{}' does not support hardware ray tracing",
                    backend.device_name()
                ));
            }
            (true, Some(compiled), Some(backend))
        } else {
            (false, None, None)
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        let rt_enabled = {
            if opts.rt_enabled {
                eprintln!(
                    "[nomos play] --rt requires macOS Metal 4 or Windows/Linux Vulkan 1.4 HW RT; falling back to Raster PBR."
                );
            }
            false
        };

        Ok(Self {
            opts,
            shader_path,
            lockfile,
            shaders,
            physics,
            camera,
            watcher,
            window: None,
            surface: None,
            rt_enabled,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_shader_path,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_shader,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_backend,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_frame_index: 0,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_reset_pending: true,
            keys_held: BTreeSet::new(),
            right_mouse_down: false,
            cursor_px: (640.0, 360.0),
            last_drag_px: None,
            avatar_yaw_micro_rad: 0,
            crouched: false,
            roof_cutaway: false,
            paused: false,
            selected: None,
            tick: Tick::GENESIS,
            sim_accum_s: 0.0,
            fps_smoothed: 60.0,
            toast_text: None,
            toast_ticks_left: 0,
            last_frame_instant: None,
            smoke_step: 0,
            smoke_rigs_visited: 0,
            smoke_done: false,
            exit_error: None,
        })
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_text = Some(msg.into());
        self.toast_ticks_left = 180;
    }

    fn mark_rt_history_reset(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        {
            self.rt_reset_pending = true;
            self.rt_frame_index = 0;
            if let Some(rt) = &mut self.rt_backend {
                rt.reset_temporal_history();
            }
        }
    }

    fn toggle_rt_mode(&mut self) {
        #[cfg(target_os = "macos")]
        {
            if self.rt_enabled {
                self.rt_enabled = false;
                self.set_toast("RENDERER: RASTER PBR");
                println!("[nomos play] Switched renderer -> Raster PBR");
                return;
            }
            if self.rt_shader.is_none() {
                match SlangCompiler::compile_metal_hw_rt_with_fallback(&self.rt_shader_path) {
                    Ok(s) => self.rt_shader = Some(s),
                    Err(err) => {
                        self.set_toast(format!("RT SHADER ERR: {err}"));
                        return;
                    }
                }
            }
            if self.rt_backend.is_none() {
                match MetalRayTracingBackend::new_headless() {
                    Ok(b) if b.capabilities().supports_raytracing => {
                        self.rt_backend = Some(b);
                    }
                    Ok(b) => {
                        self.set_toast(format!(
                            "METAL DEVICE '{}' LACKS HW RT",
                            b.device_name()
                        ));
                        return;
                    }
                    Err(err) => {
                        self.set_toast(format!("RT INIT ERR: {err}"));
                        return;
                    }
                }
            }
            self.rt_enabled = true;
            self.mark_rt_history_reset();
            let dev = self
                .rt_backend
                .as_ref()
                .map_or("Apple Metal", MetalRayTracingBackend::device_name)
                .to_owned();
            let msg = format!("RT:METAL-HW+FX ON ({dev} | RayQuery + MetalFX)");
            println!("[nomos play] {msg}");
            self.set_toast(msg);
        }

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            if self.rt_enabled {
                self.rt_enabled = false;
                self.set_toast("RENDERER: RASTER PBR");
                println!("[nomos play] Switched renderer -> Raster PBR");
                return;
            }
            if self.rt_shader.is_none() {
                match SlangCompiler::compile_vulkan_hw_rt_with_fallback(&self.rt_shader_path) {
                    Ok(s) => self.rt_shader = Some(s),
                    Err(err) => {
                        self.set_toast(format!("VK RT SHADER ERR: {err}"));
                        return;
                    }
                }
            }
            if self.rt_backend.is_none() {
                match VulkanRayTracingBackend::new_headless() {
                    Ok(b)
                        if b.capabilities().supports_ray_query
                            && b.capabilities().supports_acceleration_structure =>
                    {
                        self.rt_backend = Some(b);
                    }
                    Ok(b) => {
                        self.set_toast(format!(
                            "VULKAN DEVICE '{}' LACKS HW RT",
                            b.device_name()
                        ));
                        return;
                    }
                    Err(err) => {
                        self.set_toast(format!("VK RT INIT ERR: {err}"));
                        return;
                    }
                }
            }
            self.rt_enabled = true;
            self.mark_rt_history_reset();
            let summary = self.rt_backend.as_ref().map_or_else(
                || "Vulkan 1.4 HW RT".to_owned(),
                |b| {
                    let c = b.capabilities();
                    format!(
                        "{} | {} | Vulkan {}.{}.{}",
                        c.device_name,
                        c.vendor.display_name(),
                        c.api_version_major,
                        c.api_version_minor,
                        c.api_version_patch
                    )
                },
            );
            let msg = format!("RT:VK1.4-HW ON ({summary})");
            println!("[nomos play] {msg}");
            self.set_toast(msg);
        }

        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            self.set_toast("HARDWARE RT REQUIRES MACOS METAL 4 OR WINDOWS/LINUX VULKAN 1.4");
        }
    }

    #[cfg(target_os = "macos")]
    fn render_hw_rt_frame(
        &mut self,
        cam_view: SceneCameraView,
        target_w: u32,
        target_h: u32,
    ) -> Result<nomos_rhi::RenderedFrame, String> {
        let rt_h = 360_u32.min(target_h.max(96));
        let rt_w = ((u64::from(target_w.max(128)) * u64::from(rt_h)) / u64::from(target_h.max(1)))
            .clamp(128, 800) as u32;
        let snap = build_play_snapshot(
            &self.lockfile,
            cam_view,
            rt_w,
            rt_h,
            self.roof_cutaway,
            self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
            self.camera.mode,
            self.physics.last_kcc.position,
            self.avatar_yaw_micro_rad,
            self.crouched,
        );
        let cutaway_roof_boxes = if self.roof_cutaway {
            build_play_cutaway_roofs(&self.lockfile, cam_view.origin)
        } else {
            Vec::new()
        };
        let shader = self
            .rt_shader
            .as_ref()
            .ok_or_else(|| "HW RT shader missing".to_owned())?;
        let rt = self
            .rt_backend
            .as_mut()
            .ok_or_else(|| "MetalRayTracingBackend missing".to_owned())?;
        let cfg = MetalRtFrameConfig {
            frame_index: self.rt_frame_index,
            reset_history: self.rt_reset_pending,
            enable_metalfx_denoiser: true,
            capture_noisy_comparison: false,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            cutaway_roof_boxes,
        };
        let out = rt
            .render_scene(shader, &snap, &cfg)
            .map_err(|e| format!("MetalRayTracingBackend::render_scene: {e}"))?;
        self.rt_frame_index = self.rt_frame_index.wrapping_add(1);
        self.rt_reset_pending = false;
        Ok(out.frame)
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn render_hw_rt_frame(
        &mut self,
        cam_view: SceneCameraView,
        target_w: u32,
        target_h: u32,
    ) -> Result<nomos_rhi::RenderedFrame, String> {
        let rt_h = 360_u32.min(target_h.max(96));
        let rt_w = ((u64::from(target_w.max(128)) * u64::from(rt_h)) / u64::from(target_h.max(1)))
            .clamp(128, 800) as u32;
        let snap = build_play_snapshot(
            &self.lockfile,
            cam_view,
            rt_w,
            rt_h,
            self.roof_cutaway,
            self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
            self.camera.mode,
            self.physics.last_kcc.position,
            self.avatar_yaw_micro_rad,
            self.crouched,
        );
        let cutaway_roof_boxes = if self.roof_cutaway {
            build_play_cutaway_roofs(&self.lockfile, cam_view.origin)
        } else {
            Vec::new()
        };
        let shader = self
            .rt_shader
            .as_ref()
            .ok_or_else(|| "Vulkan HW RT shader missing".to_owned())?;
        let rt = self
            .rt_backend
            .as_mut()
            .ok_or_else(|| "VulkanRayTracingBackend missing".to_owned())?;
        let cfg = VulkanRtFrameConfig {
            frame_index: self.rt_frame_index,
            reset_history: self.rt_reset_pending,
            enable_denoiser: true,
            capture_noisy_comparison: false,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            cutaway_roof_boxes,
            ..VulkanRtFrameConfig::default()
        };
        let out = rt
            .render_scene(shader, &snap, &cfg)
            .map_err(|e| format!("VulkanRayTracingBackend::render_scene: {e}"))?;
        self.rt_frame_index = self.rt_frame_index.wrapping_add(1);
        self.rt_reset_pending = false;
        Ok(out.frame)
    }

    fn is_sprinting(&self) -> bool {
        !self.crouched
            && (self.keys_held.contains(&KeyCode::ShiftLeft)
                || self.keys_held.contains(&KeyCode::ShiftRight))
    }

    fn step_simulation_tick(&mut self) -> Result<(), String> {
        if self.toast_ticks_left > 0 {
            self.toast_ticks_left -= 1;
            if self.toast_ticks_left == 0 {
                self.toast_text = None;
            }
        }

        // Arrow key camera orbit works even while paused so the director can inspect angles.
        let mut yaw_delta = 0.0_f32;
        let mut pitch_delta = 0.0_f32;
        if self.keys_held.contains(&KeyCode::ArrowLeft) {
            yaw_delta += ORBIT_ARROW_SPEED_URAD_PER_S * FIXED_DT_S;
        }
        if self.keys_held.contains(&KeyCode::ArrowRight) {
            yaw_delta -= ORBIT_ARROW_SPEED_URAD_PER_S * FIXED_DT_S;
        }
        if self.keys_held.contains(&KeyCode::ArrowUp) {
            pitch_delta += ORBIT_ARROW_SPEED_URAD_PER_S * 0.75 * FIXED_DT_S;
        }
        if self.keys_held.contains(&KeyCode::ArrowDown) {
            pitch_delta -= ORBIT_ARROW_SPEED_URAD_PER_S * 0.75 * FIXED_DT_S;
        }
        if yaw_delta != 0.0 || pitch_delta != 0.0 {
            self.camera.orbit(
                DetMath::round_f32(yaw_delta) as i32,
                DetMath::round_f32(pitch_delta) as i32,
            );
        }

        if self.paused {
            return Ok(());
        }

        let mut fwd_in = 0.0_f32;
        let mut right_in = 0.0_f32;
        if self.keys_held.contains(&KeyCode::KeyW) {
            fwd_in += 1.0;
        }
        if self.keys_held.contains(&KeyCode::KeyS) {
            fwd_in -= 1.0;
        }
        if self.keys_held.contains(&KeyCode::KeyD) {
            right_in += 1.0;
        }
        if self.keys_held.contains(&KeyCode::KeyA) {
            right_in -= 1.0;
        }

        if self.camera.mode == CameraMode::FreeFlight {
            let mut up_in = 0.0_f32;
            if self.keys_held.contains(&KeyCode::KeyE) {
                up_in += 1.0;
            }
            if self.keys_held.contains(&KeyCode::KeyQ) {
                up_in -= 1.0;
            }
            let speed = if self.is_sprinting() {
                FREE_FLY_SPEED_MPS * 1.8
            } else {
                FREE_FLY_SPEED_MPS
            };
            let _ = step_free_director(
                &mut self.camera.free_input,
                [right_in * speed, up_in * speed, fwd_in * speed],
                0,
                0,
                FIXED_DT_S,
            )
            .map_err(|e| e.to_string())?;
            self.physics.step_velocity([0.0, 0.0, 0.0], FIXED_DT_S)?;
        } else {
            let yaw_rad = (self.camera.yaw_micro_rad as f32) * 1e-6_f32;
            let (sy, cy) = DetMath::sin_cos_f32(yaw_rad);
            let mut vx = (-sy) * fwd_in + cy * right_in;
            let mut vz = (-cy) * fwd_in + (-sy) * right_in;
            let len_sq = vx * vx + vz * vz;
            if len_sq > 1e-6_f32 {
                let inv = 1.0_f32 / DetMath::sqrt_f32(len_sq);
                let speed = if self.crouched {
                    CROUCH_SPEED_MPS
                } else if self.is_sprinting() {
                    SPRINT_SPEED_MPS
                } else {
                    WALK_SPEED_MPS
                };
                vx *= inv * speed;
                vz *= inv * speed;
                let facing_rad = DetMath::atan2_f32(-vx, -vz);
                self.avatar_yaw_micro_rad = DetMath::round_f32(facing_rad * 1_000_000.0) as i32;
            } else {
                vx = 0.0;
                vz = 0.0;
            }
            self.physics.step_velocity([vx, 0.0, vz], FIXED_DT_S)?;
        }

        self.tick = self.tick.next().unwrap_or(self.tick);
        Ok(())
    }

    fn poll_hot_reload(&mut self) {
        let Some(watcher) = &self.watcher else {
            return;
        };
        let (need_scene, need_shader) = watcher.poll_changes();
        if !need_scene && !need_shader {
            return;
        }
        #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
        let start = std::time::Instant::now();
        let mut parts = Vec::new();
        if need_scene {
            match resolve_scene_directory(&self.opts.scene_dir) {
                Ok(new_lock) => {
                    let cur_pos = self.physics.last_kcc.position;
                    match SandboxPhysics::from_lockfile(&new_lock, Some(cur_pos)) {
                        Ok(new_phys) => {
                            self.physics = new_phys;
                            self.lockfile = new_lock;
                            if let Some(sel) = &self.selected {
                                if !self.lockfile.entities.iter().any(|e| e.id == sel.ir_node_id) {
                                    self.selected = None;
                                }
                            }
                            parts.push("RON");
                        }
                        Err(err) => self.set_toast(format!("HOT-RELOAD PHYSICS ERR: {err}")),
                    }
                }
                Err(err) => self.set_toast(format!("HOT-RELOAD RON ERR: {err}")),
            }
        }
        if need_shader {
            match SlangCompiler::compile_pbr_dual_track_with_fallback(&self.shader_path) {
                Ok(new_shaders) => {
                    self.shaders = new_shaders;
                    parts.push("SLANG");
                }
                Err(err) => self.set_toast(format!("HOT-RELOAD SLANG ERR: {err}")),
            }
            #[cfg(target_os = "macos")]
            if self.rt_shader.is_some() {
                match SlangCompiler::compile_metal_hw_rt_with_fallback(&self.rt_shader_path) {
                    Ok(new_rt) => {
                        self.rt_shader = Some(new_rt);
                        parts.push("RT-SLANG");
                    }
                    Err(err) => self.set_toast(format!("HOT-RELOAD RT-SLANG ERR: {err}")),
                }
            }
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            if self.rt_shader.is_some() {
                match SlangCompiler::compile_vulkan_hw_rt_with_fallback(&self.rt_shader_path) {
                    Ok(new_rt) => {
                        self.rt_shader = Some(new_rt);
                        parts.push("RT-SLANG");
                    }
                    Err(err) => self.set_toast(format!("HOT-RELOAD RT-SLANG ERR: {err}")),
                }
            }
        }
        if !parts.is_empty() {
            self.mark_rt_history_reset();
            #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
            let ms = start.elapsed().as_millis();
            let msg = format!("HOT-RELOAD {} OK ({ms}ms)", parts.join("+"));
            println!("[nomos play] {msg}");
            self.set_toast(msg);
        }
    }

    fn handle_left_click_raycast(&mut self) {
        if !self.paused {
            return;
        }
        let Some(surface) = &self.surface else {
            return;
        };
        let (w, h) = surface.size();
        let Ok((_, cam_view)) = self.camera.resolve(
            self.physics.last_kcc.position,
            self.crouched,
            &self.physics.camera_physics,
        ) else {
            return;
        };

        let px = self.cursor_px.0 as f32;
        let py = self.cursor_px.1 as f32;
        if let Some(anchor) = raycast_select_entity(
            &self.lockfile,
            cam_view.origin,
            cam_view.target,
            cam_view.fov_y_rad,
            w,
            h,
            px,
            py,
            self.tick,
            "nomos play Spacebar-pause 3D-SoM mouse raycast selection",
        ) {
            let idx = anchor.selected_som_badge_id.saturating_sub(1) as usize;
            let ir_node_id = self
                .lockfile
                .entities
                .get(idx)
                .map_or_else(|| format!("entity_{}", anchor.selected_som_badge_id), |e| e.id.clone());
            let anchor_path = Path::new(DIRECTOR_ANCHOR_JSON_PATH);
            match write_director_anchor_json(anchor_path, &self.lockfile.scene_id, &ir_node_id, &anchor) {
                Ok(()) => {
                    let msg = format!(
                        "ANCHOR [#{}] {} -> {}",
                        anchor.selected_som_badge_id, ir_node_id, DIRECTOR_ANCHOR_JSON_PATH
                    );
                    println!("[nomos play] {msg}");
                    self.set_toast(msg);
                    self.selected = Some(SelectedEntityInfo { ir_node_id, anchor });
                }
                Err(err) => {
                    self.set_toast(format!("ANCHOR WRITE ERR: {err}"));
                }
            }
        } else {
            self.selected = None;
            self.set_toast("RAYCAST MISS - CLICK DIRECTLY ON A 3D ENTITY");
        }
    }

    fn capture_som_bundle(&mut self) {
        let Some(surface) = &mut self.surface else {
            return;
        };
        let Ok((_, cam_view)) = self.camera.resolve(
            self.physics.last_kcc.position,
            self.crouched,
            &self.physics.camera_physics,
        ) else {
            return;
        };
        let snap = build_play_snapshot(
            &self.lockfile,
            cam_view,
            640,
            360,
            self.roof_cutaway,
            self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
            self.camera.mode,
            self.physics.last_kcc.position,
            self.avatar_yaw_micro_rad,
            self.crouched,
        );
        match surface.render_offscreen_with_hud(&self.shaders, &snap, None) {
            Ok(frame) => match inspect_scene(
                &self.lockfile,
                self.tick,
                Path::new(SOM_CAPTURE_DIR),
                640,
                360,
                Some(&frame),
            ) {
                Ok(bundle) => {
                    let msg = format!("3D-SOM SAVED -> {}", bundle.som_4in1_composite_image_path);
                    println!("[nomos play] {msg}");
                    self.set_toast(msg);
                }
                Err(err) => self.set_toast(format!("3D-SOM ERR: {err}")),
            },
            Err(err) => self.set_toast(format!("3D-SOM RENDER ERR: {err}")),
        }
    }

    fn capture_screenshot_png(&mut self) {
        let sprinting = self.is_sprinting();
        let Some((w, h, backend_name)) = self
            .surface
            .as_ref()
            .map(|s| (s.size().0, s.size().1, s.backend_name().to_owned()))
        else {
            return;
        };
        let Ok((rig, cam_view)) = self.camera.resolve(
            self.physics.last_kcc.position,
            self.crouched,
            &self.physics.camera_physics,
        ) else {
            return;
        };
        let hud = render_play_hud(&HudState {
            scene_id: &self.lockfile.scene_id,
            tick: self.tick,
            fps: self.fps_smoothed,
            camera_mode: self.camera.mode,
            spring_arm_occluded: rig.occluded,
            kcc_pos: self.physics.last_kcc.position,
            ground_state: self.physics.last_kcc.ground_state,
            crouched: self.crouched,
            sprinting,
            roof_cutaway: self.roof_cutaway,
            rt_enabled: self.rt_enabled,
            paused: self.paused,
            selected: self.selected.as_ref(),
            cursor_norm: (
                (self.cursor_px.0 as f32) / (w.max(1) as f32),
                (self.cursor_px.1 as f32) / (h.max(1) as f32),
            ),
            entity_count: self.lockfile.entities.len(),
            collider_count: self.physics.static_collider_count,
            backend_label: &backend_name,
            toast: self.toast_text.as_deref(),
        });
        let path = Path::new(SCREENSHOT_OUT_DIR)
            .join(format!("nomos_play_tick_{:06}.png", self.tick.0));

        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        if self.rt_enabled {
            match self.render_hw_rt_frame(cam_view, w, h) {
                Ok(rt_frame) => {
                    let Some(surface) = &mut self.surface else {
                        return;
                    };
                    match surface
                        .composite_rgba8_with_hud_offscreen(
                            &rt_frame.rgba8,
                            rt_frame.width,
                            rt_frame.height,
                            Some((&hud.pixels, hud.width, hud.height)),
                        )
                        .and_then(|frame| frame.write_png(&path))
                    {
                        Ok(()) => {
                            let msg = format!("RT SCREENSHOT SAVED -> {}", path.display());
                            println!("[nomos play] {msg}");
                            self.set_toast(msg);
                        }
                        Err(err) => self.set_toast(format!("SCREENSHOT ERR: {err}")),
                    }
                }
                Err(err) => self.set_toast(format!("RT SCREENSHOT ERR: {err}")),
            }
            return;
        }

        let snap = build_play_snapshot(
            &self.lockfile,
            cam_view,
            w,
            h,
            self.roof_cutaway,
            self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
            self.camera.mode,
            self.physics.last_kcc.position,
            self.avatar_yaw_micro_rad,
            self.crouched,
        );
        let Some(surface) = &mut self.surface else {
            return;
        };
        match surface
            .render_offscreen_with_hud(
                &self.shaders,
                &snap,
                Some((&hud.pixels, hud.width, hud.height)),
            )
            .and_then(|frame| frame.write_png(&path))
        {
            Ok(()) => {
                let msg = format!("SCREENSHOT SAVED -> {}", path.display());
                println!("[nomos play] {msg}");
                self.set_toast(msg);
            }
            Err(err) => self.set_toast(format!("SCREENSHOT ERR: {err}")),
        }
    }

    fn drive_smoke_frame(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let step = self.smoke_step;
        self.smoke_step = self.smoke_step.saturating_add(1);

        // Phase 1 (steps 0..16): Real Jolt KCC sprint forward + right in Tactical mode.
        if step < 16 {
            self.camera.mode = CameraMode::Tactical;
            self.smoke_rigs_visited |= 0b0001;
            self.keys_held.clear();
            self.keys_held.insert(KeyCode::KeyW);
            self.keys_held.insert(KeyCode::ShiftLeft);
            self.step_simulation_tick()?;
        } else if step < 24 {
            // Phase 2 (steps 16..24): Switch to Over-The-Shoulder rig (Jolt spring-arm) + Crouch!
            let (cur_rig, _) = self.camera.resolve(
                self.physics.last_kcc.position,
                self.crouched,
                &self.physics.camera_physics,
            )?;
            self.camera.switch_mode(CameraMode::OverTheShoulder, &cur_rig);
            self.smoke_rigs_visited |= 0b0010;
            self.crouched = true;
            self.keys_held.clear();
            self.keys_held.insert(KeyCode::KeyW);
            self.step_simulation_tick()?;
        } else if step == 24 {
            // Phase 3a: Briefly verify First-Person rig (`5cm` near-plane).
            let (cur_rig, _) = self.camera.resolve(
                self.physics.last_kcc.position,
                self.crouched,
                &self.physics.camera_physics,
            )?;
            self.camera.switch_mode(CameraMode::FirstPerson, &cur_rig);
            self.smoke_rigs_visited |= 0b0100;
            self.keys_held.clear();
            self.step_simulation_tick()?;
        } else if step == 25 {
            // Phase 3b: Briefly verify Free-Flight 6-DoF rig.
            let (cur_rig, _) = self.camera.resolve(
                self.physics.last_kcc.position,
                self.crouched,
                &self.physics.camera_physics,
            )?;
            self.camera.switch_mode(CameraMode::FreeFlight, &cur_rig);
            self.smoke_rigs_visited |= 0b1000;
            self.keys_held.clear();
            self.keys_held.insert(KeyCode::KeyW);
            self.step_simulation_tick()?;
        } else if step == 26 {
            // Phase 4: Return to Tactical overview, toggle Roof Cutaway ON, Spacebar Pause,
            // and run real raycast_select_entity + write director_anchor.json!
            self.keys_held.clear();
            self.crouched = false;
            self.camera.mode = CameraMode::Tactical;
            self.roof_cutaway = true;
            self.paused = true;

            let (_, cam_view) = self.camera.resolve(
                self.physics.last_kcc.position,
                self.crouched,
                &self.physics.camera_physics,
            )?;
            let (cap_w, cap_h) = (self.opts.width, self.opts.height);
            let (selected, cursor_norm) = select_best_visible_entity_for_smoke(
                &self.lockfile,
                cam_view,
                cap_w,
                cap_h,
                self.roof_cutaway,
                self.tick,
            )
            .ok_or_else(|| "smoke raycast_select_entity failed to hit any visible entity".to_owned())?;

            let anchor_path = Path::new(DIRECTOR_ANCHOR_JSON_PATH);
            write_director_anchor_json(
                anchor_path,
                &self.lockfile.scene_id,
                &selected.ir_node_id,
                &selected.anchor,
            )?;
            self.cursor_px = (
                f64::from(cursor_norm.0) * f64::from(cap_w),
                f64::from(cursor_norm.1) * f64::from(cap_h),
            );
            self.set_toast(format!(
                "SMOKE PASS: KCC+4RIGS+CUTAWAY+ANCHOR [#{}] {}",
                selected.anchor.selected_som_badge_id, selected.ir_node_id
            ));
            self.selected = Some(selected);
        }

        // Present live frame to the real Metal window swapchain on EVERY smoke step!
        self.render_live_frame()?;

        if step >= 27 && !self.smoke_done {
            self.smoke_done = true;
            let (cap_w, cap_h) = (self.opts.width, self.opts.height);
            let (rig, cam_view) = self.camera.resolve(
                self.physics.last_kcc.position,
                self.crouched,
                &self.physics.camera_physics,
            )?;
            let snap = build_play_snapshot(
                &self.lockfile,
                cam_view,
                cap_w,
                cap_h,
                self.roof_cutaway,
                self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
                self.camera.mode,
                self.physics.last_kcc.position,
                self.avatar_yaw_micro_rad,
                self.crouched,
            );
            let surface = self
                .surface
                .as_mut()
                .ok_or_else(|| "window surface missing at smoke capture".to_owned())?;
            let hud = render_play_hud(&HudState {
                scene_id: &self.lockfile.scene_id,
                tick: self.tick,
                fps: self.fps_smoothed,
                camera_mode: self.camera.mode,
                spring_arm_occluded: rig.occluded,
                kcc_pos: self.physics.last_kcc.position,
                ground_state: self.physics.last_kcc.ground_state,
                crouched: self.crouched,
                sprinting: false,
                roof_cutaway: self.roof_cutaway,
                rt_enabled: self.rt_enabled,
                paused: self.paused,
                selected: self.selected.as_ref(),
                cursor_norm: (
                    (self.cursor_px.0 as f32) / (cap_w.max(1) as f32),
                    (self.cursor_px.1 as f32) / (cap_h.max(1) as f32),
                ),
                entity_count: self.lockfile.entities.len(),
                collider_count: self.physics.static_collider_count,
                backend_label: surface.backend_name(),
                toast: self.toast_text.as_deref(),
            });

            let frame = surface
                .render_offscreen_with_hud(
                    &self.shaders,
                    &snap,
                    Some((&hud.pixels, hud.width, hud.height)),
                )
                .map_err(|e| format!("smoke offscreen render: {e}"))?;
            let out_png = self.opts.capture_dir.join("nomos_play_smoke.png");
            frame
                .write_png(&out_png)
                .map_err(|e| format!("write {}: {e}", out_png.display()))?;

            // Hard smoke assertions
            let moved_um = self
                .physics
                .last_kcc
                .position
                .manhattan_distance_um(self.physics.spawn_pos);
            if moved_um < 100_000 {
                return Err(format!(
                    "expected KCC movement >= 100,000 um, got {moved_um} um"
                ));
            }
            if self.smoke_rigs_visited != 0b1111 {
                return Err(format!(
                    "expected all 4 camera rigs visited (0b1111), got {:#06b}",
                    self.smoke_rigs_visited
                ));
            }
            if !self.roof_cutaway {
                return Err("expected roof_cutaway active in smoke capture".to_owned());
            }
            let sel = self
                .selected
                .as_ref()
                .ok_or_else(|| "missing selected entity anchor in smoke capture".to_owned())?;
            if sel.anchor.selected_som_badge_id == 0 {
                return Err("selected_som_badge_id must be > 0".to_owned());
            }
            if frame.non_background_pixels <= 10_000 {
                return Err(format!(
                    "smoke frame appears blank: non_background_pixels={}",
                    frame.non_background_pixels
                ));
            }
            let png_bytes = fs::metadata(&out_png)
                .map_err(|e| format!("stat {}: {e}", out_png.display()))?
                .len();
            let json_text = fs::read_to_string(DIRECTOR_ANCHOR_JSON_PATH)
                .map_err(|e| format!("read {DIRECTOR_ANCHOR_JSON_PATH}: {e}"))?;
            if !json_text.contains("\"selected_som_badge_id\"") || !json_text.contains(&sel.ir_node_id) {
                return Err("director_anchor.json failed structural verification".to_owned());
            }

            println!("================================================================");
            println!(" Nomos Play — Native macOS Metal Interactive Smoke Verification");
            println!("================================================================");
            println!(
                "  GPU Surface     : {} ({})",
                surface.adapter_name(),
                surface.backend_name()
            );
            println!("  Scene           : {}", self.lockfile.scene_id);
            println!("  Capture Size    : {}x{}", frame.width, frame.height);
            println!(
                "  KCC Movement    : {:.2} m ({:?}, colliders={})",
                moved_um as f64 / 1e6,
                self.physics.last_kcc.ground_state,
                self.physics.static_collider_count
            );
            println!(
                "  Camera Rigs     : 4/4 tested (Tactical, OTS Spring-Arm, FPS 5cm, Free-Flight)"
            );
            println!(
                "  Roof Cutaway    : ON (mask={:#04b})",
                GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
            );
            println!(
                "  Director Anchor : [#{}] {} @ ({:.2}, {:.2}, {:.2})m",
                sel.anchor.selected_som_badge_id,
                sel.ir_node_id,
                sel.anchor.hit_world_pos.0.x as f64 / 1e6,
                sel.anchor.hit_world_pos.0.y as f64 / 1e6,
                sel.anchor.hit_world_pos.0.z as f64 / 1e6
            );
            println!(
                "  Frame Pixels    : {} non-bg px | blake3={}..",
                frame.non_background_pixels,
                &frame.pixel_blake3[..16]
            );
            println!("  Smoke PNG       : {} ({} B)", out_png.display(), png_bytes);
            println!(
                "  Anchor JSON     : {} ({} B)",
                DIRECTOR_ANCHOR_JSON_PATH,
                json_text.len()
            );
            println!("----------------------------------------------------------------");
            println!("  VERDICT: NOMOS PLAY NATIVE METAL WINDOW SMOKE PASSED.");
            event_loop.exit();
        }
        Ok(())
    }

    fn render_live_frame(&mut self) -> Result<(), String> {
        let sprinting = self.is_sprinting();
        let Some((w, h, backend_name)) = self
            .surface
            .as_ref()
            .map(|s| (s.size().0, s.size().1, s.backend_name().to_owned()))
        else {
            return Ok(());
        };
        let (rig, cam_view) = self.camera.resolve(
            self.physics.last_kcc.position,
            self.crouched,
            &self.physics.camera_physics,
        )?;
        let hud = render_play_hud(&HudState {
            scene_id: &self.lockfile.scene_id,
            tick: self.tick,
            fps: self.fps_smoothed,
            camera_mode: self.camera.mode,
            spring_arm_occluded: rig.occluded,
            kcc_pos: self.physics.last_kcc.position,
            ground_state: self.physics.last_kcc.ground_state,
            crouched: self.crouched,
            sprinting,
            roof_cutaway: self.roof_cutaway,
            rt_enabled: self.rt_enabled,
            paused: self.paused,
            selected: self.selected.as_ref(),
            cursor_norm: (
                (self.cursor_px.0 as f32) / (w.max(1) as f32),
                (self.cursor_px.1 as f32) / (h.max(1) as f32),
            ),
            entity_count: self.lockfile.entities.len(),
            collider_count: self.physics.static_collider_count,
            backend_label: &backend_name,
            toast: self.toast_text.as_deref(),
        });

        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        if self.rt_enabled {
            let rt_frame = self.render_hw_rt_frame(cam_view, w, h)?;
            let Some(surface) = &mut self.surface else {
                return Ok(());
            };
            surface
                .present_rgba8_with_hud(
                    &rt_frame.rgba8,
                    rt_frame.width,
                    rt_frame.height,
                    Some((&hud.pixels, hud.width, hud.height)),
                )
                .map_err(|e| format!("present_rgba8_with_hud: {e}"))?;
            return Ok(());
        }

        let snap = build_play_snapshot(
            &self.lockfile,
            cam_view,
            w,
            h,
            self.roof_cutaway,
            self.selected.as_ref().map(|s| s.ir_node_id.as_str()),
            self.camera.mode,
            self.physics.last_kcc.position,
            self.avatar_yaw_micro_rad,
            self.crouched,
        );
        let Some(surface) = &mut self.surface else {
            return Ok(());
        };
        surface
            .render_and_present(
                &self.shaders,
                &snap,
                Some((&hud.pixels, hud.width, hud.height)),
            )
            .map_err(|e| format!("render_and_present: {e}"))?;
        Ok(())
    }
}

impl ApplicationHandler for PlayApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        let title = format!(
            "Nomos Engine v2.0 — Universal Sandbox (`nomos play`: {})",
            self.lockfile.scene_id
        );
        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_inner_size(LogicalSize::new(self.opts.width, self.opts.height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                self.exit_error = Some(format!("create_window failed: {err}"));
                event_loop.exit();
                return;
            }
        };
        let phys = window.inner_size();
        let surf_w = phys.width.max(1);
        let surf_h = phys.height.max(1);
        match WindowSurfaceBackend::new_for_surface(Arc::clone(&window), surf_w, surf_h) {
            Ok(surface) => {
                if !self.opts.smoke_window {
                    println!(
                        "[nomos play] Opened native {} surface on '{}' ({}x{} physical px)",
                        surface.backend_name(),
                        surface.adapter_name(),
                        surf_w,
                        surf_h
                    );
                }
                self.surface = Some(surface);
                window.request_redraw();
                self.window = Some(window);
            }
            Err(err) => {
                self.exit_error = Some(format!("WindowSurfaceBackend::new_for_surface failed: {err}"));
                event_loop.exit();
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(surface) = &mut self.surface {
                    surface.resize(size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.right_mouse_down {
                    if let Some((lx, ly)) = self.last_drag_px {
                        let dx = position.x - lx;
                        let dy = position.y - ly;
                        let yaw_d = DetMath::round_f64(-dx * ORBIT_MOUSE_SENS_URAD_PER_PX) as i32;
                        let pitch_d = DetMath::round_f64(dy * ORBIT_MOUSE_SENS_URAD_PER_PX) as i32;
                        self.camera.orbit(yaw_d, pitch_d);
                    }
                    self.last_drag_px = Some((position.x, position.y));
                }
                self.cursor_px = (position.x, position.y);
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Right => {
                    self.right_mouse_down = state == ElementState::Pressed;
                    self.last_drag_px = self.right_mouse_down.then_some(self.cursor_px);
                }
                MouseButton::Left if state == ElementState::Pressed => {
                    self.handle_left_click_raycast();
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 24.0,
                };
                self.camera.zoom(lines);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if state == ElementState::Pressed {
                    self.keys_held.insert(code);
                    if !repeat {
                        match code {
                            KeyCode::Escape => event_loop.exit(),
                            KeyCode::Digit1 => {
                                if let Ok((rig, _)) = self.camera.resolve(
                                    self.physics.last_kcc.position,
                                    self.crouched,
                                    &self.physics.camera_physics,
                                ) {
                                    self.camera.switch_mode(CameraMode::Tactical, &rig);
                                    self.mark_rt_history_reset();
                                }
                            }
                            KeyCode::Digit2 => {
                                if let Ok((rig, _)) = self.camera.resolve(
                                    self.physics.last_kcc.position,
                                    self.crouched,
                                    &self.physics.camera_physics,
                                ) {
                                    self.camera.switch_mode(CameraMode::OverTheShoulder, &rig);
                                    self.mark_rt_history_reset();
                                }
                            }
                            KeyCode::Digit3 => {
                                if let Ok((rig, _)) = self.camera.resolve(
                                    self.physics.last_kcc.position,
                                    self.crouched,
                                    &self.physics.camera_physics,
                                ) {
                                    self.camera.switch_mode(CameraMode::FirstPerson, &rig);
                                    self.mark_rt_history_reset();
                                }
                            }
                            KeyCode::Digit4 => {
                                if let Ok((rig, _)) = self.camera.resolve(
                                    self.physics.last_kcc.position,
                                    self.crouched,
                                    &self.physics.camera_physics,
                                ) {
                                    self.camera.switch_mode(CameraMode::FreeFlight, &rig);
                                    self.mark_rt_history_reset();
                                }
                            }
                            KeyCode::KeyC => {
                                self.crouched = !self.crouched;
                            }
                            KeyCode::KeyR => {
                                self.roof_cutaway = !self.roof_cutaway;
                                self.mark_rt_history_reset();
                            }
                            KeyCode::KeyT => {
                                self.toggle_rt_mode();
                            }
                            KeyCode::Space => {
                                self.paused = !self.paused;
                                if !self.paused {
                                    self.set_toast("RESUMED LIVE SIMULATION");
                                }
                            }
                            KeyCode::KeyI => {
                                self.capture_som_bundle();
                            }
                            KeyCode::F12 => {
                                self.capture_screenshot_png();
                            }
                            KeyCode::Equal => self.camera.zoom(1.5),
                            KeyCode::Minus => self.camera.zoom(-1.5),
                            _ => {}
                        }
                    }
                } else {
                    self.keys_held.remove(&code);
                }
            }
            WindowEvent::RedrawRequested => {
                // Host wall-clock frame delta strictly for FPS display & fixed-step accumulator.
                #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
                let dt_s = {
                    let now = std::time::Instant::now();
                    let dt = self
                        .last_frame_instant
                        .map_or(FIXED_DT_S, |prev| now.duration_since(prev).as_secs_f32())
                        .clamp(0.0005, 0.1);
                    self.last_frame_instant = Some(now);
                    dt
                };
                let inst_fps = (1.0_f32 / dt_s).clamp(1.0, 480.0);
                self.fps_smoothed = DetMath::lerp_f32(self.fps_smoothed, inst_fps, 0.12);

                if self.opts.smoke_window {
                    if let Err(err) = self.drive_smoke_frame(event_loop) {
                        self.exit_error = Some(err);
                        event_loop.exit();
                    }
                } else {
                    self.poll_hot_reload();
                    self.sim_accum_s += dt_s;
                    let mut steps = 0;
                    while self.sim_accum_s >= FIXED_DT_S && steps < 4 {
                        if let Err(err) = self.step_simulation_tick() {
                            self.exit_error = Some(err);
                            event_loop.exit();
                            return;
                        }
                        self.sim_accum_s -= FIXED_DT_S;
                        steps += 1;
                    }
                    if let Err(err) = self.render_live_frame() {
                        self.exit_error = Some(err);
                        event_loop.exit();
                    }
                }
            }
            _ => {}
        }
    }
}

/// Entry point for the `nomos play` subcommand.
pub fn run_play(args: &[String]) -> ExitCode {
    let opts = match parse_play_args(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("[nomos play] {err}");
            return ExitCode::from(2);
        }
    };

    let mut app = match PlayApp::new(opts) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("[nomos play] Startup failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(err) => {
            eprintln!("[nomos play] EventLoop init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = event_loop.run_app(&mut app) {
        eprintln!("[nomos play] EventLoop error: {err}");
        return ExitCode::FAILURE;
    }

    if let Some(err) = app.exit_error {
        eprintln!("[nomos play] FAILED: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use nomos_ecs::EntityId;

    use super::*;

    fn workspace_scene_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../cartridges/tactical_stealth/scenes/m01_qinghe_relay")
    }

    #[test]
    fn parse_play_args_validates_defaults_and_flags() {
        let def = parse_play_args(&[]).expect("default args");
        assert_eq!(def.scene_dir, Path::new(DEFAULT_PLAY_SCENE_DIR));
        assert_eq!((def.width, def.height), (1280, 720));
        assert!(!def.rt_enabled);
        assert!(!def.smoke_window);
        assert_eq!(def.capture_dir, Path::new(DEFAULT_PLAY_CAPTURE_DIR));

        let custom = parse_play_args(&[
            "--scene".to_owned(),
            "scenes/custom".to_owned(),
            "--size".to_owned(),
            "960x540".to_owned(),
            "--rt".to_owned(),
            "--smoke-window".to_owned(),
            "--capture-dir".to_owned(),
            "target/custom_cap".to_owned(),
        ])
        .expect("custom args");
        assert_eq!(custom.scene_dir, Path::new("scenes/custom"));
        assert_eq!((custom.width, custom.height), (960, 540));
        assert!(custom.rt_enabled);
        assert!(custom.smoke_window);
        assert_eq!(custom.capture_dir, Path::new("target/custom_cap"));

        assert!(parse_play_args(&["--bogus".to_owned()]).is_err());
        assert!(parse_play_args(&["--size".to_owned(), "bad".to_owned()]).is_err());
    }

    #[test]
    fn build_play_cutaway_roofs_extracts_cutaway_layers_and_sliced_upper_volumes() {
        let lockfile = resolve_scene_directory(&workspace_scene_dir()).expect("resolve scene");
        let cam_origin = WorldPos::from_meters_i64(18, 14, 14).expect("cam origin");
        let roofs = build_play_cutaway_roofs(&lockfile, cam_origin);
        // Qinghe M01 has cutaway_layer=1 gatehouse + tall watchtower/wall sliced above 2.6m.
        assert!(
            roofs.len() >= 3,
            "expected >= 3 hardware BVH cutaway roofs, got {}",
            roofs.len()
        );
        for roof in &roofs {
            assert_eq!(
                roof.visibility_mask,
                GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK
            );
        }
    }

    #[test]
    fn kcc_scene_collider_setup_and_grounded_movement() {
        let lockfile = resolve_scene_directory(&workspace_scene_dir()).expect("resolve scene");
        let mut phys = SandboxPhysics::from_lockfile(&lockfile, None).expect("build physics");
        // Floor + 5 box entities in Qinghe M01 (gatehouse, watchtower, wall, 2 crates)
        assert!(phys.static_collider_count >= 6);
        assert_eq!(phys.last_kcc.ground_state, KccGroundState::Grounded);

        let start = phys.last_kcc.position;
        for _ in 0..30 {
            phys.step_velocity([0.0, 0.0, -4.5], FIXED_DT_S)
                .expect("step forward");
        }
        assert_eq!(phys.last_kcc.ground_state, KccGroundState::Grounded);
        let moved_z = start.0.z - phys.last_kcc.position.0.z;
        assert!(
            moved_z > 1_500_000,
            "expected KCC to advance >1.5m north (-Z), moved {} um",
            moved_z
        );
    }

    #[test]
    fn all_four_camera_rigs_evaluate_cleanly_with_physics() {
        let lockfile = resolve_scene_directory(&workspace_scene_dir()).expect("resolve scene");
        let phys = SandboxPhysics::from_lockfile(&lockfile, None).expect("build physics");
        let mut cam = SandboxCamera::new_for_origin(phys.spawn_pos);

        let (tac_rig, tac_view) = cam
            .resolve(phys.last_kcc.position, false, &phys.camera_physics)
            .expect("tactical rig");
        assert!(tac_view.origin.0.y > phys.last_kcc.position.0.y + 5_000_000);

        cam.switch_mode(CameraMode::OverTheShoulder, &tac_rig);
        let (ots_rig, ots_view) = cam
            .resolve(phys.last_kcc.position, false, &phys.camera_physics)
            .expect("ots rig");
        assert!(ots_view.z_near <= 0.11);

        cam.switch_mode(CameraMode::FirstPerson, &ots_rig);
        let (fps_rig, fps_view) = cam
            .resolve(phys.last_kcc.position, true, &phys.camera_physics)
            .expect("fps rig");
        assert!((fps_view.z_near - 0.05).abs() < 1e-5);
        assert_eq!(
            fps_rig.state.resolved_eye.0.y,
            phys.last_kcc.position.0.y + 980_000
        );

        cam.switch_mode(CameraMode::FreeFlight, &fps_rig);
        let before_free = cam.free_input.pivot;
        step_free_director(&mut cam.free_input, [0.0, 1.0, 6.0], 0, 0, 0.25).expect("step free");
        let (_, free_view) = cam
            .resolve(phys.last_kcc.position, false, &phys.camera_physics)
            .expect("free rig");
        assert_ne!(free_view.origin, before_free);
    }

    #[test]
    fn hud_canvas_draws_transparent_viewport_and_golden_pause_banner() {
        let base_state = HudState {
            scene_id: "unit_test_scene",
            tick: Tick(42),
            fps: 60.0,
            camera_mode: CameraMode::Tactical,
            spring_arm_occluded: false,
            kcc_pos: WorldPos::from_meters_i64(2, 0, -5).expect("pos"),
            ground_state: KccGroundState::Grounded,
            crouched: false,
            sprinting: true,
            roof_cutaway: true,
            rt_enabled: false,
            paused: false,
            selected: None,
            cursor_norm: (0.5, 0.5),
            entity_count: 9,
            collider_count: 6,
            backend_label: "Metal",
            toast: None,
        };
        let live_hud = render_play_hud(&base_state);
        let rt_hud = render_play_hud(&HudState {
            rt_enabled: true,
            ..base_state
        });
        assert_ne!(live_hud.blake3_hex(), rt_hud.blake3_hex());
        assert_eq!((live_hud.width, live_hud.height), (640, 360));
        // Center viewport pixel must remain transparent so 3D scene renders cleanly.
        let center_idx = ((180 * 640 + 320) * 4) as usize;
        assert_eq!(live_hud.pixels[center_idx + 3], 0);
        // Top bar pixel must be semi-transparent non-zero alpha.
        let top_idx = ((10 * 640 + 20) * 4) as usize;
        assert!(live_hud.pixels[top_idx + 3] > 150);

        let anchor = SelectedEntityInfo {
            ir_node_id: "watchtower_east".to_owned(),
            anchor: DirectorSpatialAnchor {
                paused_at_tick: Tick(42),
                selected_som_badge_id: 2,
                selected_entity: EntityId::new(1, 1),
                hit_world_pos: WorldPos::from_meters_i64(10, 3, -12).expect("hit"),
                director_note: "test note \"quoted\"".to_owned(),
            },
        };
        let paused_hud = render_play_hud(&HudState {
            paused: true,
            selected: Some(&anchor),
            ..base_state
        });
        assert_ne!(live_hud.blake3_hex(), paused_hud.blake3_hex());
        // Banner pixel at (100, 44) must be opaque/semi-opaque when paused.
        let banner_idx = ((44 * 640 + 100) * 4) as usize;
        assert!(paused_hud.pixels[banner_idx + 3] > 200);

        // Verify director_anchor.json serializer escapes quotes & includes all keys.
        let json = format_director_anchor_json("unit_test_scene", &anchor.ir_node_id, &anchor.anchor);
        assert!(json.contains("\"selected_som_badge_id\": 2,"));
        assert!(json.contains("\"ir_node_id\": \"watchtower_east\","));
        assert!(json.contains("test note \\\"quoted\\\""));
    }
}
