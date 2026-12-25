//! Cross-Perspective Cartridge Showcase (`--cartridge fps`):
//! - Sub-mode A: 10 cm Close-Up Articulated M16 Carbine Inspection at `5,000 km` LWC
//!   (`CellId(78125, 0, -78125)`), driven by real `cartridge_fps_showcase::FpsWeaponInspectionRig`.
//! - Sub-mode B: Quadruped Warhorse Gallop at `1,000 km` LWC (`CellId(15625, 0, -15625)`),
//!   driven by real `cartridge_fps_showcase::warhorse` (`MotionMatchingDatabase`, `JoltKccWorld`,
//!   `OverTheShoulder` camera rig, and Presentation-domain `SpringBoneChain` mane/tail).

use cartridge_fps_showcase::warhorse::{
    build_warhorse_anim_graph_and_db, load_and_validate_song_warhorse, WarhorseGait,
    WarhorsePresentationRig, WarhorsePresentationSnapshot, WarhorsePresentationTuning,
    WarhorseSimState, WARHORSE_DT_60HZ, WARHORSE_LWC_CELL,
};
use cartridge_fps_showcase::weapon_inspect::{
    FpsWeaponInspectionRig, WeaponInspectFrame, CHARGING_HANDLE_MAX_TRAVEL_UM,
};
use glam::{I64Vec3, Mat4, Vec3};
use nomos_anim::{
    extract_root_motion_step, AnimGraphDocument, MotionMatchingDatabase, TrajectoryQueryPoint,
};
use nomos_character::{
    resolve_camera_rig, CameraPerspectiveMode, CameraRigInput, JoltKccWorld, KccConfig,
    KccGroundState, KccHandle,
};
use nomos_core::{
    math::DetMath, Tick, WorldPos, MICROMETERS_PER_CENTIMETER, MICROMETERS_PER_METER,
};
use nomos_ecs::{EntityId, SimTransform, SimWorld};
use nomos_rhi::{DrawUniforms, SceneCameraView, SceneDrawItem, SceneRenderSnapshot};
use nomos_world_ir::normalize_yaw_micro_rad;

use crate::camera::{det_rotation_yxz_f32, offset_along_dir_m};
use crate::hud::{FpsRifleHudInfo, FpsWarhorseHudInfo, HudState};

/// Active sub-mode inside `--cartridge fps` (switched live via `Tab`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpsSubMode {
    CarbineInspect5000Km,
    WarhorseGallop1000Km,
}

/// Interactive 10 cm close-up M16 carbine inspection at `5,000 km` LWC.
pub struct CarbineInspectState {
    pub rig: FpsWeaponInspectionRig,
    pub last_frame: WeaponInspectFrame,
    pub charging_travel_um: i64,
    pub target_charging_um: i64,
    pub mag_tilted: bool,
    pub orbit_yaw_micro_rad: i32,
    pub orbit_pitch_micro_rad: i32,
    pub inspect_distance_um: i64,
    pub auto_sway: bool,
    sway_step: u64,
}

impl CarbineInspectState {
    pub fn new() -> Self {
        let mut rig = FpsWeaponInspectionRig::new_at_5000km()
            .expect("initialize 5,000 km M16 carbine inspection rig");
        let last_frame = rig
            .step_inspection(0, 0, 0, 0, 0, 0)
            .expect("initial carbine inspection tick");
        Self {
            rig,
            last_frame,
            charging_travel_um: 0,
            target_charging_um: 0,
            mag_tilted: false,
            // Three-quarter close-up view revealing pulled charging handle, optic, ejection port,
            // handguard, barrel, and magazine cleanly within 10..25 cm LWC precision!
            orbit_yaw_micro_rad: 820_000,   // ~+47 deg three-quarter rear-side close-up
            orbit_pitch_micro_rad: 310_000, // ~+17.8 deg elevated inspection angle
            inspect_distance_um: 250_000,   // 25 cm (zoomable 10..38 cm)
            auto_sway: false,
            sway_step: 0,
        }
    }

    pub fn pull_charging_handle(&mut self) {
        self.target_charging_um = CHARGING_HANDLE_MAX_TRAVEL_UM;
    }

    pub fn release_charging_handle(&mut self) {
        self.target_charging_um = 0;
    }

    pub fn set_charging_handle_immediate(&mut self, travel_um: i64) {
        let clamped = travel_um.clamp(0, CHARGING_HANDLE_MAX_TRAVEL_UM);
        self.charging_travel_um = clamped;
        self.target_charging_um = clamped;
        self.step_tick();
    }

    pub fn toggle_magazine_tilt(&mut self) {
        self.mag_tilted = !self.mag_tilted;
    }

    pub fn toggle_auto_sway(&mut self) {
        self.auto_sway = !self.auto_sway;
    }

    pub fn orbit(&mut self, dyaw_micro_rad: i32, dpitch_micro_rad: i32) {
        self.orbit_yaw_micro_rad = normalize_yaw_micro_rad(
            i64::from(self.orbit_yaw_micro_rad) + i64::from(dyaw_micro_rad),
        );
        self.orbit_pitch_micro_rad = self
            .orbit_pitch_micro_rad
            .saturating_add(dpitch_micro_rad)
            .clamp(-850_000, 950_000);
    }

    pub fn zoom(&mut self, steps: f32) {
        let delta = DetMath::round_f64(f64::from(steps) * 20_000.0) as i64;
        self.inspect_distance_um = self
            .inspect_distance_um
            .saturating_sub(delta)
            .clamp(100_000, 380_000);
    }

    /// Advances one deterministic 5,000 km inspection tick via `FpsWeaponInspectionRig`.
    pub fn step_tick(&mut self) {
        let diff = self.target_charging_um - self.charging_travel_um;
        let step_max = 13_000_i64;
        if diff.abs() <= step_max {
            self.charging_travel_um = self.target_charging_um;
        } else {
            self.charging_travel_um += if diff > 0 { step_max } else { -step_max };
        }

        self.sway_step = self.sway_step.wrapping_add(1);
        let (yaw_off, pitch_off) = if self.auto_sway {
            let phase = (self.sway_step as f64) * 0.08;
            let (s, c) = DetMath::sin_cos_f64(phase);
            (
                DetMath::round_f64(s * 95_000.0) as i32,
                DetMath::round_f64((c - 1.0) * 45_000.0) as i32,
            )
        } else {
            (0, 0)
        };

        let mag_permille = if self.mag_tilted { 850_u16 } else { 0_u16 };
        let phase_tag = if self.charging_travel_um > 0 { 1 } else { 0 };
        if let Ok(frame) = self.rig.step_inspection(
            yaw_off,
            pitch_off,
            self.charging_travel_um,
            mag_permille,
            if self.charging_travel_um > 0 { 45_000 } else { 0 },
            phase_tag,
        ) {
            self.last_frame = frame;
        }
    }

    /// Builds the 10–25 cm close-up articulated M16 carbine snapshot strictly at `5,000 km` LWC.
    pub fn build_snapshot(&self, width: u32, height: u32) -> SceneRenderSnapshot {
        let carbine_pos = self.last_frame.carbine_world_pos;
        // Aim at upper receiver / charging handle / optic cluster (+X in world is local +Z rear).
        let target = carbine_pos.saturating_translate(I64Vec3::new(30_000, 18_000, 0));

        let yaw_rad = f64::from(self.orbit_yaw_micro_rad) * 1e-6_f64;
        let pitch_rad = f64::from(self.orbit_pitch_micro_rad) * 1e-6_f64;
        let (sy, cy) = DetMath::sin_cos_f64(yaw_rad);
        let (sp, cp) = DetMath::sin_cos_f64(pitch_rad);
        let dist = self.inspect_distance_um as f64;
        let eye_offset = I64Vec3::new(
            DetMath::round_f64(sy * cp * dist) as i64,
            DetMath::round_f64(sp * dist) as i64,
            DetMath::round_f64(cy * cp * dist) as i64,
        );
        let cam_origin = target.saturating_translate(eye_offset);
        let cam = SceneCameraView {
            origin: cam_origin,
            target,
            fov_y_rad: 0.96,
            z_near: 0.03,
            z_far: 30.0,
        };

        let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, width, height);

        // Authoritative camera-relative carbine root transform (ZERO absolute f32 casts!).
        let sim_tf = self
            .rig
            .sim_world()
            .get_component::<SimTransform>(self.rig.entities().1)
            .unwrap_or(SimTransform {
                position: carbine_pos,
                yaw_micro_rad: 1_570_796,
                pitch_micro_rad: 0,
            });
        let root_tf = carbine_pos.camera_relative_transform_f32(
            cam.origin,
            sim_tf.yaw_micro_rad,
            sim_tf.pitch_micro_rad,
        );

        let push_part = |s: &mut SceneRenderSnapshot,
                         local_pos: Vec3,
                         local_rot: Mat4,
                         scale: Vec3,
                         color: [f32; 4],
                         mr: [f32; 4]| {
            let model = root_tf
                * Mat4::from_translation(local_pos)
                * local_rot
                * Mat4::from_scale(scale);
            s.draws.push(SceneDrawItem {
                uniforms: DrawUniforms {
                    model: model.to_cols_array_2d(),
                    base_color: color,
                    metallic_roughness_mat_id: mr,
                },
            });
        };

        let id = Mat4::IDENTITY;
        let gunmetal = [0.22, 0.25, 0.29, 1.0];
        let charcoal = [0.14, 0.16, 0.19, 1.0];
        let steel = [0.68, 0.72, 0.78, 1.0];
        let brass = [1.15, 0.86, 0.34, 1.0];
        let fde_tan = [0.56, 0.48, 0.36, 1.0];
        let amber_latch = [1.45, 0.88, 0.20, 1.0];

        // 1. Upper & lower receivers (local -Z is muzzle forward, +Z is stock rear)
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.028, 0.015),
            id,
            Vec3::new(0.044, 0.048, 0.215),
            gunmetal,
            [0.85, 0.28, 0.0, 1.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.018, 0.025),
            id,
            Vec3::new(0.042, 0.044, 0.195),
            charcoal,
            [0.75, 0.36, 0.0, 1.0],
        );
        // Ejection port recess & brass bolt carrier exposed on both sides for crisp 360-deg inspection
        let pull_m = (self.last_frame.articulation.charging_travel_um as f32) * 1e-6_f32;
        for side_x in [-0.022_f32, 0.022_f32] {
            push_part(
                &mut snap,
                Vec3::new(side_x, 0.026, -0.015),
                id,
                Vec3::new(0.008, 0.022, 0.092),
                [0.04, 0.04, 0.05, 1.0],
                [0.2, 0.8, 0.0, 1.0],
            );
            push_part(
                &mut snap,
                Vec3::new(side_x * 0.92, 0.026, -0.015 + pull_m * 0.75),
                id,
                Vec3::new(0.012, 0.018, 0.084),
                if pull_m > 0.01 { brass } else { steel },
                [0.92, 0.20, 0.0, 2.0],
            );
        }

        // 2. Ventilated quad-rail handguard + Picatinny top rail ribs
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.024, -0.220),
            id,
            Vec3::new(0.048, 0.052, 0.250),
            fde_tan,
            [0.35, 0.55, 0.15, 3.0],
        );
        for i in 0..8 {
            let z = -0.325 + (i as f32) * 0.052;
            push_part(
                &mut snap,
                Vec3::new(0.0, 0.056, z),
                id,
                Vec3::new(0.024, 0.010, 0.026),
                steel,
                [0.88, 0.26, 0.0, 2.0],
            );
        }

        // 3. Fluted barrel + gas block + muzzle brake (out to -0.52 m)
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.024, -0.400),
            id,
            Vec3::new(0.022, 0.022, 0.220),
            steel,
            [0.92, 0.22, 0.0, 2.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.036, -0.365),
            id,
            Vec3::new(0.030, 0.044, 0.036),
            charcoal,
            [0.80, 0.32, 0.0, 1.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.024, -0.515),
            id,
            Vec3::new(0.030, 0.030, 0.052),
            gunmetal,
            [0.90, 0.24, 0.0, 2.0],
        );

        // 4. Tactical optic on optic_rail + glowing emerald holographic lens
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.088, 0.010),
            id,
            Vec3::new(0.046, 0.046, 0.120),
            charcoal,
            [0.72, 0.30, 0.0, 4.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.088, -0.052),
            id,
            Vec3::new(0.038, 0.038, 0.010),
            [0.14, 1.35, 0.95, 1.0],
            [0.10, 0.15, 0.0, 5.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.088, 0.072),
            id,
            Vec3::new(0.036, 0.036, 0.010),
            [0.18, 1.25, 0.72, 1.0],
            [0.10, 0.15, 0.0, 5.0],
        );

        // 5. Articulated Charging Handle stem + T-bar + latch (translates rearward 0..78 mm!)
        let latch_rad =
            (self.last_frame.articulation.latch_angle_millideg as f32) * 0.001 * (core::f32::consts::PI / 180.0);
        let handle_z = 0.125 + pull_m;
        // Exposed charging stem rod when pulled
        if pull_m > 0.002 {
            push_part(
                &mut snap,
                Vec3::new(0.0, 0.054, 0.115 + pull_m * 0.5),
                id,
                Vec3::new(0.016, 0.012, pull_m + 0.025),
                steel,
                [0.95, 0.18, 0.0, 2.0],
            );
        }
        // T-bar cross handle
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.056, handle_z),
            id,
            Vec3::new(0.072, 0.018, 0.022),
            amber_latch,
            [0.82, 0.22, 0.0, 6.0],
        );
        // Articulated left-side latch lever
        push_part(
            &mut snap,
            Vec3::new(-0.038, 0.056, handle_z + 0.008),
            det_rotation_yxz_f32(latch_rad, 0.0, 0.0),
            Vec3::new(0.026, 0.014, 0.014),
            [1.90, 1.25, 0.30, 1.0],
            [0.70, 0.25, 0.0, 6.0],
        );

        // 6. Articulated Magazine (tilts when `M` toggled!)
        let mag_tilt_rad =
            (self.last_frame.articulation.magazine_tilt_millideg as f32) * 0.001 * (core::f32::consts::PI / 180.0);
        let mag_rot = det_rotation_yxz_f32(0.0, 0.14 + mag_tilt_rad, 0.0);
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.105, -0.048),
            mag_rot,
            Vec3::new(0.028, 0.155, 0.064),
            fde_tan,
            [0.30, 0.60, 0.10, 3.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.184, -0.058),
            mag_rot,
            Vec3::new(0.034, 0.016, 0.072),
            charcoal,
            [0.60, 0.42, 0.0, 1.0],
        );

        // 7. Ergonomic pistol grip + trigger guard
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.095, 0.105),
            det_rotation_yxz_f32(0.0, -0.34, 0.0),
            Vec3::new(0.032, 0.115, 0.044),
            charcoal,
            [0.25, 0.72, 0.0, 1.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.055, 0.035),
            id,
            Vec3::new(0.014, 0.008, 0.062),
            gunmetal,
            [0.80, 0.35, 0.0, 1.0],
        );

        // 8. Buffer tube + tactical carbine buttstock
        push_part(
            &mut snap,
            Vec3::new(0.0, 0.022, 0.215),
            id,
            Vec3::new(0.032, 0.032, 0.185),
            gunmetal,
            [0.84, 0.30, 0.0, 1.0],
        );
        push_part(
            &mut snap,
            Vec3::new(0.0, -0.006, 0.285),
            id,
            Vec3::new(0.044, 0.120, 0.145),
            fde_tan,
            [0.25, 0.65, 0.12, 3.0],
        );

        // 9. LWC workbench surface & calibration frame strictly at 5,000 km (`-0.28 m` below carbine)
        snap.append_world_box(
            cam.origin,
            carbine_pos.saturating_translate(I64Vec3::new(0, -280_000, 0)),
            0,
            Vec3::new(1.8, 0.04, 1.2),
            Vec3::ZERO,
            [0.14, 0.18, 0.24, 1.0],
            [0.15, 0.85, 0.40, 0.0],
        );
        // Illuminated cyan LWC precision ruler bar along front edge of workbench
        snap.append_world_box(
            cam.origin,
            carbine_pos.saturating_translate(I64Vec3::new(0, -255_000, -180_000)),
            0,
            Vec3::new(0.90, 0.008, 0.018),
            Vec3::ZERO,
            [0.18, 1.10, 1.25, 1.0],
            [0.1, 0.3, 0.0, 8.0],
        );

        snap
    }
}

/// Interactive quadruped warhorse gallop state at `1,000 km` LWC (`CellId(15625, 0, -15625)`).
pub struct WarhorseInteractiveState {
    anim_graph: AnimGraphDocument,
    motion_db: MotionMatchingDatabase,
    kcc_world: JoltKccWorld,
    kcc_handle: KccHandle,
    sim: SimWorld,
    warhorse_entity: EntityId,
    pres_rig: WarhorsePresentationRig,
    last_pres: WarhorsePresentationSnapshot,
    origin: WorldPos,
    pub position: WorldPos,
    pub yaw_micro_rad: i32,
    pub target_speed_mps: f32,
    pub active_gait: WarhorseGait,
    pub stride_phase: f32,
    pub orbit_yaw_micro_rad: i32,
    pub orbit_pitch_micro_rad: i32,
    pub arm_length_um: i64,
}

impl WarhorseInteractiveState {
    pub fn new() -> Self {
        let plan = load_and_validate_song_warhorse().expect("validate song_warhorse.asset_spec.ron");
        let (anim_graph, motion_db) =
            build_warhorse_anim_graph_and_db().expect("build warhorse anim graph & motion DB");
        let m = MICROMETERS_PER_METER;
        let cm = MICROMETERS_PER_CENTIMETER;
        // Place the gallop arena inside the interior of CellId(15625, 0, -15625) (64m cell)
        // so forward -Z gallop stays cleanly within CellId(15625, 0, -15625).
        let origin = WARHORSE_LWC_CELL
            .origin_world_pos()
            .saturating_translate(I64Vec3::new(32 * m, 0, 52 * m));

        let mut kcc_world = JoltKccWorld::new(WARHORSE_LWC_CELL).expect("create warhorse KCC");
        let kcc_cfg = KccConfig {
            capsule_radius_um: 50 * cm,
            capsule_half_height_um: 60 * cm,
            max_step_up_um: 35 * cm,
            max_walkable_slope_micro_rad: 785_398,
        };
        let kcc_handle = kcc_world
            .create_humanoid_kcc(kcc_cfg, origin)
            .expect("spawn warhorse KCC");

        // Arena geometry matching cartridge_fps_showcase::warhorse
        kcc_world
            .add_static_box_collider(
                origin.saturating_translate(I64Vec3::new(0, -500_000, -10 * m)),
                I64Vec3::new(14 * m, 500_000, 24 * m),
            )
            .expect("ground floor");
        kcc_world
            .add_static_box_collider(
                origin.saturating_translate(I64Vec3::new(0, 125_000, -4_250_000)),
                I64Vec3::new(5 * m, 125_000, 1_750_000),
            )
            .expect("25cm curb");
        kcc_world
            .add_oriented_static_box_collider(
                origin.saturating_translate(I64Vec3::new(0, 850_000, -9_960_000)),
                I64Vec3::new(5 * m, 250_000, 4_500_000),
                0,
                200_000,
                0,
            )
            .expect("inclined ramp");
        kcc_world
            .add_static_box_collider(
                origin.saturating_translate(I64Vec3::new(0, 1_200_000, -18_250_000)),
                I64Vec3::new(5 * m, 250_000, 6_750_000),
            )
            .expect("elevated ridge");
        kcc_world.optimize_broad_phase();
        let _ = kcc_world.refresh_contacts(kcc_handle);

        let mut sim = SimWorld::new();
        let warhorse_entity = sim.spawn();
        let _ = sim.insert_component(
            warhorse_entity,
            SimTransform {
                position: origin,
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        );
        let _ = sim.insert_component(warhorse_entity, WarhorseSimState::default());

        let mut pres_rig = WarhorsePresentationRig::new(
            &sim.view(),
            warhorse_entity,
            &plan,
            WarhorsePresentationTuning::default(),
        )
        .expect("init warhorse presentation rig");
        let last_pres = pres_rig.sync_from_sim_view(&sim.view(), warhorse_entity, origin, WARHORSE_DT_60HZ);
        sim.clear_dirty_tracking();

        Self {
            anim_graph,
            motion_db,
            kcc_world,
            kcc_handle,
            sim,
            warhorse_entity,
            pres_rig,
            last_pres,
            origin,
            position: origin,
            yaw_micro_rad: 0,
            target_speed_mps: 8.5, // Start in energetic canter/gallop
            active_gait: WarhorseGait::Gallop,
            stride_phase: 0.0,
            orbit_yaw_micro_rad: 420_000,
            orbit_pitch_micro_rad: -170_000,
            arm_length_um: 5_200_000,
        }
    }

    pub fn adjust_speed(&mut self, delta_mps: f32) {
        self.target_speed_mps = (self.target_speed_mps + delta_mps).clamp(0.0, 12.0);
    }

    pub fn steer(&mut self, dyaw_micro_rad: i32) {
        self.yaw_micro_rad =
            normalize_yaw_micro_rad(i64::from(self.yaw_micro_rad) + i64::from(dyaw_micro_rad));
    }

    pub fn orbit(&mut self, dyaw_micro_rad: i32, dpitch_micro_rad: i32) {
        self.orbit_yaw_micro_rad = normalize_yaw_micro_rad(
            i64::from(self.orbit_yaw_micro_rad) + i64::from(dyaw_micro_rad),
        );
        self.orbit_pitch_micro_rad = self
            .orbit_pitch_micro_rad
            .saturating_add(dpitch_micro_rad)
            .clamp(-850_000, 350_000);
    }

    pub fn zoom(&mut self, steps: f32) {
        let delta = DetMath::round_f64(f64::from(steps) * 450_000.0) as i64;
        self.arm_length_um = self
            .arm_length_um
            .saturating_sub(delta)
            .clamp(2_600_000, 10_000_000);
    }

    /// Steps one `20 Hz` tick (`3 × 60 Hz` internal substeps matching `WARHORSE_DT_60HZ`).
    pub fn step_tick(&mut self) {
        for _ in 0..3 {
            let target_vel_z_um_s =
                DetMath::round_f64(-f64::from(self.target_speed_mps) * 1_000_000.0) as i64;
            let query = [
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

            let Some(matched) = self
                .motion_db
                .query_best_frame(&query, [0, 0, target_vel_z_um_s])
            else {
                continue;
            };
            self.active_gait = WarhorseGait::from_clip_id(&matched.clip_id);
            let clip = &self.anim_graph.clips[&matched.clip_id];
            let next_f = (matched.frame_index + 1) % clip.duration_ticks;
            let speed_mps = if let Ok(step) =
                extract_root_motion_step(clip, Tick(self.sim.tick().0), matched.frame_index, next_f)
            {
                (((-step.delta_pos_um[2]) as f64) * 60.0 * 1e-6) as f32
            } else {
                self.target_speed_mps
            };

            let (sy, cy) = DetMath::sin_cos_f32((self.yaw_micro_rad as f32) * 1e-6_f32);
            let vx = -sy * speed_mps;
            let vz = -cy * speed_mps;

            if let Ok(kcc_out) = self
                .kcc_world
                .step_kcc(self.kcc_handle, [vx, 0.0, vz], WARHORSE_DT_60HZ)
            {
                // Seamless track loop when reaching far end of the 1,000 km ridge plateau
                let rel_z = kcc_out.position.delta_um_i128(self.origin)[2];
                if !(-21_000_000..=5_000_000).contains(&rel_z) {
                    if let Ok(new_kcc) = Self::recreate_kcc(self.origin) {
                        self.kcc_world = new_kcc.0;
                        self.kcc_handle = new_kcc.1;
                        self.position = self.origin;
                    }
                } else {
                    self.position = kcc_out.position;
                }

                let _ = self.sim.advance_tick();
                let ground_tag = match kcc_out.ground_state {
                    KccGroundState::Grounded => 0,
                    KccGroundState::SlidingSteepSlope => 1,
                    KccGroundState::Airborne => 2,
                };
                let _ = self.sim.insert_component(
                    self.warhorse_entity,
                    SimTransform {
                        position: self.position,
                        yaw_micro_rad: self.yaw_micro_rad,
                        pitch_micro_rad: 0,
                    },
                );
                let _ = self.sim.insert_component(
                    self.warhorse_entity,
                    WarhorseSimState {
                        matched_frame_index: matched.frame_index,
                        forward_speed_mm_s: DetMath::round_f32(speed_mps * 1000.0) as i32,
                        match_cost: matched.cost.min(u128::from(u64::MAX)) as u64,
                        gait_tag: self.active_gait as u8,
                        ground_state_tag: ground_tag,
                        _pad: [0; 6],
                    },
                );
                // Strictly one-way Presentation sync via &SimWorldView<'_>
                let cam_eye = self.compute_camera().origin;
                self.last_pres = self.pres_rig.sync_from_sim_view(
                    &self.sim.view(),
                    self.warhorse_entity,
                    cam_eye,
                    WARHORSE_DT_60HZ,
                );
                self.sim.clear_dirty_tracking();
                self.stride_phase = (self.stride_phase + (0.04 + speed_mps * 0.028)) % (core::f32::consts::TAU);
            }
        }
    }

    fn recreate_kcc(origin: WorldPos) -> Result<(JoltKccWorld, KccHandle), ()> {
        let m = MICROMETERS_PER_METER;
        let cm = MICROMETERS_PER_CENTIMETER;
        let mut w = JoltKccWorld::new(WARHORSE_LWC_CELL).map_err(|_| ())?;
        let h = w
            .create_humanoid_kcc(
                KccConfig {
                    capsule_radius_um: 50 * cm,
                    capsule_half_height_um: 60 * cm,
                    max_step_up_um: 35 * cm,
                    max_walkable_slope_micro_rad: 785_398,
                },
                origin,
            )
            .map_err(|_| ())?;
        let _ = w.add_static_box_collider(
            origin.saturating_translate(I64Vec3::new(0, -500_000, -10 * m)),
            I64Vec3::new(14 * m, 500_000, 24 * m),
        );
        let _ = w.add_static_box_collider(
            origin.saturating_translate(I64Vec3::new(0, 125_000, -4_250_000)),
            I64Vec3::new(5 * m, 125_000, 1_750_000),
        );
        let _ = w.add_oriented_static_box_collider(
            origin.saturating_translate(I64Vec3::new(0, 850_000, -9_960_000)),
            I64Vec3::new(5 * m, 250_000, 4_500_000),
            0,
            200_000,
            0,
        );
        let _ = w.add_static_box_collider(
            origin.saturating_translate(I64Vec3::new(0, 1_200_000, -18_250_000)),
            I64Vec3::new(5 * m, 250_000, 6_750_000),
        );
        w.optimize_broad_phase();
        let _ = w.refresh_contacts(h);
        Ok((w, h))
    }

    pub fn compute_camera(&self) -> SceneCameraView {
        let pivot = self.position.saturating_translate(I64Vec3::new(0, 1_750_000, 0));
        let cam_yaw = normalize_yaw_micro_rad(
            i64::from(self.yaw_micro_rad) + i64::from(self.orbit_yaw_micro_rad),
        );
        let input = CameraRigInput::new(
            CameraPerspectiveMode::OverTheShoulder {
                arm_length_um: self.arm_length_um,
                shoulder_offset_um: 720_000,
            },
            pivot,
            cam_yaw,
            self.orbit_pitch_micro_rad,
        );
        let resolved = resolve_camera_rig(&input).expect("resolve warhorse OTS camera");
        let target = offset_along_dir_m(resolved.state.resolved_eye, resolved.forward, 10.0);
        SceneCameraView {
            origin: resolved.state.resolved_eye,
            target,
            fov_y_rad: 0.85,
            z_near: 0.1,
            z_far: 180.0,
        }
    }

    /// Builds the 1,000 km LWC quadruped warhorse + rider + spring-bone mane/tail 3D snapshot.
    pub fn build_snapshot(&self, width: u32, height: u32) -> SceneRenderSnapshot {
        let cam = self.compute_camera();
        let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, width, height);
        let m = MICROMETERS_PER_METER;

        // 1. 1,000 km LWC arena geometry: courtyard floor, 25 cm stone curb, ramp, plateau, stone archway
        snap.append_world_box(
            cam.origin,
            self.origin.saturating_translate(I64Vec3::new(0, -150_000, -10 * m)),
            0,
            Vec3::new(28.0, 0.3, 48.0),
            Vec3::ZERO,
            [0.24, 0.27, 0.22, 1.0],
            [0.0, 0.92, 0.55, 0.0],
        );
        snap.append_world_box(
            cam.origin,
            self.origin.saturating_translate(I64Vec3::new(0, 125_000, -4_250_000)),
            0,
            Vec3::new(10.0, 0.25, 3.5),
            Vec3::ZERO,
            [0.54, 0.50, 0.44, 1.0],
            [0.0, 0.88, 0.70, 3.0],
        );
        // Inclined ramp visual
        let ramp_tf = self
            .origin
            .saturating_translate(I64Vec3::new(0, 850_000, -9_960_000))
            .camera_relative_transform_f32(cam.origin, 0, 200_000)
            * Mat4::from_scale(Vec3::new(10.0, 0.5, 9.0));
        snap.draws.push(SceneDrawItem {
            uniforms: DrawUniforms {
                model: ramp_tf.to_cols_array_2d(),
                base_color: [0.50, 0.44, 0.36, 1.0],
                metallic_roughness_mat_id: [0.0, 0.85, 0.75, 3.0],
            },
        });
        snap.append_world_box(
            cam.origin,
            self.origin.saturating_translate(I64Vec3::new(0, 1_200_000, -18_250_000)),
            0,
            Vec3::new(10.0, 0.5, 13.5),
            Vec3::ZERO,
            [0.44, 0.40, 0.34, 1.0],
            [0.0, 0.90, 0.65, 3.0],
        );
        // Stone archway pillars flanking the gallop track
        for z_m in [-2_i64, -12, -18] {
            for x_m in [-5_i64, 5] {
                snap.append_world_box(
                    cam.origin,
                    self.origin.saturating_translate(I64Vec3::new(x_m * m, 2_200_000, z_m * m)),
                    0,
                    Vec3::new(0.85, 4.4, 0.85),
                    Vec3::ZERO,
                    [0.56, 0.50, 0.42, 1.0],
                    [0.05, 0.86, 0.80, 2.0],
                );
            }
        }

        // 2. Articulated Quadruped Warhorse & Song Cavalry Rider
        let horse_tf = self
            .position
            .camera_relative_transform_f32(cam.origin, self.yaw_micro_rad, 0);
        let bounce = DetMath::sin_f32(self.stride_phase * 2.0) * 0.06;

        let push_horse = |s: &mut SceneRenderSnapshot,
                          pos: Vec3,
                          rot: Mat4,
                          scale: Vec3,
                          color: [f32; 4],
                          mr: [f32; 4]| {
            let model = horse_tf
                * Mat4::from_translation(pos + Vec3::new(0.0, bounce, 0.0))
                * rot
                * Mat4::from_scale(scale);
            s.draws.push(SceneDrawItem {
                uniforms: DrawUniforms {
                    model: model.to_cols_array_2d(),
                    base_color: color,
                    metallic_roughness_mat_id: mr,
                },
            });
        };

        let coat = [0.34, 0.21, 0.14, 1.0];
        let barding = [0.58, 0.62, 0.68, 1.0];
        let gold_trim = [1.22, 0.90, 0.28, 1.0];
        let crimson = [0.82, 0.16, 0.16, 1.0];

        // Barrel torso & Song barding armor
        push_horse(
            &mut snap,
            Vec3::new(0.0, 1.30, 0.0),
            Mat4::IDENTITY,
            Vec3::new(0.68, 0.62, 1.68),
            coat,
            [0.05, 0.72, 0.2, 1.0],
        );
        push_horse(
            &mut snap,
            Vec3::new(0.0, 1.36, -0.18),
            Mat4::IDENTITY,
            Vec3::new(0.74, 0.48, 0.96),
            barding,
            [0.82, 0.30, 0.0, 2.0],
        );
        // Neck & head
        push_horse(
            &mut snap,
            Vec3::new(0.0, 1.72, -0.82),
            det_rotation_yxz_f32(0.0, 0.52, 0.0),
            Vec3::new(0.32, 0.68, 0.36),
            coat,
            [0.05, 0.72, 0.15, 1.0],
        );
        push_horse(
            &mut snap,
            Vec3::new(0.0, 2.04, -1.16),
            det_rotation_yxz_f32(0.0, -0.35, 0.0),
            Vec3::new(0.28, 0.28, 0.56),
            coat,
            [0.05, 0.68, 0.1, 1.0],
        );

        // 4 Articulated 2-segment legs animated by stride_phase!
        let amp = match self.active_gait {
            WarhorseGait::Idle => 0.06_f32,
            WarhorseGait::Trot => 0.38_f32,
            WarhorseGait::Canter => 0.58_f32,
            WarhorseGait::Gallop => 0.78_f32,
        };
        let legs = [
            (-0.24_f32, -0.62_f32, 0.0_f32),
            (0.24_f32, -0.62_f32, 0.7_f32),
            (-0.25_f32, 0.66_f32, core::f32::consts::PI),
            (0.25_f32, 0.66_f32, core::f32::consts::PI + 0.7_f32),
        ];
        for (lx, lz, phase_off) in legs {
            let swing = DetMath::sin_f32(self.stride_phase + phase_off) * amp;
            let knee = -DetMath::cos_f32(self.stride_phase + phase_off).max(0.0) * amp * 0.9;
            let upper_rot = det_rotation_yxz_f32(0.0, swing, 0.0);
            let lower_rot = det_rotation_yxz_f32(0.0, swing + knee, 0.0);
            push_horse(
                &mut snap,
                Vec3::new(lx, 0.82, lz),
                upper_rot,
                Vec3::new(0.16, 0.52, 0.18),
                coat,
                [0.05, 0.74, 0.1, 1.0],
            );
            let dz_lower = DetMath::sin_f32(swing) * 0.24;
            push_horse(
                &mut snap,
                Vec3::new(lx, 0.34, lz + dz_lower),
                lower_rot,
                Vec3::new(0.13, 0.52, 0.14),
                [0.20, 0.15, 0.12, 1.0],
                [0.10, 0.68, 0.0, 1.0],
            );
        }

        // Saddle + Northern Song Rider (lamellar armor + helm + crimson banner)
        push_horse(
            &mut snap,
            Vec3::new(0.0, 1.66, 0.04),
            Mat4::IDENTITY,
            Vec3::new(0.56, 0.18, 0.58),
            gold_trim,
            [0.65, 0.35, 0.0, 4.0],
        );
        push_horse(
            &mut snap,
            Vec3::new(0.0, 2.08, 0.06),
            Mat4::IDENTITY,
            Vec3::new(0.46, 0.64, 0.32),
            barding,
            [0.85, 0.28, 0.0, 2.0],
        );
        push_horse(
            &mut snap,
            Vec3::new(0.0, 2.54, 0.04),
            Mat4::IDENTITY,
            Vec3::new(0.26, 0.28, 0.28),
            gold_trim,
            [0.88, 0.22, 0.0, 4.0],
        );

        // 3. Presentation-Domain SpringBoneChain Mane & Tail Segments!
        let mane_anchor = Vec3::new(0.0, 1.92, -0.74);
        let mane_tip = Vec3::from_array(self.last_pres.mane_tip_offset_m);
        for seg in 0..3 {
            let t = ((seg as f32) + 0.5) / 3.0;
            let p = mane_anchor + mane_tip * t + Vec3::new(0.0, -0.05 * t, 0.12 * t);
            push_horse(
                &mut snap,
                p,
                Mat4::IDENTITY,
                Vec3::new(0.12, 0.14, 0.20),
                crimson,
                [0.10, 0.65, 0.0, 5.0],
            );
        }

        let tail_anchor = Vec3::new(0.0, 1.44, 0.92);
        let tail_tip = Vec3::from_array(self.last_pres.tail_tip_offset_m);
        for seg in 0..4 {
            let t = ((seg as f32) + 0.5) / 4.0;
            let flutter = DetMath::sin_f32(self.stride_phase * 1.5 + t * 2.0) * 0.06;
            let p = tail_anchor + tail_tip * t + Vec3::new(flutter, -0.10 * t, 0.22 * t);
            push_horse(
                &mut snap,
                p,
                Mat4::IDENTITY,
                Vec3::new(0.14 - t * 0.04, 0.14 - t * 0.04, 0.24),
                [0.14, 0.10, 0.09, 1.0],
                [0.05, 0.78, 0.0, 1.0],
            );
        }

        snap
    }

    pub fn gait_label(&self) -> &'static str {
        match self.active_gait {
            WarhorseGait::Idle => "IDLE",
            WarhorseGait::Trot => "TROT",
            WarhorseGait::Canter => "CANTER",
            WarhorseGait::Gallop => "GALLOP",
        }
    }

    pub fn tick(&self) -> u64 {
        self.sim.tick().0
    }
}

/// Unified container for `--cartridge fps` holding both Sub-mode A (5,000 km Rifle) and Sub-mode B (Warhorse).
pub struct FpsShowcaseMode {
    pub sub_mode: FpsSubMode,
    pub carbine: CarbineInspectState,
    pub warhorse: WarhorseInteractiveState,
}

impl Default for FpsShowcaseMode {
    fn default() -> Self {
        Self::new()
    }
}

impl FpsShowcaseMode {
    pub fn new() -> Self {
        Self {
            sub_mode: FpsSubMode::CarbineInspect5000Km,
            carbine: CarbineInspectState::new(),
            warhorse: WarhorseInteractiveState::new(),
        }
    }

    pub fn toggle_sub_mode(&mut self) {
        self.sub_mode = match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => FpsSubMode::WarhorseGallop1000Km,
            FpsSubMode::WarhorseGallop1000Km => FpsSubMode::CarbineInspect5000Km,
        };
    }

    pub fn step_tick(&mut self) {
        match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => self.carbine.step_tick(),
            FpsSubMode::WarhorseGallop1000Km => self.warhorse.step_tick(),
        }
    }

    pub fn orbit(&mut self, dyaw: i32, dpitch: i32) {
        match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => self.carbine.orbit(dyaw, dpitch),
            FpsSubMode::WarhorseGallop1000Km => self.warhorse.orbit(dyaw, dpitch),
        }
    }

    pub fn zoom(&mut self, steps: f32) {
        match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => self.carbine.zoom(steps),
            FpsSubMode::WarhorseGallop1000Km => self.warhorse.zoom(steps),
        }
    }

    pub fn build_snapshot(&self, width: u32, height: u32) -> SceneRenderSnapshot {
        match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => self.carbine.build_snapshot(width, height),
            FpsSubMode::WarhorseGallop1000Km => self.warhorse.build_snapshot(width, height),
        }
    }

    pub fn build_hud_state(
        &self,
        fps: u32,
        toast: Option<String>,
        rt_mode_active: bool,
        rt_badge_label: Option<&'static str>,
    ) -> HudState {
        match self.sub_mode {
            FpsSubMode::CarbineInspect5000Km => {
                let pos = self.carbine.last_frame.carbine_world_pos;
                HudState {
                    cartridge_badge: "FPS 5000KM RIFLE".to_owned(),
                    tick: self.carbine.last_frame.tick.0,
                    fps,
                    camera_rig_label: "FPS-10CM",
                    rt_mode_active,
                    rt_badge_label,
                    qinghe: None,
                    fps_rifle: Some(FpsRifleHudInfo {
                        charging_mm: (self.carbine.last_frame.articulation.charging_travel_um as f32) * 0.001,
                        rel_err_mm: self.carbine.last_frame.camera_relative_error_mm,
                        naive_err_mm: self.carbine.last_frame.naive_absolute_f32_error_mm,
                        inspect_dist_cm: (self.carbine.inspect_distance_um as f32) * 0.0001,
                        mag_tilted: self.carbine.mag_tilted,
                    }),
                    fps_warhorse: None,
                    paused: false,
                    selected_anchor: None,
                    world_pos_m: [
                        (pos.0.x as f64) * 1e-6,
                        (pos.0.y as f64) * 1e-6,
                        (pos.0.z as f64) * 1e-6,
                    ],
                    cell_id: self.carbine.last_frame.cell_id,
                    toast,
                    crosshair_norm: None,
                }
            }
            FpsSubMode::WarhorseGallop1000Km => {
                let pos = self.warhorse.position;
                HudState {
                    cartridge_badge: "WARHORSE 1000KM".to_owned(),
                    tick: self.warhorse.tick(),
                    fps,
                    camera_rig_label: "OTS-MOUNT",
                    rt_mode_active,
                    rt_badge_label,
                    qinghe: None,
                    fps_rifle: None,
                    fps_warhorse: Some(FpsWarhorseHudInfo {
                        gait_label: self.warhorse.gait_label(),
                        speed_mps: self.warhorse.target_speed_mps,
                        elevation_m: (pos.0.y as f64) * 1e-6,
                        tail_energy: self.warhorse.last_pres.tail_motion_energy_sq,
                    }),
                    paused: false,
                    selected_anchor: None,
                    world_pos_m: [
                        (pos.0.x as f64) * 1e-6,
                        (pos.0.y as f64) * 1e-6,
                        (pos.0.z as f64) * 1e-6,
                    ],
                    cell_id: pos.cell_id(),
                    toast,
                    crosshair_norm: None,
                }
            }
        }
    }
}
