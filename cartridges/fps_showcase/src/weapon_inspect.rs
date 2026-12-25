//! 10 cm Close-Up FPS Firearm Inspection at 5,000 km Large World Coordinates (LWC).
//!
//! Demonstrates that the universal `nomos_*` microkernel handles close-up first-person firearm
//! inspection with sub-millimeter (`< 0.1 mm`) jitter-free precision at `5,000 km` from world
//! origin (`5,000,000,000,000 μm`) via:
//! - Declarative `.asset_spec.ron` validation (`HardSurfaceBlenderGeoNodes` +
//!   `MechanicalMagicArticulate` + `CloseUp10Cm8K` 8K micro-surface tier + semantic sockets +
//!   charging-handle & magazine `JointAxisConstraint`s),
//! - `nomos_character::resolve_camera_rig` in [`CameraPerspectiveMode::FirstPersonCloseUp`]
//!   (`5 cm` near plane),
//! - `WorldPos::camera_relative_transform_f32` (`i128` camera-relative subtraction + `libm`
//!   `DetMath` rotation),
//! - One-way `SimWorld` -> `PresentationWorld` synchronization strictly via `&SimWorldView<'_>`.

use std::collections::BTreeMap;

use glam::{DVec3, I64Vec3, Mat4, Vec3};
use nomos_character::{
    resolve_camera_rig, CameraPerspectiveMode, CameraRigInput, CharacterError, ResolvedCameraRig,
    FIRST_PERSON_CLOSEUP_NEAR_PLANE_UM,
};
use nomos_core::{
    math::DetMath, CellId, Tick, WorldPos, MICROMETERS_PER_CENTIMETER, MICROMETERS_PER_METER,
};
use nomos_ecs::{
    define_pod_component, EcsError, EntityId, PresentationWorld, SimTransform, SimWorld,
};
use nomos_world_ir::{
    validate_asset_spec, AssetCompilePlan, AssetSpecDocument, AssetSpecError, JointAxisConstraint,
    PrefabCatalog, SemanticSocket, WorldIrError,
};
use thiserror::Error;

/// Embedded declarative `.asset_spec.ron` for the articulated 10 cm 8K M16 carbine.
pub const M16_CARBINE_ASSET_SPEC_RON: &str = include_str!("../assets/m16_carbine.asset_spec.ron");

/// 5,000 km offset from world origin in authoritative integer micrometers (`5 × 10^12 μm`).
pub const LWC_5000KM_ORIGIN_UM: i64 = 5_000_000 * MICROMETERS_PER_METER;

/// Close-up FPS inspection distance in micrometers (`10 cm = 100,000 μm`).
pub const INSPECT_DISTANCE_10CM_UM: i64 = 10 * MICROMETERS_PER_CENTIMETER;

/// Maximum linear backward travel of the M16 charging handle (`78 mm = 78,000 μm`).
pub const CHARGING_HANDLE_MAX_TRAVEL_UM: i64 = 78_000;

/// Right-handed `+π/2` yaw in microradians (barrel pointing `-X`, receiver facing operative eye).
pub const INSPECT_BASE_YAW_MICRO_RAD: i32 = 1_570_796;

define_pod_component! {
    /// Authoritative POD component tracking articulated mechanical sub-parts of the M16 carbine.
    pub struct CarbineArticulationState (
        name = "cartridge_fps_showcase::CarbineArticulationState",
        version = 1,
    ) {
        /// Linear rearward charging-handle travel along local `+Z` in micrometers (`0..=78_000`).
        pub charging_travel_um: i64,
        /// Charging-handle latch pivot angle in millidegrees (clamped to `.asset_spec.ron` limit).
        pub latch_angle_millideg: i32,
        /// Charging-handle carrier tilt in millidegrees (clamped to `.asset_spec.ron` limit).
        pub carrier_pitch_millideg: i32,
        /// Magazine rock/release tilt angle in millidegrees (clamped to `.asset_spec.ron` limit).
        pub magazine_tilt_millideg: i32,
        /// Fire selector lever angle in millidegrees (clamped to `.asset_spec.ron` limit).
        pub selector_angle_millideg: i32,
        /// `1` when bolt carrier is locked rearward during inspection, `0` otherwise.
        pub bolt_locked: u8,
        /// Current deterministic inspection phase (`0=raise`, `1=rack_pull`, `2=chamber_check`, `3=release`).
        pub inspect_phase: u8,
        /// Explicit zeroed ABI padding (`32` bytes total, `8`-byte aligned).
        pub _pad: [u8; 6],
    }
}

/// Errors returned by the 5,000 km FPS firearm inspection subsystem.
#[derive(Debug, Error)]
pub enum WeaponInspectError {
    #[error("M16 carbine asset_spec validation failed: {0}")]
    AssetSpec(#[from] AssetSpecError),
    #[error("World IR prefab catalog error: {0}")]
    WorldIr(#[from] WorldIrError),
    #[error("ECS error: {0}")]
    Ecs(#[from] EcsError),
    #[error("camera rig error: {0}")]
    Character(#[from] CharacterError),
    #[error("missing required socket or joint constraint '{0}' in m16_carbine.asset_spec.ron")]
    MissingAssetFeature(&'static str),
    #[error("coordinate arithmetic overflow at 5,000 km LWC")]
    CoordinateOverflow,
}

/// Parses and validates `assets/m16_carbine.asset_spec.ron` through `nomos_world_ir::validate_asset_spec`.
pub fn load_and_validate_m16_carbine() -> Result<AssetCompilePlan, AssetSpecError> {
    let doc = AssetSpecDocument::from_ron_str(M16_CARBINE_ASSET_SPEC_RON)?;
    validate_asset_spec(&doc)
}

/// Snapshot produced for a single deterministic close-up weapon inspection tick at 5,000 km LWC.
#[derive(Clone, Debug)]
pub struct WeaponInspectFrame {
    pub tick: Tick,
    pub cell_id: CellId,
    pub camera_rig: ResolvedCameraRig,
    pub carbine_world_pos: WorldPos,
    pub charging_handle_world_pos: WorldPos,
    pub socket_world_positions: BTreeMap<String, WorldPos>,
    pub articulation: CarbineArticulationState,
    pub carbine_camera_relative_mat4: Mat4,
    pub charging_handle_camera_relative_mat4: Mat4,
    /// Euclidean translation error (in mm) between `camera_relative_transform_f32` and exact `i128` ground truth.
    pub camera_relative_error_mm: f64,
    /// Euclidean translation error (in mm) if absolute `WorldPos` were naively cast to `f32` at 5,000 km.
    pub naive_absolute_f32_error_mm: f64,
    /// Exact forward depth (in mm) of the charging handle from the FPS camera eye.
    pub charging_handle_depth_mm: f64,
    /// `true` iff both receiver root and charging handle sit strictly beyond the 5 cm near plane.
    pub near_plane_clear: bool,
    /// Deterministic BLAKE3 digest of this frame's authoritative + camera-relative matrices.
    pub frame_blake3: [u8; 32],
}

/// End-to-end summary report returned by [`run_5000km_weapon_inspection_showcase`].
#[derive(Clone, Debug)]
pub struct WeaponInspectionReport {
    pub asset_spec_blake3: String,
    pub target_texture_resolution_px: u32,
    pub lwc_cell: CellId,
    pub ticks_simulated: u64,
    pub max_camera_relative_error_mm: f64,
    pub max_naive_f32_error_mm: f64,
    pub peak_charging_travel_um: i64,
    pub min_charging_handle_depth_mm: f64,
    pub max_charging_handle_depth_mm: f64,
    pub all_frames_near_plane_clear: bool,
    pub sim_world_blake3: [u8; 32],
    pub trajectory_blake3: [u8; 32],
}

/// Deterministic 10 cm close-up FPS inspection harness operating at 5,000 km from world origin.
pub struct FpsWeaponInspectionRig {
    plan: AssetCompilePlan,
    catalog: PrefabCatalog,
    sim: SimWorld,
    presentation: PresentationWorld,
    operative_entity: EntityId,
    carbine_entity: EntityId,
    charging_handle_entity: EntityId,
    operative_eye: WorldPos,
    charging_latch_limit: JointAxisConstraint,
    charging_carrier_limit: JointAxisConstraint,
    magazine_body_limit: JointAxisConstraint,
    fire_selector_limit: JointAxisConstraint,
}

impl FpsWeaponInspectionRig {
    /// Initializes an operative and articulated M16 carbine at `5,000 km` LWC
    /// (`(5_000_000_000_000, 1_720_000, -5_000_000_000_000) μm`) ready for `10 cm` FPS inspection.
    pub fn new_at_5000km() -> Result<Self, WeaponInspectError> {
        let plan = load_and_validate_m16_carbine()?;
        let mut catalog = PrefabCatalog::new();
        catalog.register(plan.to_prefab_definition())?;

        // Ensure all required sockets exist on the validated M16 carbine spec.
        for required_socket in [
            "muzzle_brake",
            "optic_rail",
            "grip_primary",
            "charging_handle_latch",
            "magazine_well",
        ] {
            if !plan.spec.sockets.contains_key(required_socket) {
                return Err(WeaponInspectError::MissingAssetFeature(required_socket));
            }
        }

        let charging_latch_limit = find_joint(&plan.spec.joint_constraints, "charging_handle_latch")?;
        let charging_carrier_limit =
            find_joint(&plan.spec.joint_constraints, "charging_handle_carrier")?;
        let magazine_body_limit = find_joint(&plan.spec.joint_constraints, "magazine_body")?;
        let fire_selector_limit = find_joint(&plan.spec.joint_constraints, "fire_selector")?;

        let operative_feet = WorldPos::from_micrometers(
            LWC_5000KM_ORIGIN_UM,
            0,
            -LWC_5000KM_ORIGIN_UM,
        );
        let operative_eye = operative_feet
            .checked_translate(I64Vec3::new(0, 1_720_000, 0))
            .ok_or(WeaponInspectError::CoordinateOverflow)?;

        // Position rifle root 10 cm directly in front of the operative's eye (-Z), 3 cm below
        // eye line so the top optic rail & charging handle sit centered at 10 cm close-up distance.
        let carbine_pos = operative_eye
            .checked_translate(I64Vec3::new(0, -30_000, -INSPECT_DISTANCE_10CM_UM))
            .ok_or(WeaponInspectError::CoordinateOverflow)?;

        let mut sim = SimWorld::new();
        let operative_entity = sim.spawn();
        let carbine_entity = sim.spawn();
        let charging_handle_entity = sim.spawn();

        sim.insert_component(
            operative_entity,
            SimTransform {
                position: operative_eye,
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )?;
        sim.insert_component(
            carbine_entity,
            SimTransform {
                position: carbine_pos,
                yaw_micro_rad: INSPECT_BASE_YAW_MICRO_RAD,
                pitch_micro_rad: 0,
            },
        )?;
        let init_articulation = CarbineArticulationState::default();
        sim.insert_component(carbine_entity, init_articulation)?;

        let handle_socket = &plan.spec.sockets["charging_handle_latch"];
        let handle_world = transform_local_offset_um(
            carbine_pos,
            handle_socket.local_offset_um,
            INSPECT_BASE_YAW_MICRO_RAD,
            0,
        )?;
        sim.insert_component(
            charging_handle_entity,
            SimTransform {
                position: handle_world,
                yaw_micro_rad: INSPECT_BASE_YAW_MICRO_RAD,
                pitch_micro_rad: 0,
            },
        )?;

        let mut presentation = PresentationWorld::new(operative_eye);
        presentation.sync_from_sim(&sim.view());
        sim.clear_dirty_tracking();

        Ok(Self {
            plan,
            catalog,
            sim,
            presentation,
            operative_entity,
            carbine_entity,
            charging_handle_entity,
            operative_eye,
            charging_latch_limit,
            charging_carrier_limit,
            magazine_body_limit,
            fire_selector_limit,
        })
    }

    /// Validated `.asset_spec.ron` compilation plan for the M16 carbine.
    #[inline]
    pub fn compile_plan(&self) -> &AssetCompilePlan {
        &self.plan
    }

    /// Prefab catalog containing the registered M16 carbine prefab definition.
    #[inline]
    pub fn prefab_catalog(&self) -> &PrefabCatalog {
        &self.catalog
    }

    /// Authoritative operative eye position at `5,000 km`.
    #[inline]
    pub const fn operative_eye(&self) -> WorldPos {
        self.operative_eye
    }

    /// Read-only access to the authoritative [`SimWorld`].
    #[inline]
    pub fn sim_world(&self) -> &SimWorld {
        &self.sim
    }

    /// Read-only access to the downstream [`PresentationWorld`].
    #[inline]
    pub fn presentation_world(&self) -> &PresentationWorld {
        &self.presentation
    }

    /// Authoritative entity handles `(operative, carbine, charging_handle)`.
    #[inline]
    pub const fn entities(&self) -> (EntityId, EntityId, EntityId) {
        (
            self.operative_entity,
            self.carbine_entity,
            self.charging_handle_entity,
        )
    }

    /// Advances one deterministic 10 cm close-up inspection tick at 5,000 km LWC.
    ///
    /// - `inspect_yaw_offset_micro_rad`: yaw inspection sweep around base sideways pose (`+π/2`).
    /// - `inspect_pitch_micro_rad`: receiver tilt pitch toward eye.
    /// - `charging_travel_um`: desired charging-handle pull along local `+Z` (`0..=78_000 μm`).
    /// - `mag_tilt_permille`: magazine release tilt factor in `[0..=1000]`.
    /// - `selector_millideg`: desired fire-selector rotation clamped to `.asset_spec.ron` limits.
    pub fn step_inspection(
        &mut self,
        inspect_yaw_offset_micro_rad: i32,
        inspect_pitch_micro_rad: i32,
        charging_travel_um: i64,
        mag_tilt_permille: u16,
        selector_millideg: i32,
        inspect_phase: u8,
    ) -> Result<WeaponInspectFrame, WeaponInspectError> {
        let tick = self.sim.advance_tick()?;

        // Clamp mechanical articulation strictly to `.asset_spec.ron` JointAxisConstraints.
        let clamped_travel_um = charging_travel_um.clamp(0, CHARGING_HANDLE_MAX_TRAVEL_UM);
        let travel_ratio_permille =
            ((clamped_travel_um * 1_000) / CHARGING_HANDLE_MAX_TRAVEL_UM) as i32;

        let latch_span =
            self.charging_latch_limit.max_millidegrees - self.charging_latch_limit.min_millidegrees;
        let latch_angle_millideg = (self.charging_latch_limit.min_millidegrees
            + (latch_span * travel_ratio_permille) / 1_000)
            .clamp(
                self.charging_latch_limit.min_millidegrees,
                self.charging_latch_limit.max_millidegrees,
            );

        let carrier_span = self.charging_carrier_limit.max_millidegrees
            - self.charging_carrier_limit.min_millidegrees;
        let carrier_pitch_millideg = (self.charging_carrier_limit.min_millidegrees
            + (carrier_span * travel_ratio_permille) / 1_000)
            .clamp(
                self.charging_carrier_limit.min_millidegrees,
                self.charging_carrier_limit.max_millidegrees,
            );

        let mag_clamped_permille = i32::from(mag_tilt_permille.min(1_000));
        let mag_span =
            self.magazine_body_limit.max_millidegrees - self.magazine_body_limit.min_millidegrees;
        let magazine_tilt_millideg = (self.magazine_body_limit.max_millidegrees
            - (mag_span * mag_clamped_permille) / 1_000)
            .clamp(
                self.magazine_body_limit.min_millidegrees,
                self.magazine_body_limit.max_millidegrees,
            );

        let selector_angle_millideg = selector_millideg.clamp(
            self.fire_selector_limit.min_millidegrees,
            self.fire_selector_limit.max_millidegrees,
        );

        let articulation = CarbineArticulationState {
            charging_travel_um: clamped_travel_um,
            latch_angle_millideg,
            carrier_pitch_millideg,
            magazine_tilt_millideg,
            selector_angle_millideg,
            bolt_locked: u8::from(clamped_travel_um >= CHARGING_HANDLE_MAX_TRAVEL_UM),
            inspect_phase,
            _pad: [0; 6],
        };

        let carbine_yaw = INSPECT_BASE_YAW_MICRO_RAD.saturating_add(inspect_yaw_offset_micro_rad);
        let carbine_pitch = inspect_pitch_micro_rad.clamp(-250_000, 250_000);
        let carbine_world_pos = self
            .operative_eye
            .checked_translate(I64Vec3::new(0, -30_000, -INSPECT_DISTANCE_10CM_UM))
            .ok_or(WeaponInspectError::CoordinateOverflow)?;

        // Compute world positions for every declared semantic socket on the M16 carbine.
        let mut socket_world_positions = BTreeMap::new();
        for (name, socket) in &self.plan.spec.sockets {
            let mut local = socket.local_offset_um;
            if name == "charging_handle_latch" {
                // Pulling charging handle translates it rearward along local +Z.
                local[2] = local[2].saturating_add(clamped_travel_um);
            }
            let world_p =
                transform_local_offset_um(carbine_world_pos, local, carbine_yaw, carbine_pitch)?;
            socket_world_positions.insert(name.clone(), world_p);
        }

        let charging_handle_world_pos = socket_world_positions["charging_handle_latch"];
        let latch_yaw_delta_urad = millidegrees_to_micro_rad(latch_angle_millideg);
        let handle_yaw = carbine_yaw.saturating_add(latch_yaw_delta_urad);

        // Write authoritative SimWorld state.
        self.sim.insert_component(
            self.carbine_entity,
            SimTransform {
                position: carbine_world_pos,
                yaw_micro_rad: carbine_yaw,
                pitch_micro_rad: carbine_pitch,
            },
        )?;
        self.sim
            .insert_component(self.carbine_entity, articulation)?;
        self.sim.insert_component(
            self.charging_handle_entity,
            SimTransform {
                position: charging_handle_world_pos,
                yaw_micro_rad: handle_yaw,
                pitch_micro_rad: carbine_pitch,
            },
        )?;

        // One-way SimWorld -> PresentationWorld sync strictly via immutable &SimWorldView<'_>.
        self.presentation.sync_from_sim(&self.sim.view());
        self.sim.clear_dirty_tracking();

        // Resolve real nomos_character FirstPersonCloseUp camera rig (5 cm near plane).
        let camera_rig = resolve_camera_rig(&CameraRigInput::new(
            CameraPerspectiveMode::FirstPersonCloseUp,
            self.operative_eye,
            0,
            0,
        ))?;

        // Build LWC-safe camera-relative Mat4 transforms via WorldPos::camera_relative_transform_f32.
        let carbine_camera_relative_mat4 = carbine_world_pos.camera_relative_transform_f32(
            camera_rig.state.resolved_eye,
            carbine_yaw,
            carbine_pitch,
        );
        let charging_handle_camera_relative_mat4 = charging_handle_world_pos
            .camera_relative_transform_f32(
                camera_rig.state.resolved_eye,
                handle_yaw,
                carbine_pitch,
            );

        // Compare camera-relative Mat4 translation against exact i128->f64 ground truth (in mm).
        let exact_rel_m =
            charging_handle_world_pos.region_relative_meters_f64(camera_rig.state.resolved_eye);
        let mat_rel_m = DVec3::new(
            f64::from(charging_handle_camera_relative_mat4.w_axis.x),
            f64::from(charging_handle_camera_relative_mat4.w_axis.y),
            f64::from(charging_handle_camera_relative_mat4.w_axis.z),
        );
        let err_vec = mat_rel_m - exact_rel_m;
        let camera_relative_error_mm = DetMath::canonicalize_f64(
            DetMath::sqrt_f64(
                err_vec.x * err_vec.x + err_vec.y * err_vec.y + err_vec.z * err_vec.z,
            ) * 1_000.0,
        );

        // Contrast against forbidden naive absolute WorldPos -> f32 cast at 5,000 km.
        let naive_eye = naive_absolute_world_to_f32_meters(camera_rig.state.resolved_eye);
        let naive_handle = naive_absolute_world_to_f32_meters(charging_handle_world_pos);
        let naive_rel = naive_handle - naive_eye;
        let naive_diff = DVec3::new(
            f64::from(naive_rel.x) - exact_rel_m.x,
            f64::from(naive_rel.y) - exact_rel_m.y,
            f64::from(naive_rel.z) - exact_rel_m.z,
        );
        let naive_absolute_f32_error_mm = DetMath::canonicalize_f64(
            DetMath::sqrt_f64(
                naive_diff.x * naive_diff.x
                    + naive_diff.y * naive_diff.y
                    + naive_diff.z * naive_diff.z,
            ) * 1_000.0,
        );

        let charging_handle_depth_mm = DetMath::canonicalize_f64(
            camera_rig.forward_depth_meters_f64(charging_handle_world_pos) * 1_000.0,
        );
        let near_plane_clear = camera_rig.near_plane_um == FIRST_PERSON_CLOSEUP_NEAR_PLANE_UM
            && camera_rig.is_beyond_near_plane(carbine_world_pos)
            && camera_rig.is_beyond_near_plane(charging_handle_world_pos);

        let cell_id = self
            .operative_eye
            .try_cell_id()
            .ok_or(WeaponInspectError::CoordinateOverflow)?;

        let frame_blake3 = hash_inspect_frame(
            tick,
            cell_id,
            carbine_world_pos,
            charging_handle_world_pos,
            &articulation,
            &carbine_camera_relative_mat4,
            &charging_handle_camera_relative_mat4,
        );

        Ok(WeaponInspectFrame {
            tick,
            cell_id,
            camera_rig,
            carbine_world_pos,
            charging_handle_world_pos,
            socket_world_positions,
            articulation,
            carbine_camera_relative_mat4,
            charging_handle_camera_relative_mat4,
            camera_relative_error_mm,
            naive_absolute_f32_error_mm,
            charging_handle_depth_mm,
            near_plane_clear,
            frame_blake3,
        })
    }
}

/// Runs a deterministic 60-tick 10 cm FPS firearm inspection & charging-handle rack sequence at 5,000 km.
pub fn run_5000km_weapon_inspection_showcase() -> Result<WeaponInspectionReport, WeaponInspectError>
{
    let mut rig = FpsWeaponInspectionRig::new_at_5000km()?;
    let mut traj_hasher = blake3::Hasher::new();
    traj_hasher.update(b"NOMOS_FPS_INSPECT_5000KM_V1");

    let mut max_rel_err_mm = 0.0_f64;
    let mut max_naive_err_mm = 0.0_f64;
    let mut peak_travel_um = 0_i64;
    let mut min_depth_mm = f64::INFINITY;
    let mut max_depth_mm = 0.0_f64;
    let mut all_near_clear = true;
    let mut cell_id = CellId::ZERO;

    for step_idx in 0_u64..60 {
        // Gentle ±4.5° yaw sway and ±6.8° pitch roll during inspection using deterministic DetMath.
        let phase_rad = (step_idx as f64) * (2.0 * core::f64::consts::PI / 60.0);
        let (s, c) = DetMath::sin_cos_f64(phase_rad);
        let yaw_off = DetMath::round_f64(s * 75_000.0) as i32;
        let pitch_off = DetMath::round_f64((c - 1.0) * 55_000.0) as i32;

        // 4 deterministic phases across 60 ticks:
        // [0..15): raise/inspect, [15..30): pull charging handle 0->78mm,
        // [30..45): hold chamber check + magazine tilt check, [45..60): snap handle forward 78->0mm.
        let (travel_um, mag_tilt_permille, selector_mdeg, phase_tag) = if step_idx < 15 {
            (0_i64, 0_u16, 0_i32, 0_u8)
        } else if step_idx < 30 {
            let k = (step_idx - 15 + 1) as i64; // 1..=15
            ((CHARGING_HANDLE_MAX_TRAVEL_UM * k) / 15, 0, 45_000, 1)
        } else if step_idx < 45 {
            let mag_step = ((step_idx - 30) * 1_000 / 14) as u16;
            (CHARGING_HANDLE_MAX_TRAVEL_UM, mag_step, 90_000, 2)
        } else {
            let rem = (59 - step_idx) as i64; // 14..=0
            ((CHARGING_HANDLE_MAX_TRAVEL_UM * rem) / 14, 0, 0, 3)
        };

        let frame = rig.step_inspection(
            yaw_off,
            pitch_off,
            travel_um,
            mag_tilt_permille,
            selector_mdeg,
            phase_tag,
        )?;

        cell_id = frame.cell_id;
        if frame.camera_relative_error_mm > max_rel_err_mm {
            max_rel_err_mm = frame.camera_relative_error_mm;
        }
        if frame.naive_absolute_f32_error_mm > max_naive_err_mm {
            max_naive_err_mm = frame.naive_absolute_f32_error_mm;
        }
        if frame.articulation.charging_travel_um > peak_travel_um {
            peak_travel_um = frame.articulation.charging_travel_um;
        }
        if frame.charging_handle_depth_mm < min_depth_mm {
            min_depth_mm = frame.charging_handle_depth_mm;
        }
        if frame.charging_handle_depth_mm > max_depth_mm {
            max_depth_mm = frame.charging_handle_depth_mm;
        }
        all_near_clear &= frame.near_plane_clear;
        traj_hasher.update(&frame.frame_blake3);
    }

    Ok(WeaponInspectionReport {
        asset_spec_blake3: rig.compile_plan().spec_blake3.clone(),
        target_texture_resolution_px: rig.compile_plan().target_texture_resolution_px,
        lwc_cell: cell_id,
        ticks_simulated: 60,
        max_camera_relative_error_mm: DetMath::canonicalize_f64(max_rel_err_mm),
        max_naive_f32_error_mm: DetMath::canonicalize_f64(max_naive_err_mm),
        peak_charging_travel_um: peak_travel_um,
        min_charging_handle_depth_mm: DetMath::canonicalize_f64(min_depth_mm),
        max_charging_handle_depth_mm: DetMath::canonicalize_f64(max_depth_mm),
        all_frames_near_plane_clear: all_near_clear,
        sim_world_blake3: rig.sim_world().state_hash_blake3(),
        trajectory_blake3: *traj_hasher.finalize().as_bytes(),
    })
}

fn find_joint(
    constraints: &[JointAxisConstraint],
    joint_name: &'static str,
) -> Result<JointAxisConstraint, WeaponInspectError> {
    constraints
        .iter()
        .find(|c| c.joint_name == joint_name)
        .cloned()
        .ok_or(WeaponInspectError::MissingAssetFeature(joint_name))
}

/// Converts integer millidegrees (`1_000 = 1°`) to integer microradians using software `DetMath`.
#[inline]
fn millidegrees_to_micro_rad(millideg: i32) -> i32 {
    let rad = (f64::from(millideg) * 1e-3_f64) * (core::f64::consts::PI / 180.0);
    DetMath::round_f64(rad * 1_000_000.0) as i32
}

/// Applies right-handed `R_y(yaw) * R_x(pitch)` in `f64` software `DetMath` to a local micrometer offset
/// and translates `root` without `i64` overflow.
fn transform_local_offset_um(
    root: WorldPos,
    local_um: [i64; 3],
    yaw_micro_rad: i32,
    pitch_micro_rad: i32,
) -> Result<WorldPos, WeaponInspectError> {
    let (sy, cy) = DetMath::sin_cos_f64(f64::from(yaw_micro_rad) * 1e-6_f64);
    let (sp, cp) = DetMath::sin_cos_f64(f64::from(pitch_micro_rad) * 1e-6_f64);

    let lx = local_um[0] as f64;
    let ly = local_um[1] as f64;
    let lz = local_um[2] as f64;

    // Matches WorldPos::camera_relative_transform_f32 column layout:
    // col0 = (cy, 0, -sy), col1 = (sy*sp, cp, cy*sp), col2 = (sy*cp, -sp, cy*cp).
    let wx = cy * lx + (sy * sp) * ly + (sy * cp) * lz;
    let wy = cp * ly - sp * lz;
    let wz = -sy * lx + (cy * sp) * ly + (cy * cp) * lz;

    let delta = I64Vec3::new(
        DetMath::round_f64(wx) as i64,
        DetMath::round_f64(wy) as i64,
        DetMath::round_f64(wz) as i64,
    );
    root.checked_translate(delta)
        .ok_or(WeaponInspectError::CoordinateOverflow)
}

/// Intentionally naive absolute `WorldPos -> f32` conversion used ONLY as a precision counter-example
/// to quantify the catastrophic jitter eliminated by `WorldPos::camera_relative_transform_f32`.
fn naive_absolute_world_to_f32_meters(pos: WorldPos) -> Vec3 {
    Vec3::new(
        ((pos.0.x as f64) * 1e-6_f64) as f32,
        ((pos.0.y as f64) * 1e-6_f64) as f32,
        ((pos.0.z as f64) * 1e-6_f64) as f32,
    )
}

fn hash_inspect_frame(
    tick: Tick,
    cell_id: CellId,
    carbine_pos: WorldPos,
    handle_pos: WorldPos,
    articulation: &CarbineArticulationState,
    carbine_mat: &Mat4,
    handle_mat: &Mat4,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_FPS_INSPECT_FRAME_V1");
    hasher.update(&tick.0.to_le_bytes());
    hasher.update(&cell_id.0.x.to_le_bytes());
    hasher.update(&cell_id.0.y.to_le_bytes());
    hasher.update(&cell_id.0.z.to_le_bytes());
    hasher.update(bytemuck::bytes_of(&carbine_pos));
    hasher.update(bytemuck::bytes_of(&handle_pos));
    hasher.update(bytemuck::bytes_of(articulation));
    for v in carbine_mat.to_cols_array() {
        hasher.update(&DetMath::canonicalize_f32(v).to_bits().to_le_bytes());
    }
    for v in handle_mat.to_cols_array() {
        hasher.update(&DetMath::canonicalize_f32(v).to_bits().to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Helper verifying that a [`SemanticSocket`] matches an expected name.
#[inline]
pub fn socket_exists<'a>(
    plan: &'a AssetCompilePlan,
    socket_name: &str,
) -> Option<&'a SemanticSocket> {
    plan.spec.sockets.get(socket_name)
}

#[cfg(test)]
mod tests {
    use nomos_world_ir::{
        AssetCompileStage, AssetPipelineRoute, MicroSurfaceTier, RiggingProfile,
    };

    use super::*;

    #[test]
    fn m16_carbine_asset_spec_validates_hard_surface_8k_sockets_and_joints() {
        assert!(
            !M16_CARBINE_ASSET_SPEC_RON.contains("Quat"),
            ".asset_spec.ron must never contain raw quaternions"
        );
        let plan = load_and_validate_m16_carbine().expect("m16_carbine.asset_spec.ron valid");
        assert_eq!(plan.asset_id, "m16_carbine_10cm_v1");
        assert_eq!(plan.pipeline, AssetPipelineRoute::HardSurfaceBlenderGeoNodes);
        assert_eq!(plan.rigging, RiggingProfile::MechanicalMagicArticulate);
        assert_eq!(
            plan.spec.style_bible.microsurface_tier,
            MicroSurfaceTier::CloseUp10Cm8K
        );
        assert_eq!(plan.target_texture_resolution_px, 8_192);
        assert!(plan.spec.style_bible.require_delighted_albedo);
        assert!(plan
            .stages
            .contains(&AssetCompileStage::BlenderGeoNodesHardSurface));
        assert!(plan
            .stages
            .contains(&AssetCompileStage::MagicArticulateMechanicalRig));
        assert!(plan
            .stages
            .contains(&AssetCompileStage::StudioQcThreeStageGate));

        // Verify muzzle, optic, grip, charging-handle, and magazine sockets exist.
        for name in [
            "muzzle_brake",
            "optic_rail",
            "grip_primary",
            "charging_handle_latch",
            "magazine_well",
        ] {
            assert!(
                socket_exists(&plan, name).is_some(),
                "expected semantic socket '{name}'"
            );
        }
        assert!(plan.spec.joint_constraints.len() >= 5);

        // PrefabDefinition registers cleanly into PrefabCatalog.
        let mut catalog = PrefabCatalog::new();
        catalog
            .register(plan.to_prefab_definition())
            .expect("register M16 prefab");
        assert!(catalog.get(&plan.prefab_uri).is_some());
    }

    #[test]
    fn closeup_10cm_inspection_at_5000km_achieves_sub_millimeter_precision_and_articulation() {
        let report_a = run_5000km_weapon_inspection_showcase().expect("run 5000km showcase A");
        let report_b = run_5000km_weapon_inspection_showcase().expect("run 5000km showcase B");

        // Bit-exact deterministic replay parity.
        assert_eq!(report_a.sim_world_blake3, report_b.sim_world_blake3);
        assert_eq!(report_a.trajectory_blake3, report_b.trajectory_blake3);
        assert_eq!(report_a.lwc_cell, CellId::new(78_125, 0, -78_125));
        assert_eq!(report_a.target_texture_resolution_px, 8_192);
        assert_eq!(report_a.peak_charging_travel_um, CHARGING_HANDLE_MAX_TRAVEL_UM);
        assert!(report_a.all_frames_near_plane_clear);

        // Sub-millimeter precision strictly < 0.1 mm at 5,000 km LWC!
        assert!(
            report_a.max_camera_relative_error_mm < 0.1,
            "expected < 0.1 mm precision at 5,000 km, got {} mm",
            report_a.max_camera_relative_error_mm
        );
        // Naive absolute f32 cast at 5,000 km exhibits > 100 mm catastrophic quantization jitter!
        assert!(
            report_a.max_naive_f32_error_mm > 100.0,
            "expected naive absolute f32 cast at 5,000 km to exceed 100 mm jitter, got {} mm",
            report_a.max_naive_f32_error_mm
        );
        // Charging handle remains right around 10 cm (100 mm) inspection distance, strictly > 50 mm near plane.
        assert!(report_a.min_charging_handle_depth_mm > 55.0);
        assert!(report_a.max_charging_handle_depth_mm < 145.0);

        // Verify Mat4 rotation basis orthogonality and < 0.1 mm error across ALL 5 sockets at 5,000 km.
        let mut rig = FpsWeaponInspectionRig::new_at_5000km().unwrap();
        let frame = rig.step_inspection(45_000, -30_000, 39_000, 500, 45_000, 1).unwrap();
        let det = frame.charging_handle_camera_relative_mat4.determinant();
        assert!((det - 1.0_f32).abs() < 1e-5, "expected proper rigid rotation det=1, got {det}");
        for (name, &sock_pos) in &frame.socket_world_positions {
            let sock_mat = sock_pos.camera_relative_transform_f32(
                frame.camera_rig.state.resolved_eye,
                INSPECT_BASE_YAW_MICRO_RAD + 45_000,
                -30_000,
            );
            let exact = sock_pos.region_relative_meters_f64(frame.camera_rig.state.resolved_eye);
            let dx = f64::from(sock_mat.w_axis.x) - exact.x;
            let dy = f64::from(sock_mat.w_axis.y) - exact.y;
            let dz = f64::from(sock_mat.w_axis.z) - exact.z;
            let err_mm = DetMath::sqrt_f64(dx * dx + dy * dy + dz * dz) * 1_000.0;
            assert!(
                err_mm < 0.1,
                "socket '{name}' error at 5,000 km exceeded 0.1 mm: {err_mm} mm"
            );
        }
    }

    #[test]
    fn charging_handle_micro_step_250um_is_resolved_jitter_free_at_5000km() {
        let mut rig = FpsWeaponInspectionRig::new_at_5000km().expect("init rig at 5000km");
        let f0 = rig.step_inspection(0, 0, 10_000, 0, 0, 1).expect("step 0");
        // Advance charging handle by exactly 250 μm (0.25 mm) at 5,000 km from world origin!
        let f1 = rig.step_inspection(0, 0, 10_250, 0, 0, 1).expect("step 1");

        // At base yaw (+π/2), local +Z maps to world +X, so camera-relative Mat4 w_axis.x must shift +0.00025 m!
        let dx_m = f64::from(f1.charging_handle_camera_relative_mat4.w_axis.x)
            - f64::from(f0.charging_handle_camera_relative_mat4.w_axis.x);
        let err_mm = (dx_m - 0.000_25_f64).abs() * 1_000.0;
        assert!(
            err_mm < 0.001,
            "expected 0.25 mm charging-handle step to resolve within <0.001 mm at 5,000 km, got {err_mm} mm"
        );

        // Verify out-of-range joint requests are strictly clamped to .asset_spec.ron bounds.
        let clamped = rig
            .step_inspection(0, 0, 999_999, 5_000, 300_000, 2)
            .expect("clamped step");
        assert_eq!(clamped.articulation.charging_travel_um, CHARGING_HANDLE_MAX_TRAVEL_UM);
        assert_eq!(clamped.articulation.latch_angle_millideg, 35_000);
        assert_eq!(clamped.articulation.magazine_tilt_millideg, -30_000);
        assert_eq!(clamped.articulation.selector_angle_millideg, 90_000);
        assert_eq!(clamped.articulation.bolt_locked, 1);

        // PresentationWorld received synced camera-relative render transform strictly via &SimWorldView<'_>.
        let (_, carbine_e, handle_e) = rig.entities();
        let pres_carbine = rig
            .presentation_world()
            .get_render_transform(carbine_e)
            .expect("carbine synced to PresentationWorld");
        let pres_handle = rig
            .presentation_world()
            .get_render_transform(handle_e)
            .expect("charging handle synced to PresentationWorld");
        assert!((pres_carbine.camera_relative_meters.z - (-0.10_f32)).abs() < 1e-6);
        assert!(pres_handle.camera_relative_meters.x > 0.18_f32);
    }
}
