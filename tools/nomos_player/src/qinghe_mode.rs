//! Playable *《清河寨：1122》* Mission 01 (`m01_qinghe_relay`) interactive mode.
//!
//! Drives real `cartridge_tactical_stealth::Mission01Session` at fixed `20 Hz` authoritative ticks,
//! keeps a live synchronized `ResolvedSceneLockfile` for both Metal 3D rendering AND
//! `nomos_mcp::raycast_select_entity`, and builds wall-clipped 3D sentry vision-cone meshes,
//! pulsing objective beacon, and suppressed rifle tracers.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use cartridge_tactical_stealth::campaign::{load_mission_resolved_scene, MissionId};
use cartridge_tactical_stealth::mission::{
    input_bits, AlertState, Mission01Session, SentryRuntimeState, M01_INITIAL_MODERN_ROUNDS,
};
use cartridge_tactical_stealth::vision::{
    compute_floor_cutaway_masks, extract_scene_occluders, is_line_of_sight_occluded, OccluderAabb,
};
use cartridge_tactical_stealth::SentryVisionInterlock;
use glam::{I64Vec3, Mat4, Vec3};
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::SimTransform;
use nomos_input::QuantizedInputFrame;
use nomos_mcp::{raycast_select_entity, DirectorSpatialAnchor};
use nomos_rhi::{
    CasAssetRegistry, DrawUniforms, GeometryVisibilityMask, MetalRtCutawayRoof, PbrMaterialBank,
    SceneCameraView, SceneRenderSnapshot, SongMaterialId, VertexData,
};
use nomos_world_ir::{
    resolve_scene_directory, BoundsUm, IrValue, PrefabColliderSpec, PrefabRef,
    ResolvedEntityRecord, ResolvedSceneLockfile,
};

use crate::camera::{CameraRigMode, QingheCameraController};
use crate::hud::{HudSelectedAnchor, HudState, QingheHudInfo};
use crate::living_world::{
    QingheLivingWorld, StagedDirectorPatch, DEFAULT_QUICKSAVE_REL, TIME_TRAVEL_REWIND_TICKS,
};
use nomos_net::WorldPatchPayload;

/// Number of rays across each sentry's `[-half_fov, +half_fov]` fan (`16` sectors -> `17` rays).
pub const VISION_CONE_SECTORS: usize = 16;

/// Ground-hugging elevation (`8 cm`) for floor-projected 3D sentry sight cones.
const VISION_CONE_Y_UM: i64 = 80_000;

/// Luminous suppressed rifle tracer rendered briefly after firing.
#[derive(Clone, Copy, Debug)]
pub struct ActiveTracer {
    pub start: WorldPos,
    pub end: WorldPos,
    pub frames_remaining: u32,
}

/// Active Spacebar-Pause 3D-SoM raycast selection anchor.
#[derive(Clone, Debug)]
pub struct SelectedAnchorInfo {
    pub anchor: DirectorSpatialAnchor,
    pub entity_name: String,
}

/// Live tactical stealth mission gameplay + 3D visualization state (`M01` / `M02` / `M03`).
pub struct QingheMode {
    pub active_mission: MissionId,
    pub session: Mission01Session,
    pub scene_dir: PathBuf,
    pub base_lockfile: ResolvedSceneLockfile,
    pub live_lockfile: ResolvedSceneLockfile,
    pub base_occluders: Vec<OccluderAabb>,
    pub material_bank: Arc<PbrMaterialBank>,
    pub cas_assets: CasAssetRegistry,
    pub living_world: QingheLivingWorld,
    pub camera: QingheCameraController,
    pub roof_cutaway_active: bool,
    pub paused: bool,
    pub selected_anchor: Option<SelectedAnchorInfo>,
    pub active_tracer: Option<ActiveTracer>,
    pub visual_frame_counter: u64,
    pending_crouch: bool,
    pending_fire: bool,
    pending_takedown: bool,
    pending_interact: bool,
}

impl QingheMode {
    /// Loads `m01_qinghe_relay` from `scene_dir` (falling back to embedded lockfile) and boots Mission 01.
    #[cfg(test)]
    pub fn new(scene_dir: PathBuf) -> Self {
        Self::new_for_mission(MissionId::M01QingheRelay, scene_dir, M01_INITIAL_MODERN_ROUNDS)
    }

    /// Loads any campaign [`MissionId`] from `scene_dir` (falling back to embedded lockfile).
    pub fn new_for_mission(
        mission: MissionId,
        scene_dir: PathBuf,
        initial_rounds: u32,
    ) -> Self {
        let base_lockfile = resolve_scene_directory(&scene_dir)
            .unwrap_or_else(|_| load_mission_resolved_scene(mission));
        let base_occluders = extract_scene_occluders(&base_lockfile);
        let session = Mission01Session::for_mission(mission, &base_lockfile, initial_rounds);
        let repo_root = if std::path::Path::new("shaders/pbr_basic.slang").exists() {
            PathBuf::from(".")
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
        };
        let save_path = repo_root.join(DEFAULT_QUICKSAVE_REL);
        let material_bank = PbrMaterialBank::load_from_dir_or_default(&repo_root.join("assets/materials/song_night"));
        let cas_assets = CasAssetRegistry::load_directory(&repo_root.join("assets/meshes/qinghe_1122"), "cas://qinghe_1122")
            .unwrap_or_default();
        let living_world = QingheLivingWorld::new(mission, &base_lockfile, &session.sim, save_path);
        let live_lockfile = base_lockfile.clone();
        let mut mode = Self {
            active_mission: mission,
            session,
            scene_dir,
            base_lockfile,
            live_lockfile,
            base_occluders,
            material_bank,
            cas_assets,
            living_world,
            camera: QingheCameraController::new(),
            roof_cutaway_active: false,
            paused: false,
            selected_anchor: None,
            active_tracer: None,
            visual_frame_counter: 0,
            pending_crouch: false,
            pending_fire: false,
            pending_takedown: false,
            pending_interact: false,
        };
        mode.sync_live_lockfile();
        mode
    }

    /// Switches live gameplay to `mission` carrying `carried_ammo` conserved modern rounds.
    pub fn switch_mission(&mut self, mission: MissionId, scene_dir: PathBuf, carried_ammo: u32) {
        let base_lockfile = resolve_scene_directory(&scene_dir)
            .unwrap_or_else(|_| load_mission_resolved_scene(mission));
        self.base_occluders = extract_scene_occluders(&base_lockfile);
        self.session = Mission01Session::for_mission(mission, &base_lockfile, carried_ammo);
        self.living_world
            .switch_mission(mission, &base_lockfile, &self.session.sim);
        self.active_mission = mission;
        self.scene_dir = scene_dir;
        self.base_lockfile = base_lockfile;
        self.roof_cutaway_active = false;
        self.paused = false;
        self.selected_anchor = None;
        self.active_tracer = None;
        self.pending_crouch = false;
        self.pending_fire = false;
        self.pending_takedown = false;
        self.pending_interact = false;
        self.sync_live_lockfile();
    }

    /// Advances to the next campaign mission if the current mission's objective is complete,
    /// carrying over the exact conserved rifle ammunition balance.
    pub fn advance_campaign_if_complete(
        &mut self,
        resolve_scene_dir: impl Fn(MissionId) -> PathBuf,
    ) -> Result<Option<MissionId>, String> {
        let outcome = self.session.outcome();
        if !outcome.objective_complete {
            return Err("objective not yet complete".to_owned());
        }
        let next = self
            .living_world
            .campaign
            .record_mission_completion(self.active_mission, &outcome)
            .map_err(|e| format!("campaign ammo conservation error: {e}"))?;
        if let Some(next_mission) = next {
            let carried = self.living_world.campaign.carried_ammo_rounds;
            self.switch_mission(next_mission, resolve_scene_dir(next_mission), carried);
        }
        Ok(next)
    }

    /// Hot-reloads architectural & prop `.ron` files from disk without losing live gameplay state.
    pub fn reload_scene_from_disk(&mut self) -> Result<String, String> {
        let reloaded = resolve_scene_directory(&self.scene_dir).map_err(|e| e.to_string())?;
        self.base_occluders = extract_scene_occluders(&reloaded);
        self.living_world.rebuild_base_nav(&reloaded);
        self.base_lockfile = reloaded;
        self.sync_live_lockfile();
        Ok(format!(
            "SCENE RELOADED ({} ENTITIES)",
            self.live_lockfile.entities.len()
        ))
    }

    /// Resets the current campaign mission back to tick 0 with full conserved loadout.
    pub fn reset(&mut self) {
        self.session = Mission01Session::for_mission(
            self.active_mission,
            &self.base_lockfile,
            M01_INITIAL_MODERN_ROUNDS,
        );
        self.session.occluders = self.base_occluders.clone();
        self.living_world
            .reset(&self.base_lockfile, &self.session.sim);
        self.paused = false;
        self.selected_anchor = None;
        self.active_tracer = None;
        self.pending_crouch = false;
        self.pending_fire = false;
        self.pending_takedown = false;
        self.pending_interact = false;
        self.sync_live_lockfile();
    }

    /// Redirects the `F6` / `F7` quicksave file path (used by tests and `--smoke-living-world`).
    pub fn set_save_path(&mut self, path: PathBuf) {
        self.living_world.set_save_path(path);
    }

    /// Executes `F6` BLAKE3-sealed v3 quicksave.
    pub fn quicksave_v3(&mut self) -> Result<(PathBuf, nomos_core::Tick, [u8; 32]), String> {
        self.living_world.quicksave_v3(&self.session)
    }

    /// Executes `F7` BLAKE3-verified quickload with automatic `v1 -> v2 -> v3` migration.
    pub fn quickload_with_migration(&mut self) -> Result<(u32, usize, nomos_core::Tick, bool), String> {
        let res = self
            .living_world
            .quickload_with_migration(&mut self.session, &self.base_lockfile)?;
        self.selected_anchor = None;
        self.active_tracer = None;
        self.pending_crouch = false;
        self.pending_fire = false;
        self.pending_takedown = false;
        self.pending_interact = false;
        self.sync_live_lockfile();
        Ok(res)
    }

    /// Executes `F8` deterministic time-travel rewind by `rewind_ticks` ticks.
    pub fn rewind_time_travel(
        &mut self,
        rewind_ticks: u64,
    ) -> Result<(nomos_core::Tick, nomos_core::Tick, u64, [u8; 32]), String> {
        let res = self
            .living_world
            .rewind_ticks(&mut self.session, &self.base_occluders, rewind_ticks)?;
        self.active_tracer = None;
        self.sync_live_lockfile();
        Ok(res)
    }

    /// Executes `F8` default 60-tick rewind.
    #[allow(dead_code)]
    pub fn rewind_default(
        &mut self,
    ) -> Result<(nomos_core::Tick, nomos_core::Tick, u64, [u8; 32]), String> {
        self.rewind_time_travel(TIME_TRAVEL_REWIND_TICKS)
    }

    /// Executes `F9` `CaMeL` 4-Gate Server-Authoritative AI Director proposal (`T + 30`).
    pub fn trigger_ai_director_event(&mut self) -> Result<(StagedDirectorPatch, String), String> {
        self.living_world.trigger_ai_director_proposal(&self.session)
    }

    pub fn queue_crouch_toggle(&mut self) {
        self.pending_crouch = true;
    }

    pub fn queue_fire_suppressed(&mut self) {
        self.pending_fire = true;
    }

    pub fn queue_silent_takedown(&mut self) {
        self.pending_takedown = true;
    }

    pub fn queue_interact(&mut self) {
        self.pending_interact = true;
    }

    /// Toggles presentation-only Roof Cutaway (`ROOF_CUTAWAY_NO_LEAK`) without mutating `SimWorld`.
    pub fn toggle_roof_cutaway(&mut self) {
        self.roof_cutaway_active = !self.roof_cutaway_active;
        self.session.active_cutaway_floor = u16::from(self.roof_cutaway_active);
        self.session.floor_visibility_masks =
            compute_floor_cutaway_masks(self.session.active_cutaway_floor, 1);
    }

    /// Toggles `Space` simulation pause / 3D-SoM Director Raycast Anchor Mode.
    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }

    /// Switches universal camera rig (`1`..`4`).
    pub fn switch_camera_rig(&mut self, rig: CameraRigMode) {
        let tf = self.session.scout_transform();
        let crouched = self.session.scout_state().crouched == 1;
        self.camera
            .switch_mode(rig, tf.position, tf.yaw_micro_rad, crouched);
    }

    /// Steps one authoritative `20 Hz` simulation tick with quantized movement input.
    ///
    /// Returns a toast string if a staged `T + 30` AI Director patch activated on this tick.
    pub fn step_sim_tick(&mut self, move_x_permille: i16, move_z_permille: i16) -> Option<String> {
        if self.paused {
            return None;
        }
        let mut mask = 0_u32;
        if self.pending_crouch {
            mask |= input_bits::CROUCH_TOGGLE;
            self.pending_crouch = false;
        }
        if self.pending_fire {
            mask |= input_bits::FIRE_SUPPRESSED;
            self.pending_fire = false;
        }
        if self.pending_takedown {
            mask |= input_bits::SILENT_TAKEDOWN;
            self.pending_takedown = false;
        }
        if self.pending_interact {
            mask |= input_bits::INTERACT_OBJECTIVE;
            self.pending_interact = false;
        }

        let ammo_before = self.session.scout_ammo().current_rounds;
        let frame = QuantizedInputFrame {
            tick: self.session.sim.tick(),
            move_x_permille,
            move_z_permille,
            aim_yaw_delta_micro_rad: 0,
            aim_pitch_delta_micro_rad: 0,
            action_buttons_mask: mask,
        };
        let _ = self.session.step_frame(frame);
        self.living_world.record_step(frame, &self.session.sim);
        let activated = self
            .living_world
            .activate_due_patches(self.session.sim.tick());
        let activated_toast = if activated.is_empty() {
            None
        } else {
            Some(activated.join(" | "))
        };
        let ammo_after = self.session.scout_ammo().current_rounds;

        if ammo_after < ammo_before {
            let scout_tf = self.session.scout_transform();
            let crouched = self.session.scout_state().crouched == 1;
            let muzzle_y = if crouched { 880_000 } else { 1_320_000 };
            let start = scout_tf
                .position
                .saturating_translate(I64Vec3::new(0, muzzle_y, 0));
            let hit_dist = clip_ray_distance_um(
                scout_tf.position,
                scout_tf.yaw_micro_rad,
                24 * MICROMETERS_PER_METER,
                &self.session.occluders,
            );
            let (sy, cy) = DetMath::sin_cos_f64(f64::from(scout_tf.yaw_micro_rad) * 1e-6_f64);
            let end = start.saturating_translate(I64Vec3::new(
                DetMath::round_f64(-sy * (hit_dist as f64)) as i64,
                0,
                DetMath::round_f64(-cy * (hit_dist as f64)) as i64,
            ));
            self.active_tracer = Some(ActiveTracer {
                start,
                end,
                frames_remaining: 16,
            });
        }

        self.sync_live_lockfile();
        activated_toast
    }

    /// Advances presentation-only render animation timers (objective pulse & tracer fade).
    pub fn tick_visual_frame(&mut self) {
        self.visual_frame_counter = self.visual_frame_counter.wrapping_add(1);
        if let Some(tracer) = self.active_tracer.as_mut() {
            if tracer.frames_remaining > 1 {
                tracer.frames_remaining -= 1;
            } else {
                self.active_tracer = None;
            }
        }
    }

    /// Synchronizes live dynamic scout & sentry transforms into `live_lockfile` so rendering and
    /// `nomos_mcp::raycast_select_entity` share 100% identical world-space bounds.
    pub fn sync_live_lockfile(&mut self) {
        let mut lock = self.base_lockfile.clone();
        let scout_tf = self.session.scout_transform();
        let scout_state = self.session.scout_state();
        let scout_height_um = if scout_state.crouched == 1 {
            1_100_000
        } else {
            1_800_000
        };

        if let Some(rec) = lock.entities.iter_mut().find(|e| e.id == "vanguard_scout") {
            rec.world_pos = scout_tf.position;
            rec.cell_id = scout_tf.position.cell_id();
            rec.yaw_micro_rad = scout_tf.yaw_micro_rad;
            rec.bounds_um.max_um[1] = scout_height_um;
        }

        for (idx, spec) in self.session.sentries.iter().enumerate() {
            let sentry_ent = self.session.sentry_entities[idx];
            let Some(tf) = self.session.sim.get_component::<SimTransform>(sentry_ent) else {
                continue;
            };
            if self.roof_cutaway_active && tf.position.0.y >= 2_700_000 {
                continue;
            }
            let alive = self
                .session
                .sim
                .get_component::<SentryRuntimeState>(sentry_ent)
                .is_none_or(|r| r.alive == 1);
            let height_um = if alive { 1_800_000 } else { 320_000 };

            if let Some(rec) = lock.entities.iter_mut().find(|e| e.id == spec.id) {
                rec.world_pos = tf.position;
                rec.cell_id = tf.position.cell_id();
                rec.yaw_micro_rad = tf.yaw_micro_rad;
                rec.bounds_um.max_um[1] = height_um;
            } else {
                // Append courtyard patrol sentry cleanly at the end (preserving indices 0..8).
                lock.entities.push(ResolvedEntityRecord {
                    id: spec.id.clone(),
                    prefab: PrefabRef("cas://qinghe_1122/jin_heavy_sentry_v1".to_owned()),
                    world_pos: tf.position,
                    cell_id: tf.position.cell_id(),
                    yaw_micro_rad: tf.yaw_micro_rad,
                    bounds_um: BoundsUm {
                        min_um: [-350_000, 0, -350_000],
                        max_um: [350_000, height_um, 350_000],
                    },
                    merged_fields: BTreeMap::new(),
                    collider: Some(PrefabColliderSpec::Capsule {
                        half_cylinder_height_um: 550_000,
                        radius_um: 350_000,
                    }),
                });
            }
        }

        let mut occs = self.base_occluders.clone();
        for bar in &self.living_world.active_barricades {
            occs.push(bar.to_occluder_aabb());
            lock.entities.push(bar.to_resolved_entity_record());
        }
        self.session.occluders = occs;

        lock.resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&lock.entities);
        self.live_lockfile = lock;
    }

    /// Runs Spacebar-Pause `nomos_mcp::raycast_select_entity` at pixel `(px, py)` against `live_lockfile`.
    pub fn raycast_select_at_pixel(
        &mut self,
        px: f32,
        py: f32,
        viewport_w: u32,
        viewport_h: u32,
        note: &str,
    ) -> Option<SelectedAnchorInfo> {
        let cam = self.current_camera_view();
        let anchor = raycast_select_entity(
            &self.live_lockfile,
            cam.origin,
            cam.target,
            cam.fov_y_rad,
            viewport_w,
            viewport_h,
            px,
            py,
            self.session.sim.tick(),
            note,
        )?;
        let idx = anchor.selected_entity.index as usize;
        let entity_name = self
            .live_lockfile
            .entities
            .get(idx)
            .map_or_else(|| format!("entity_{idx}"), |e| e.id.clone());
        let info = SelectedAnchorInfo {
            anchor,
            entity_name,
        };
        self.selected_anchor = Some(info.clone());
        Some(info)
    }

    /// Current resolved `SceneCameraView` for Mission 01.
    pub fn current_camera_view(&self) -> SceneCameraView {
        let scout_tf = self.session.scout_transform();
        let crouched = self.session.scout_state().crouched == 1;
        self.camera.scene_camera_view(scout_tf.position, crouched)
    }

    /// Builds the full 3D PBR `SceneRenderSnapshot` including static architecture, live actors,
    /// roof cutaway, selection beacon, wall-clipped 3D sentry vision cones, pulsing objective
    /// pillar, and active rifle tracer beam.
    pub fn build_snapshot(&self, width: u32, height: u32) -> (SceneRenderSnapshot, SceneCameraView) {
        let cam = self.current_camera_view();
        let selected_id = self
            .selected_anchor
            .as_ref()
            .map(|s| s.entity_name.as_str());

        let mut snap = SceneRenderSnapshot::from_resolved_scene_with_assets(
            &self.live_lockfile,
            cam,
            width,
            height,
            self.roof_cutaway_active,
            selected_id,
            Some(&self.cas_assets),
            Some(Arc::clone(&self.material_bank)),
        );
        snap.apply_song_cold_night_atmosphere(0.78, 0.016, self.visual_frame_counter as u32);
        let flicker = 0.90_f32
            + 0.10_f32 * DetMath::sin_f32((self.visual_frame_counter as f32) * 0.21 + 0.7);
        let lantern_col = [1.0_f32, 0.50_f32, 0.14_f32];
        let local_to_world_pos = |origin: WorldPos, yaw_micro_rad: i32, off_m: Vec3| -> WorldPos {
            let yaw = (yaw_micro_rad as f64) * 1e-6;
            let (s, c) = DetMath::sin_cos_f64(yaw);
            let wx = (off_m.x as f64) * c + (off_m.z as f64) * s;
            let wz = -(off_m.x as f64) * s + (off_m.z as f64) * c;
            WorldPos::from_micrometers(
                origin.0.x + DetMath::round_f64(wx * 1_000_000.0) as i64,
                origin.0.y + DetMath::round_f64((off_m.y as f64) * 1_000_000.0) as i64,
                origin.0.z + DetMath::round_f64(wz * 1_000_000.0) as i64,
            )
        };

        // 1. Scout directional visor + suppressed rifle silhouette indicator (skipped when .glb loaded)
        let scout_tf = self.session.scout_transform();
        let scout_state = self.session.scout_state();
        let crouched = scout_state.crouched == 1;
        if self.cas_assets.get("cas://qinghe_1122/operative_scout_v1").is_none() {
            let rifle_y = if crouched { 0.78_f32 } else { 1.24_f32 };
            snap.append_world_box(
                cam.origin,
                scout_tf.position,
                scout_tf.yaw_micro_rad,
                Vec3::new(0.10, 0.10, 0.85),
                Vec3::new(0.22, rifle_y, -0.45),
                [0.34, 0.92, 0.90, 1.0],
                [0.72, 0.30, 0.45, SongMaterialId::JinIronLamellar as u32 as f32],
            );
        }

        // 2. Real-time wall-clipped 3D sentry vision cone fans (custom meshes at y = 0.08 m)
        for (idx, &sentry_ent) in self.session.sentry_entities.iter().enumerate() {
            let Some(rt) = self.session.sim.get_component::<SentryRuntimeState>(sentry_ent) else {
                continue;
            };
            if rt.alive == 0 {
                continue;
            }
            let Some(tf) = self.session.sim.get_component::<SimTransform>(sentry_ent) else {
                continue;
            };
            if self.roof_cutaway_active && tf.position.0.y >= 2_700_000 {
                continue;
            }
            let Some(vis) = self
                .session
                .sim
                .get_component::<SentryVisionInterlock>(sentry_ent)
            else {
                continue;
            };

            let alert = AlertState::from_code(rt.alert_state_code);
            let (fill_color, edge_color) = match alert {
                AlertState::Unaware => ([0.14, 0.68, 0.34, 1.0], [0.28, 1.38, 0.66, 1.0]),
                AlertState::Suspicious => ([0.95, 0.62, 0.10, 1.0], [1.78, 1.16, 0.24, 1.0]),
                AlertState::Alarmed => ([0.95, 0.18, 0.14, 1.0], [2.15, 0.36, 0.28, 1.0]),
            };

            // Stagger cone elevation by alert priority & sentry index to eliminate z-fighting
            // where vision cones overlap in the courtyard, keeping higher-alert cones on top.
            let cone_y_um = VISION_CONE_Y_UM
                + (idx as i64) * 18_000
                + match alert {
                    AlertState::Unaware => 0,
                    AlertState::Suspicious => 60_000,
                    AlertState::Alarmed => 120_000,
                };
            let (_fan_verts, rim_verts) = build_sentry_vision_cone_mesh_at_y(
                tf.position,
                tf.yaw_micro_rad,
                vis,
                &self.session.occluders,
                cam.origin,
                VISION_CONE_SECTORS,
                cone_y_um,
            );
            let grid_verts = build_sentry_vision_tactical_grid_at_y(
                tf.position,
                tf.yaw_micro_rad,
                vis,
                &self.session.occluders,
                cam.origin,
                VISION_CONE_SECTORS,
                cone_y_um,
            );
            let identity = Mat4::IDENTITY.to_cols_array_2d();
            // Soft translucent radial gradient fan decal (rendered in HDR alpha-blend pass).
            snap.append_decal_mesh(
                &_fan_verts,
                DrawUniforms {
                    model: identity,
                    base_color: [fill_color[0], fill_color[1], fill_color[2], 0.13],
                    metallic_roughness_mat_id: [0.0, 0.72, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                },
            );
            snap.append_custom_mesh(
                &grid_verts,
                DrawUniforms {
                    model: identity,
                    base_color: fill_color,
                    metallic_roughness_mat_id: [0.0, 0.62, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                },
            );
            snap.append_custom_mesh(
                &rim_verts,
                DrawUniforms {
                    model: identity,
                    base_color: edge_color,
                    metallic_roughness_mat_id: [0.0, 0.35, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                },
            );

            // Warm oiled-paper sentry hand-lantern box (whitebox only) + dynamic patrol light pool + soft halo.
            let _ = idx;
            if self.cas_assets.get("cas://qinghe_1122/jin_heavy_sentry_v1").is_none() {
                snap.append_world_box(
                    cam.origin,
                    tf.position,
                    tf.yaw_micro_rad,
                    Vec3::new(0.20, 0.28, 0.20),
                    Vec3::new(0.0, 1.35, -0.45),
                    [2.45 * flicker, 1.35 * flicker, 0.38 * flicker, 1.0],
                    [0.02, 0.32, 0.80, SongMaterialId::OiledLanternPaper as u32 as f32],
                );
            }
            let hand_light_pos = local_to_world_pos(tf.position, tf.yaw_micro_rad, Vec3::new(-0.28, 1.15, -0.42));
            snap.push_point_light(hand_light_pos, cam.origin, 7.5, lantern_col, 7.2 * flicker);
            snap.push_halo_sprite(hand_light_pos, cam.origin, 0.72, [1.0, 0.56, 0.18], 0.22 * flicker);
        }

        // 3. Pulsing emerald/cyan infiltration objective pillar at relay_gatehouse (0, 0, -18 m)
        let pulse_phase = ((self.visual_frame_counter as f32) * 0.11)
            + ((self.session.sim.tick().0 as f32) * 0.25);
        let pulse = 0.5_f32 + 0.5_f32 * DetMath::sin_f32(pulse_phase);
        let obj_done = scout_state.objective_complete == 1;
        let pillar_color = if obj_done {
            [1.65, 1.45, 0.32, 1.0]
        } else {
            [
                0.14 + pulse * 0.12,
                1.05 + pulse * 0.55,
                0.92 + pulse * 0.48,
                1.0,
            ]
        };
        let pillar_h = 1.95_f32 + pulse * 0.25_f32;
        let pillar_r = 0.11_f32 + pulse * 0.03_f32;
        snap.append_world_box(
            cam.origin,
            self.session.objective_pos,
            0,
            Vec3::new(pillar_r, pillar_h, pillar_r),
            Vec3::new(0.0, pillar_h * 0.5, 0.0),
            pillar_color,
            [0.05, 0.25, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
        );
        let obj_light_pos = local_to_world_pos(self.session.objective_pos, 0, Vec3::new(0.0, 1.8, 0.0));
        let obj_light_col = if obj_done { [1.0, 0.85, 0.28] } else { [0.18, 0.92, 0.86] };
        snap.push_point_light(obj_light_pos, cam.origin, 5.0, obj_light_col, 1.8);
        // Objective ground threshold ring (4 flat bars around 1.4m square)
        for (ox, oz, sx, sz) in [
            (0.0_f32, -1.2_f32, 2.4_f32, 0.12_f32),
            (0.0, 1.2, 2.4, 0.12),
            (-1.2, 0.0, 0.12, 2.4),
            (1.2, 0.0, 0.12, 2.4),
        ] {
            snap.append_world_box(
                cam.origin,
                self.session.objective_pos,
                0,
                Vec3::new(sx, 0.06, sz),
                Vec3::new(ox, 0.05, oz),
                pillar_color,
                [0.05, 0.35, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
            );
        }

        // 4. Brief luminous suppressed rifle tracer beam
        if let Some(tracer) = self.active_tracer {
            let [dx, dy, dz] = tracer.end.delta_um_i128(tracer.start);
            let len_m = DetMath::sqrt_f64(
                ((dx as f64) * 1e-6).powi(2)
                    + ((dy as f64) * 1e-6).powi(2)
                    + ((dz as f64) * 1e-6).powi(2),
            ) as f32;
            if len_m > 0.2 {
                let mid = WorldPos::from_micrometers(
                    (i128::from(tracer.start.0.x) + i128::from(tracer.end.0.x)) as i64 / 2,
                    (i128::from(tracer.start.0.y) + i128::from(tracer.end.0.y)) as i64 / 2,
                    (i128::from(tracer.start.0.z) + i128::from(tracer.end.0.z)) as i64 / 2,
                );
                let yaw = DetMath::round_f64(
                    DetMath::atan2_f64(-(dx as f64), -(dz as f64)) * 1_000_000.0,
                ) as i32;
                snap.append_world_box(
                    cam.origin,
                    mid,
                    yaw,
                    Vec3::new(0.07, 0.07, len_m),
                    Vec3::ZERO,
                    [2.40, 2.10, 0.65, 1.0],
                    [0.0, 0.2, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                );
            }
        }

        // 5. Activated AI Director dynamic tactical barricades (amber/steel structural braces)
        for bar in &self.living_world.active_barricades {
            let cx = (bar.min_um[0] + bar.max_um[0]) / 2;
            let cz = (bar.min_um[2] + bar.max_um[2]) / 2;
            let sx = ((bar.max_um[0] - bar.min_um[0]) as f64 / 1e6) as f32;
            let sy = ((bar.max_um[1] - bar.min_um[1]) as f64 / 1e6) as f32;
            let sz = ((bar.max_um[2] - bar.min_um[2]) as f64 / 1e6) as f32;
            let center = WorldPos::from_micrometers(cx, bar.min_um[1], cz);
            snap.append_world_box(
                cam.origin,
                center,
                0,
                Vec3::new(sx + 0.04, sy, sz + 0.04),
                Vec3::new(0.0, sy * 0.5, 0.0),
                [0.98, 0.92, 0.86, 1.0],
                [0.25, 0.58, -0.85, SongMaterialId::BarricadeTimberSteel as u32 as f32],
            );
            snap.append_world_box(
                cam.origin,
                center,
                0,
                Vec3::new(sx + 0.14, 0.14, sz + 0.14),
                Vec3::new(0.0, sy + 0.07, 0.0),
                [1.45, 0.96, 0.22, 1.0],
                [0.25, 0.40, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
            );
        }

        // 6. Staged T+30 AI Director barricade preview footprint (cyan ground warning frame)
        for staged in &self.living_world.staged_patches {
            if let WorldPatchPayload::SpawnBarricade { min_um, max_um, .. } = &staged.payload {
                let cx = (min_um[0] + max_um[0]) / 2;
                let cz = (min_um[2] + max_um[2]) / 2;
                let sx = ((max_um[0] - min_um[0]) as f64 / 1e6) as f32;
                let sz = ((max_um[2] - min_um[2]) as f64 / 1e6) as f32;
                let center = WorldPos::from_micrometers(cx, min_um[1], cz);
                let rim_col = [0.22, 1.65, 1.85, 1.0];
                for (ox, oz, bx, bz) in [
                    (0.0_f32, -sz * 0.5, sx + 0.16, 0.16),
                    (0.0, sz * 0.5, sx + 0.16, 0.16),
                    (-sx * 0.5, 0.0, 0.16, sz + 0.16),
                    (sx * 0.5, 0.0, 0.16, sz + 0.16),
                ] {
                    snap.append_world_box(
                        cam.origin,
                        center,
                        0,
                        Vec3::new(bx, 0.18, bz),
                        Vec3::new(ox, 0.10, oz),
                        rim_col,
                        [0.05, 0.25, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                    );
                }
                // Corner beacons making staged T+30 deployment unmistakable in top-down & OTS views.
                for (ox, oz) in [
                    (-sx * 0.5, -sz * 0.5),
                    (sx * 0.5, -sz * 0.5),
                    (-sx * 0.5, sz * 0.5),
                    (sx * 0.5, sz * 0.5),
                ] {
                    snap.append_world_box(
                        cam.origin,
                        center,
                        0,
                        Vec3::new(0.20, 0.90, 0.20),
                        Vec3::new(ox, 0.45, oz),
                        rim_col,
                        [0.05, 0.25, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                    );
                }
            }
        }

        // 7. Northern Song architectural silhouette details (corner columns, dougong eaves,
        //    pitched ridge beams 正脊, glowing lantern halos, & 2400K dynamic point lights)
        //    respecting roof cutaway. Skips procedural trims whenever a real .glb asset overrides.
        for rec in &self.live_lockfile.entities {
            let uri = rec.prefab.0.as_str();
            let has_glb = self.cas_assets.get(uri).is_some();
            let size = rec.bounds_um.size_um();
            let sx = (size[0] as f64 / 1e6) as f32;
            let sy = (size[1] as f64 / 1e6) as f32;
            let sz = (size[2] as f64 / 1e6) as f32;
            let timber_dark = [0.85, 0.78, 0.72, 1.0];
            let slate_tile = [0.96, 0.97, 1.00, 1.0];
            let vermilion_trim = [0.96, 0.90, 0.86, 1.0];

            if uri.contains("watchtower") || uri.contains("gatehouse") || uri.contains("granary_hall") {
                if !has_glb {
                    let col_h = if self.roof_cutaway_active {
                        sy.min(2.58)
                    } else {
                        sy
                    };
                    for (cx, cz) in [
                        (-sx * 0.5, -sz * 0.5),
                        (sx * 0.5, -sz * 0.5),
                        (-sx * 0.5, sz * 0.5),
                        (sx * 0.5, sz * 0.5),
                    ] {
                        snap.append_world_box(
                            cam.origin,
                            rec.world_pos,
                            rec.yaw_micro_rad,
                            Vec3::new(0.24, col_h, 0.24),
                            Vec3::new(cx, col_h * 0.5, cz),
                            timber_dark,
                            [0.05, 0.68, -0.85, SongMaterialId::AgedCamphorTimber as u32 as f32],
                        );
                    }

                    // Dougong bracket collar & flared eaves (hidden cleanly during roof cutaway).
                    if !self.roof_cutaway_active {
                        let eave_y = if uri.contains("double_watchtower") {
                            5.98
                        } else {
                            (sy - 0.18).max(2.8)
                        };
                        snap.append_world_box(
                            cam.origin,
                            rec.world_pos,
                            rec.yaw_micro_rad,
                            Vec3::new(sx + 0.65, 0.22, sz + 0.65),
                            Vec3::new(0.0, eave_y, 0.0),
                            vermilion_trim,
                            [0.04, 0.42, -0.85, SongMaterialId::VermilionLacquer as u32 as f32],
                        );
                        if uri.contains("double_watchtower") {
                            snap.append_world_box(
                                cam.origin,
                                rec.world_pos,
                                rec.yaw_micro_rad,
                                Vec3::new(sx + 1.28, 0.18, sz + 1.28),
                                Vec3::new(0.0, sy + 0.03, 0.0),
                                slate_tile,
                                [0.04, 0.54, -0.90, SongMaterialId::SongSlateRoofTile as u32 as f32],
                            );
                        }
                        if uri.contains("gatehouse") || uri.contains("granary_hall") {
                            snap.append_world_box(
                                cam.origin,
                                rec.world_pos,
                                rec.yaw_micro_rad,
                                Vec3::new(sx + 0.90, 0.36, sz + 0.90),
                                Vec3::new(0.0, sy + 0.18, 0.0),
                                slate_tile,
                                [0.04, 0.54, -0.90, SongMaterialId::SongSlateRoofTile as u32 as f32],
                            );
                            snap.append_world_box(
                                cam.origin,
                                rec.world_pos,
                                rec.yaw_micro_rad,
                                Vec3::new(sx + 0.40, 0.38, 0.45),
                                Vec3::new(0.0, sy + 0.52, 0.0),
                                timber_dark,
                                [0.06, 0.55, -0.85, SongMaterialId::SongSlateRoofTile as u32 as f32],
                            );
                        }
                    }
                }

                // Flanking 2400K hanging entrance lanterns on courtyard-facing front (-Z local forward).
                if uri.contains("gatehouse") || uri.contains("granary_hall") {
                    for lx in [-2.8_f32, 2.8_f32] {
                        let off = Vec3::new(lx, 2.45, -sz * 0.5 - 0.42);
                        if !has_glb {
                            snap.append_world_box(
                                cam.origin,
                                rec.world_pos,
                                rec.yaw_micro_rad,
                                Vec3::new(0.32, 0.44, 0.32),
                                off,
                                [3.2 * flicker, 1.62 * flicker, 0.44 * flicker, 1.0],
                                [0.02, 0.34, 0.80, SongMaterialId::OiledLanternPaper as u32 as f32],
                            );
                        }
                        let lpos = local_to_world_pos(rec.world_pos, rec.yaw_micro_rad, off);
                        snap.push_point_light(lpos, cam.origin, 13.5, lantern_col, 16.5 * flicker);
                        snap.push_halo_sprite(lpos, cam.origin, 1.35, [1.0, 0.56, 0.18], 0.34 * flicker);
                    }
                }
                // Warm watchtower brazier housing & firelight on lit watchtowers.
                if uri.contains("watchtower")
                    && matches!(rec.merged_fields.get("torch_lit"), Some(IrValue::Bool(true)))
                {
                    let boff = Vec3::new(-sx * 0.35, sy + 0.18, 0.0);
                    if !self.roof_cutaway_active {
                        if !has_glb {
                            snap.append_world_box(
                                cam.origin,
                                rec.world_pos,
                                rec.yaw_micro_rad,
                                Vec3::new(0.52, 0.36, 0.52),
                                boff,
                                [2.8 * flicker, 1.18 * flicker, 0.24 * flicker, 1.0],
                                [0.08, 0.55, 0.72, SongMaterialId::CharredBrazierEmber as u32 as f32],
                            );
                        }
                        let bpos = local_to_world_pos(rec.world_pos, rec.yaw_micro_rad, Vec3::new(-sx * 0.35, sy + 0.70, 0.0));
                        snap.push_point_light(bpos, cam.origin, 14.5, lantern_col, 18.0 * flicker);
                        snap.push_halo_sprite(bpos, cam.origin, 1.75, [1.0, 0.44, 0.10], 0.46 * flicker);
                    }
                }
            } else if uri.contains("granary_roof") && !self.roof_cutaway_active && !has_glb {
                snap.append_world_box(
                    cam.origin,
                    rec.world_pos,
                    rec.yaw_micro_rad,
                    Vec3::new(sx + 0.30, 0.32, 0.42),
                    Vec3::new(0.0, sy + 0.14, 0.0),
                    slate_tile,
                    [0.06, 0.55, -0.88, SongMaterialId::SongSlateRoofTile as u32 as f32],
                );
            } else if uri.contains("oil_lantern")
                && matches!(rec.merged_fields.get("lit"), Some(IrValue::Bool(true)))
                && !(self.roof_cutaway_active && rec.world_pos.0.y >= 2_700_000)
            {
                let glow_pulse = 0.85_f32
                    + 0.15_f32 * DetMath::sin_f32((self.visual_frame_counter as f32) * 0.18);
                if !has_glb {
                    snap.append_world_box(
                        cam.origin,
                        rec.world_pos,
                        0,
                        Vec3::new(0.42, 0.42, 0.42),
                        Vec3::ZERO,
                        [3.1 * glow_pulse, 1.55 * glow_pulse, 0.42 * glow_pulse, 1.0],
                        [0.02, 0.28, 0.80, SongMaterialId::OiledLanternPaper as u32 as f32],
                    );
                }
                snap.push_point_light(rec.world_pos, cam.origin, 13.0, lantern_col, 15.5 * glow_pulse);
                snap.push_halo_sprite(rec.world_pos, cam.origin, 1.20, [1.0, 0.56, 0.18], 0.32 * glow_pulse);
            }
        }

        // 8. Pure-presentation courtyard dressing, outer horizon terrain & Northern Song props
        //    (strictly downstream of SimWorld — zero mutation of scene.resolved.ron or BLAKE3 parity).
        if self.active_mission == MissionId::M01QingheRelay {
            append_m01_courtyard_dressing(&mut snap, &self.cas_assets, cam.origin, flicker);
            if self.roof_cutaway_active {
                // Soft warm interior fill illuminating both sculpted East/West cutaway rooms.
                let interior_fill = WorldPos::from_micrometers(0, 1_850_000, -19_850_000);
                snap.push_point_light(interior_fill, cam.origin, 8.6, [1.0, 0.62, 0.26], 8.2 * flicker);
                snap.push_halo_sprite(
                    WorldPos::from_micrometers(2_850_000, 1_920_000, -19_950_000),
                    cam.origin,
                    0.95,
                    [1.0, 0.56, 0.18],
                    0.30 * flicker,
                );
            }
        }

        (snap, cam)
    }

    /// Computes hardware BVH `ROOF_CUTAWAY_NO_LEAK` (`mask = 0x02`) roof slabs in camera-relative
    /// coordinates for every removed architectural upper story (`relay_gatehouse`,
    /// `watchtower_east`, `perimeter_wall_west`) when `roof_cutaway_active == true`.
    ///
    /// Primary camera rays (`mask = 0x01`) ignore these slabs so the courtyard & gatehouse
    /// interior remain unobstructed, while Apple Metal 4 & Vulkan 1.4 hardware shadow & 1-bounce
    /// GI rays (`mask = 0x02`) still hit them at their full original height (zero indoor light leak).
    pub fn build_cutaway_roof_boxes(&self, camera_origin: WorldPos) -> Vec<MetalRtCutawayRoof> {
        if !self.roof_cutaway_active {
            return Vec::new();
        }
        const CUTAWAY_SLICE_Y_M: f32 = 2.6;
        // Clear the 0.08 m amber cutaway slice rim (2.60..2.68 m) by 1 cm to avoid coplanar
        // shadow self-intersection on sliced lower stubs.
        const SLICED_CAP_MIN_Y_M: f32 = 2.69;

        let mut roofs = Vec::new();
        for rec in &self.live_lockfile.entities {
            let hidden_by_cutaway = matches!(
                rec.merged_fields.get("cutaway_layer"),
                Some(IrValue::Int(layer)) if *layer > 0
            ) || rec.id.to_ascii_lowercase().contains("roof");

            let min_y_m = (rec.bounds_um.min_um[1] as f64 / 1e6) as f32;
            let max_y_m = (rec.bounds_um.max_um[1] as f64 / 1e6) as f32;
            let sliced_upper = !hidden_by_cutaway
                && rec.bounds_um.max_um[1] > 2_800_000
                && min_y_m < 2.55;

            if !hidden_by_cutaway && !sliced_upper {
                continue;
            }

            let size = rec.bounds_um.size_um();
            let sx = (size[0].max(100_000) as f64 / 1e6) as f32;
            let sz = (size[2].max(100_000) as f64 / 1e6) as f32;
            let cx = ((rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) as f64 / 2e6) as f32;
            let cz = ((rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) as f64 / 2e6) as f32;

            let (slab_min_y, slab_max_y) = if sliced_upper {
                (SLICED_CAP_MIN_Y_M.min(max_y_m - 0.10), max_y_m)
            } else if min_y_m < 2.55 && max_y_m > 2.8 {
                (CUTAWAY_SLICE_Y_M, max_y_m)
            } else {
                (min_y_m, max_y_m)
            };
            let sy = (slab_max_y - slab_min_y).max(0.15);
            let cy = (slab_min_y + slab_max_y) * 0.5;

            let base_tf =
                rec.world_pos
                    .camera_relative_transform_f32(camera_origin, rec.yaw_micro_rad, 0);
            let model = base_tf
                * Mat4::from_translation(Vec3::new(cx, cy, cz))
                * Mat4::from_scale(Vec3::new(sx, sy, sz));

            roofs.push(MetalRtCutawayRoof {
                model: model.to_cols_array_2d(),
                base_color: classify_cutaway_roof_color(rec),
                visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
            });
        }
        roofs
    }

    /// Builds the HUD state snapshot for the current Mission 01 frame.
    pub fn build_hud_state(
        &self,
        fps: u32,
        toast: Option<String>,
        cursor_norm: Option<(f32, f32)>,
        rt_mode_active: bool,
        rt_badge_label: Option<&'static str>,
    ) -> HudState {
        let ammo = self.session.scout_ammo();
        let state = self.session.scout_state();
        let tf = self.session.scout_transform();
        let sentries_alive = self
            .session
            .sentry_entities
            .iter()
            .filter(|&&e| {
                self.session
                    .sim
                    .get_component::<SentryRuntimeState>(e)
                    .is_some_and(|r| r.alive == 1)
            })
            .count();

        let selected_anchor = self.selected_anchor.as_ref().map(|s| HudSelectedAnchor {
            badge_id: s.anchor.selected_som_badge_id,
            entity_name: s.entity_name.clone(),
            hit_pos_m: [
                (s.anchor.hit_world_pos.0.x as f64) * 1e-6,
                (s.anchor.hit_world_pos.0.y as f64) * 1e-6,
                (s.anchor.hit_world_pos.0.z as f64) * 1e-6,
            ],
        });

        let crosshair_norm = if self.paused {
            cursor_norm.or(Some((0.5, 0.5)))
        } else if matches!(
            self.camera.mode,
            CameraRigMode::OverTheShoulder | CameraRigMode::FirstPerson
        ) {
            Some((0.5, 0.5))
        } else {
            None
        };

        HudState {
            cartridge_badge: self.active_mission.hud_badge().to_owned(),
            tick: self.session.sim.tick().0,
            fps,
            camera_rig_label: self.camera.mode.label(),
            rt_mode_active,
            rt_badge_label,
            qinghe: Some(QingheHudInfo {
                ammo_current: ammo.current_rounds,
                ammo_cap: ammo.initial_supply_cap.max(M01_INITIAL_MODERN_ROUNDS),
                crouched: state.crouched == 1,
                alert_state: AlertState::from_code(state.alert_state_code),
                roof_cutaway: self.roof_cutaway_active,
                objective_complete: state.objective_complete == 1,
                sentries_alive,
                sentries_total: self.session.sentry_entities.len(),
                living_world_status: self.living_world.hud_status_pill(self.session.sim.tick()),
            }),
            fps_rifle: None,
            fps_warhorse: None,
            paused: self.paused,
            selected_anchor,
            world_pos_m: [
                (tf.position.0.x as f64) * 1e-6,
                (tf.position.0.y as f64) * 1e-6,
                (tf.position.0.z as f64) * 1e-6,
            ],
            cell_id: tf.position.cell_id(),
            toast,
            crosshair_norm,
        }
    }
}

/// Binary-searches the exact unobstructed horizontal ray length in micrometers (`[0, max_range_um]`)
/// against `occluders` using `is_line_of_sight_occluded` (12 iterations -> `< 5 mm` precision).
pub fn clip_ray_distance_um(
    sentry_pos: WorldPos,
    ray_yaw_micro_rad: i32,
    max_range_um: i64,
    occluders: &[OccluderAabb],
) -> i64 {
    if max_range_um <= 0 {
        return 0;
    }
    let (sy, cy) = DetMath::sin_cos_f64(f64::from(ray_yaw_micro_rad) * 1e-6_f64);
    let sample_end = |dist_um: i64| -> WorldPos {
        let d = dist_um as f64;
        let dx = DetMath::round_f64(-sy * d) as i64;
        let dz = DetMath::round_f64(-cy * d) as i64;
        // Project onto ground courtyard elevation (y = 0) so watchtower archer cones clip cleanly against walls/crates.
        WorldPos::from_micrometers(
            sentry_pos.0.x.saturating_add(dx),
            0,
            sentry_pos.0.z.saturating_add(dz),
        )
    };

    if !is_line_of_sight_occluded(sentry_pos, sample_end(max_range_um), occluders) {
        return max_range_um;
    }

    let mut lo = 0_i64;
    let mut hi = max_range_um;
    for _ in 0..12 {
        let mid = lo + (hi - lo) / 2;
        if is_line_of_sight_occluded(sentry_pos, sample_end(mid), occluders) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// Builds a wall-clipped floor-hugging 3D vision cone fan (`fan_verts`) plus bright perimeter
/// edge strips (`rim_verts`) in camera-relative meters (`+Y` upward CCW winding) at default height.
#[cfg(test)]
pub fn build_sentry_vision_cone_mesh(
    sentry_pos: WorldPos,
    sentry_yaw_micro_rad: i32,
    vision: SentryVisionInterlock,
    occluders: &[OccluderAabb],
    camera_origin: WorldPos,
    sectors: usize,
) -> (Vec<VertexData>, Vec<VertexData>) {
    build_sentry_vision_cone_mesh_at_y(
        sentry_pos,
        sentry_yaw_micro_rad,
        vision,
        occluders,
        camera_origin,
        sectors,
        VISION_CONE_Y_UM,
    )
}

/// Builds a wall-clipped 3D vision cone fan at explicit elevation `cone_y_um` (`+Y` upward CCW).
pub fn build_sentry_vision_cone_mesh_at_y(
    sentry_pos: WorldPos,
    sentry_yaw_micro_rad: i32,
    vision: SentryVisionInterlock,
    occluders: &[OccluderAabb],
    camera_origin: WorldPos,
    sectors: usize,
    cone_y_um: i64,
) -> (Vec<VertexData>, Vec<VertexData>) {
    let sectors = sectors.max(4);
    let origin_world = WorldPos::from_micrometers(sentry_pos.0.x, cone_y_um, sentry_pos.0.z);
    let origin_rel = origin_world.camera_relative_meters_f32(camera_origin);

    let mut endpoints_rel = Vec::with_capacity(sectors + 1);
    let half_fov = i64::from(vision.half_fov_micro_rad);

    for i in 0..=sectors {
        let frac = (i as f64) / (sectors as f64);
        let angle_offset = DetMath::round_f64((-1.0 + 2.0 * frac) * (half_fov as f64)) as i64;
        let ray_yaw = (i64::from(sentry_yaw_micro_rad) + angle_offset) as i32;
        let clipped_um =
            clip_ray_distance_um(sentry_pos, ray_yaw, vision.sight_range_um, occluders);
        let (sy, cy) = DetMath::sin_cos_f64(f64::from(ray_yaw) * 1e-6_f64);
        let end_world = WorldPos::from_micrometers(
            sentry_pos
                .0
                .x
                .saturating_add(DetMath::round_f64(-sy * (clipped_um as f64)) as i64),
            cone_y_um,
            sentry_pos
                .0
                .z
                .saturating_add(DetMath::round_f64(-cy * (clipped_um as f64)) as i64),
        );
        endpoints_rel.push(end_world.camera_relative_meters_f32(camera_origin));
    }

    let mut fan_verts = Vec::with_capacity(sectors * 3);
    let mut rim_verts = Vec::with_capacity((sectors + 2) * 6);

    let push_up_tri = |out: &mut Vec<VertexData>, a: Vec3, b: Vec3, c: Vec3, aa: f32, ab: f32, ac: f32| {
        let n = (b - a).cross(c - a);
        let (v1, v2, a1, a2) = if n.y >= 0.0 { (b, c, ab, ac) } else { (c, b, ac, ab) };
        for (p, uv, alpha) in [(a, [0.5, 0.5], aa), (v1, [1.0, 0.0], a1), (v2, [0.0, 1.0], a2)] {
            out.push(VertexData {
                pos_u: [p.x, p.y, p.z, uv[0]],
                norm_v: [0.0, 1.0, 0.0, uv[1]],
                color_ao: [1.0, 0.0, 0.0, alpha],
            });
        }
    };

    let push_edge_ribbon = |out: &mut Vec<VertexData>, p0: Vec3, p1: Vec3, half_w: f32| {
        let dir = Vec3::new(p1.x - p0.x, 0.0, p1.z - p0.z);
        let len = DetMath::sqrt_f32(dir.x * dir.x + dir.z * dir.z);
        if len < 1e-4 {
            return;
        }
        let perp = Vec3::new(-dir.z / len * half_w, 0.0, dir.x / len * half_w);
        let lift = Vec3::new(0.0, 0.015, 0.0);
        let a = p0 + lift - perp;
        let b = p0 + lift + perp;
        let c = p1 + lift + perp;
        let d = p1 + lift - perp;
        push_up_tri(out, a, b, c, 1.0, 1.0, 1.0);
        push_up_tri(out, a, c, d, 1.0, 1.0, 1.0);
    };

    for i in 0..sectors {
        let p0 = endpoints_rel[i];
        let p1 = endpoints_rel[i + 1];
        push_up_tri(&mut fan_verts, origin_rel, p0, p1, 0.90, 0.24, 0.24);
        push_edge_ribbon(&mut rim_verts, p0, p1, 0.065);
    }

    // Left and right radial boundary edges
    if let (Some(&first), Some(&last)) = (endpoints_rel.first(), endpoints_rel.last()) {
        push_edge_ribbon(&mut rim_verts, origin_rel, first, 0.065);
        push_edge_ribbon(&mut rim_verts, origin_rel, last, 0.065);
    }

    (fan_verts, rim_verts)
}

/// Builds a crisp non-occluding tactical scan grid (two concentric range arcs at `38%` / `72%`
/// and three radial spokes) over a sentry's wall-clipped sight fan so wet flagstones and lantern
/// pools remain visible beneath the stealth overlay.
pub fn build_sentry_vision_tactical_grid_at_y(
    sentry_pos: WorldPos,
    sentry_yaw_micro_rad: i32,
    vision: SentryVisionInterlock,
    occluders: &[OccluderAabb],
    camera_origin: WorldPos,
    sectors: usize,
    cone_y_um: i64,
) -> Vec<VertexData> {
    let sectors = sectors.max(4);
    let origin_world = WorldPos::from_micrometers(sentry_pos.0.x, cone_y_um, sentry_pos.0.z);
    let origin_rel = origin_world.camera_relative_meters_f32(camera_origin);
    let half_fov = i64::from(vision.half_fov_micro_rad);

    let mut endpoints_rel = Vec::with_capacity(sectors + 1);
    for i in 0..=sectors {
        let frac = (i as f64) / (sectors as f64);
        let angle_offset = DetMath::round_f64((-1.0 + 2.0 * frac) * (half_fov as f64)) as i64;
        let ray_yaw = (i64::from(sentry_yaw_micro_rad) + angle_offset) as i32;
        let clipped_um =
            clip_ray_distance_um(sentry_pos, ray_yaw, vision.sight_range_um, occluders);
        let (sy, cy) = DetMath::sin_cos_f64(f64::from(ray_yaw) * 1e-6_f64);
        let end_world = WorldPos::from_micrometers(
            sentry_pos
                .0
                .x
                .saturating_add(DetMath::round_f64(-sy * (clipped_um as f64)) as i64),
            cone_y_um,
            sentry_pos
                .0
                .z
                .saturating_add(DetMath::round_f64(-cy * (clipped_um as f64)) as i64),
        );
        endpoints_rel.push(end_world.camera_relative_meters_f32(camera_origin));
    }

    let mut grid_verts = Vec::with_capacity((sectors * 2 + 3) * 6);
    let push_up_tri = |out: &mut Vec<VertexData>, a: Vec3, b: Vec3, c: Vec3| {
        let n = (b - a).cross(c - a);
        let (v1, v2) = if n.y >= 0.0 { (b, c) } else { (c, b) };
        for (p, uv) in [(a, [0.5, 0.5]), (v1, [1.0, 0.0]), (v2, [0.0, 1.0])] {
            out.push(VertexData {
                pos_u: [p.x, p.y, p.z, uv[0]],
                norm_v: [0.0, 1.0, 0.0, uv[1]],
                color_ao: [1.0, 0.0, 0.0, 1.0],
            });
        }
    };
    let push_edge_ribbon = |out: &mut Vec<VertexData>, p0: Vec3, p1: Vec3, half_w: f32| {
        let dir = Vec3::new(p1.x - p0.x, 0.0, p1.z - p0.z);
        let len = DetMath::sqrt_f32(dir.x * dir.x + dir.z * dir.z);
        if len < 1e-4 {
            return;
        }
        let perp = Vec3::new(-dir.z / len * half_w, 0.0, dir.x / len * half_w);
        let lift = Vec3::new(0.0, 0.01, 0.0);
        let a = p0 + lift - perp;
        let b = p0 + lift + perp;
        let c = p1 + lift + perp;
        let d = p1 + lift - perp;
        push_up_tri(out, a, b, c);
        push_up_tri(out, a, c, d);
    };

    for scale in [0.38_f32, 0.72_f32] {
        for i in 0..sectors {
            let p0 = origin_rel + (endpoints_rel[i] - origin_rel) * scale;
            let p1 = origin_rel + (endpoints_rel[i + 1] - origin_rel) * scale;
            push_edge_ribbon(&mut grid_verts, p0, p1, 0.035);
        }
    }
    for spoke in [sectors / 4, sectors / 2, (sectors * 3) / 4] {
        if let Some(&end) = endpoints_rel.get(spoke) {
            push_edge_ribbon(&mut grid_verts, origin_rel, end, 0.035);
        }
    }
    grid_verts
}

fn classify_cutaway_roof_color(rec: &ResolvedEntityRecord) -> [f32; 4] {
    let uri = rec.prefab.0.as_str();
    let is_lit = matches!(rec.merged_fields.get("torch_lit"), Some(IrValue::Bool(true)));
    if uri.contains("gatehouse") {
        [0.46, 0.33, 0.23, 1.0]
    } else if uri.contains("watchtower") {
        let warm = if is_lit { 1.15 } else { 0.85 };
        [0.52 * warm, 0.38 * warm, 0.24 * warm, 1.0]
    } else if uri.contains("wall") {
        [0.58, 0.54, 0.46, 1.0]
    } else {
        [0.50, 0.42, 0.34, 1.0]
    }
}

/// Pure-presentation Northern Song courtyard set dressing & outer horizon framing for M01.
/// Strictly downstream of `SimWorld`: zero mutation of `scene.resolved.ron` or gameplay physics.
fn append_m01_courtyard_dressing(
    snap: &mut SceneRenderSnapshot,
    assets: &CasAssetRegistry,
    camera_origin: WorldPos,
    flicker: f32,
) {
    // 1. Vast outer damp nocturnal earth skirt hiding the floating terrace edge into horizon mist.
    snap.append_world_box(
        camera_origin,
        WorldPos::from_micrometers(0, -240_000, -10 * MICROMETERS_PER_METER),
        0,
        Vec3::new(150.0, 0.2, 150.0),
        Vec3::ZERO,
        [0.24, 0.26, 0.28, 1.0],
        [0.0, 0.94, -0.92, SongMaterialId::RammedEarthLime as u32 as f32],
    );
    // Low carved limestone perimeter terrace curbing framing the courtyard flagstones.
    for (cx, cz, sx, sz) in [
        (0.0_f32, -31.0_f32, 42.4_f32, 0.45_f32),
        (0.0, 11.0, 42.4, 0.45),
        (-21.0, -10.0, 0.45, 42.4),
        (21.0, -10.0, 0.45, 42.4),
    ] {
        snap.append_world_box(
            camera_origin,
            WorldPos::from_micrometers((cx * 1e6) as i64, 10_000, (cz * 1e6) as i64),
            0,
            Vec3::new(sx, 0.16, sz),
            Vec3::ZERO,
            [0.82, 0.84, 0.86, 1.0],
            [0.0, 0.82, -0.90, SongMaterialId::CarvedLimestone as u32 as f32],
        );
    }

    // 2. Curated Northern Song prop placements (strictly outside KeepClearWalkway gameplay paths).
    let props: &[(&str, f32, f32, i32, f32)] = &[
        ("cas://qinghe_1122/song_stone_steps_v1", 0.0, -17.35, 3_141_593, 1.0),
        ("cas://qinghe_1122/song_wine_jar_cluster_v1", -4.45, -16.95, 250_000, 1.0),
        ("cas://qinghe_1122/song_grain_sack_stack_v1", 4.35, -16.85, -350_000, 1.0),
        ("cas://qinghe_1122/song_banner_pole_v1", -5.95, -17.40, 180_000, 1.0),
        ("cas://qinghe_1122/song_banner_pole_v1", 7.85, -14.80, -240_000, 1.0),
        ("cas://qinghe_1122/song_wooden_cart_v1", -10.8, -8.5, 420_000, 1.0),
        ("cas://qinghe_1122/song_hitching_post_v1", -10.4, -16.2, 0, 1.0),
        ("cas://qinghe_1122/song_stone_lantern_v1", -2.9, -1.6, 200_000, 1.0),
        ("cas://qinghe_1122/song_barricade_chevaux_v1", -12.6, -2.5, 650_000, 1.0),
        ("cas://qinghe_1122/song_barricade_chevaux_v1", 12.2, -3.2, -550_000, 1.0),
        ("cas://qinghe_1122/song_pine_tree_v1", -14.5, -22.5, 400_000, 1.08),
        ("cas://qinghe_1122/song_pine_tree_v1", -14.2, -10.5, 1_900_000, 0.96),
        ("cas://qinghe_1122/song_pine_tree_v1", 14.2, -21.8, -1_200_000, 1.12),
        ("cas://qinghe_1122/song_pine_tree_v1", 14.8, -7.2, 2_400_000, 1.02),
        ("cas://qinghe_1122/song_pine_tree_v1", -8.5, -26.5, 800_000, 1.25),
        ("cas://qinghe_1122/song_pine_tree_v1", 8.2, -26.0, -700_000, 1.22),
        ("cas://qinghe_1122/song_pine_tree_v1", 1.2, -28.2, 1_450_000, 1.32),
        ("cas://qinghe_1122/song_bamboo_clump_v1", -11.4, -14.2, 300_000, 1.0),
        ("cas://qinghe_1122/song_bamboo_clump_v1", 12.6, -16.8, -1_100_000, 1.05),
        ("cas://qinghe_1122/song_bamboo_clump_v1", -12.8, 2.5, 950_000, 0.92),
        ("cas://qinghe_1122/song_bamboo_clump_v1", 10.6, 2.8, -450_000, 0.95),
        ("cas://qinghe_1122/song_moss_rock_v1", -13.2, -21.5, 500_000, 1.0),
        ("cas://qinghe_1122/song_moss_rock_v1", 13.4, -20.5, -800_000, 1.15),
        ("cas://qinghe_1122/song_moss_rock_v1", -12.0, -6.5, 1_250_000, 0.9),
        ("cas://qinghe_1122/song_moss_rock_v1", 12.8, -8.0, -350_000, 1.05),
    ];

    let mut glb_ranges: BTreeMap<(&str, usize), (u32, u32)> = BTreeMap::new();
    for &(uri, wx, wz, yaw, scale) in props {
        let Some(asset) = assets.get(uri) else {
            continue;
        };
        let wp = WorldPos::from_micrometers((wx * 1e6) as i64, 0, (wz * 1e6) as i64);
        let model = wp.camera_relative_transform_f32(camera_origin, yaw, 0)
            * Mat4::from_scale(Vec3::splat(scale));
        for (sm_idx, sm) in asset.submeshes.iter().enumerate() {
            let (vstart, vcount) = *glb_ranges.entry((uri, sm_idx)).or_insert_with(|| {
                let start = snap.vertices.len() as u32;
                snap.vertices.extend_from_slice(&sm.vertices);
                (start, sm.vertices.len() as u32)
            });
            if vcount == 0 {
                continue;
            }
            snap.custom_draws.push(nomos_rhi::CustomDrawItem {
                uniforms: DrawUniforms {
                    model: model.to_cols_array_2d(),
                    base_color: sm.base_color,
                    metallic_roughness_mat_id: [sm.metallic, sm.roughness, sm.tex_weight, sm.material_id as f32],
                },
                vertex_start: vstart,
                vertex_count: vcount,
            });
        }
    }

    // Soft warm foreground stone-lantern light & volumetric halo framing the scout silhouette.
    let stone_lpos = WorldPos::from_micrometers(-2_900_000, 1_320_000, -1_600_000);
    snap.push_point_light(stone_lpos, camera_origin, 7.6, [1.0, 0.54, 0.16], 6.4 * flicker);
    snap.push_halo_sprite(stone_lpos, camera_origin, 1.30, [1.0, 0.56, 0.18], 0.44 * flicker);
}
