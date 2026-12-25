//! Playable Mission 01 (*《清河驿夜袭》*) Deterministic Simulation Loop.
//!
//! Drives a full `SimWorld` + one-way `PresentationWorld` tactical stealth session exclusively
//! from `&[QuantizedInputFrame]` (`nomos_input`), covering:
//! - Quantized movement with solid `m01_qinghe_relay` AABB sliding collision.
//! - Crouch / stealth posture toggle (speed & footstep noise trade-off).
//! - Suppressed modern rifle firing enforcing strict L2 [`ModernAmmoStock`] conservation.
//! - Silent close-quarters takedown + [`VisionInterlockGraph`] witness escalation.
//! - Sentry patrol progression, alertness accumulation, roof cutaway presentation masks, and
//!   `relay_gatehouse` infiltration objective completion.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use nomos_core::{math::DetMath, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::{EntityId, PodComponent, PresentationWorld, SimTransform, SimWorld};
use nomos_input::QuantizedInputFrame;
use nomos_rhi::GeometryVisibilityMask;
use nomos_world_ir::normalize_yaw_micro_rad;
use serde::{Deserialize, Serialize};

use crate::verifier_4d::{verify_m01_qinghe_stealth, DEFAULT_TICKS_PER_BUCKET};
use crate::vision::{
    compute_floor_cutaway_masks, extract_scene_occluders, is_line_of_sight_occluded,
    is_point_in_sentry_vision, load_m01_resolved_scene, yaw_micro_rad_from_xz_delta,
    JinSentrySpec, OccluderAabb,
};
use crate::{
    fire_modern_weapon_system, AmmoConservationError, ModernAmmoStock, SentryVisionInterlock,
};

/// Discrete action button bitmask definitions aligned with `assets/m01_controls.input.ron`.
pub mod input_bits {
    /// Bit 0: Toggle crouched stealth posture (rising edge).
    pub const CROUCH_TOGGLE: u32 = 1 << 0;
    /// Bit 1: Fire 1 conserved suppressed modern rifle round (rising edge).
    pub const FIRE_SUPPRESSED: u32 = 1 << 1;
    /// Bit 2: Silent close-quarters takedown (`<= 2.2 m`, 0 rifle ammo, rising edge).
    pub const SILENT_TAKEDOWN: u32 = 1 << 2;
    /// Bit 3: Interact with infiltration objective (auto-triggers on threshold entry too).
    pub const INTERACT_OBJECTIVE: u32 = 1 << 3;
    /// Bit 4: Presentation-only roof cutaway inspection toggle (NEVER mutates `SimWorld`!).
    pub const ROOF_CUTAWAY_TOGGLE: u32 = 1 << 4;

    /// Mask of authoritative simulation buttons (excludes presentation-only bits).
    pub const SIM_AUTHORITATIVE_MASK: u32 =
        CROUCH_TOGGLE | FIRE_SUPPRESSED | SILENT_TAKEDOWN | INTERACT_OBJECTIVE;
}

/// Crouch-walk speed in micrometers per tick (`100,000 μm/tick` = `2.0 m/s` at `20 Hz`).
pub const SCOUT_CROUCH_SPEED_UM_PER_TICK: i64 = 100_000;

/// Standing jog speed in micrometers per tick (`200,000 μm/tick` = `4.0 m/s` at `20 Hz`).
pub const SCOUT_STAND_SPEED_UM_PER_TICK: i64 = 200_000;

/// Scout capsule collision radius (`0.35 m`).
const SCOUT_RADIUS_UM: i64 = 350_000;

/// Default initial modern rifle expedition supply (`30` rounds).
pub const M01_INITIAL_MODERN_ROUNDS: u32 = 30;

/// Suppressed rifle effective ballistics range (`24 m`).
const SUPPRESSED_RIFLE_RANGE_UM: i128 = 24 * (MICROMETERS_PER_METER as i128);

/// Horizontal hit cylinder tolerance for suppressed rifle shots (`0.55 m`).
const SUPPRESSED_SHOT_HIT_RADIUS_UM: i128 = 550_000;

/// Silent close-quarters takedown reach (`2.2 m`).
const TAKEDOWN_RANGE_UM: i128 = 2_200_000;

/// Standing footstep hearing radius (`3.5 m`).
const STANDING_FOOTSTEP_NOISE_RANGE_UM: i128 = 3_500_000;

/// Objective completion trigger radius around `relay_gatehouse` threshold `(0, 0, -18 m)`.
const OBJECTIVE_RADIUS_UM: i128 = 1_500_000;

/// Garrison alertness classification derived from peak sentry alertness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AlertState {
    #[default]
    Unaware = 0,
    Suspicious = 1,
    Alarmed = 2,
}

impl AlertState {
    #[inline]
    pub const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Unaware,
            1 => Self::Suspicious,
            _ => Self::Alarmed,
        }
    }

    #[inline]
    pub const fn from_alertness_permille(permille: u32) -> Self {
        if permille >= 1000 {
            Self::Alarmed
        } else if permille >= 350 {
            Self::Suspicious
        } else {
            Self::Unaware
        }
    }
}

/// Authoritative POD component tracking `vanguard_scout` stealth & mission state (`16` bytes, `align(8)`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ScoutStealthState {
    /// `0` = standing, `1` = crouched silent stealth.
    pub crouched: u8,
    /// `1` once `relay_gatehouse` infiltration threshold is reached.
    pub objective_complete: u8,
    /// Current peak garrison [`AlertState`] code (`0`, `1`, `2`).
    pub alert_state_code: u8,
    /// `1` if scout is active/alive.
    pub alive: u8,
    /// Cumulative neutralized Jin sentries.
    pub sentries_neutralized: u16,
    /// Cumulative garrison alarm escalations triggered.
    pub alerts_triggered: u16,
    /// Current maximum alertness across active sentries (`0..=1000`).
    pub max_alertness_permille: u32,
    /// Previous tick authoritative button mask (for rising-edge triggers).
    pub prev_sim_buttons_mask: u32,
}

impl PodComponent for ScoutStealthState {
    const NAME: &'static str = "cartridge_tactical_stealth::ScoutStealthState";
}

/// Authoritative POD component tracking each Jin sentry's runtime combat/alert status (`16` bytes, `align(8)`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SentryRuntimeState {
    pub sentry_index: u16,
    /// `1` = active patrolling, `0` = neutralized.
    pub alive: u8,
    /// [`AlertState`] code (`0`, `1`, `2`).
    pub alert_state_code: u8,
    /// Continuous alertness accumulation (`0..=1000`).
    pub alertness_permille: u32,
    /// Hit points (`100` full, `0` incapacitated).
    pub hp: u32,
    /// Explicit zero padding for 8-byte alignment parity.
    pub _pad: u32,
}

impl PodComponent for SentryRuntimeState {
    const NAME: &'static str = "cartridge_tactical_stealth::SentryRuntimeState";
}

const _: () = {
    assert!(core::mem::align_of::<ScoutStealthState>() == 8);
    assert!(core::mem::size_of::<ScoutStealthState>() == 16);
    assert!(core::mem::align_of::<SentryRuntimeState>() == 8);
    assert!(core::mem::size_of::<SentryRuntimeState>() == 16);
};

/// Deterministic summary emitted after replaying a Mission 01 input tape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionReplayOutcome {
    pub final_tick: Tick,
    pub objective_complete: bool,
    pub alert_state: AlertState,
    pub remaining_ammo: u32,
    pub sim_blake3: [u8; 32],
}

/// Immutable context needed to deterministically step a detached Mission 01 [`SimWorld`]
/// (e.g. during `nomos_save::TimeTravelRecorder::scrub_to_tick` re-simulation).
#[derive(Clone, Debug)]
pub struct Mission01SimContext {
    pub scout_entity: EntityId,
    pub sentry_entities: Vec<EntityId>,
    pub sentries: Vec<JinSentrySpec>,
    pub occluders: Vec<OccluderAabb>,
    pub objective_pos: WorldPos,
}

impl Mission01SimContext {
    /// Steps `sim` forward by exactly one authoritative tick using `raw_frame`.
    pub fn step_sim_world(
        &self,
        sim: &mut SimWorld,
        raw_frame: QuantizedInputFrame,
    ) -> Result<(), AmmoConservationError> {
        step_mission01_sim_world_ref(
            sim,
            self.scout_entity,
            &self.sentry_entities,
            &self.sentries,
            &self.occluders,
            self.objective_pos,
            raw_frame,
        )
    }
}

fn collides_with_ground_occluder_ref(occluders: &[OccluderAabb], x_um: i64, z_um: i64) -> bool {
    occluders.iter().any(|occ| {
        occ.min_um[1] <= 0
            && occ.max_um[1] > 0
            && occ.contains_xz_expanded_strict(x_um, z_um, SCOUT_RADIUS_UM)
    })
}

fn neutralize_sentry_ref(
    sim: &mut SimWorld,
    sentry_entities: &[EntityId],
    occluders: &[OccluderAabb],
    target_idx: usize,
) {
    let target_ent = sentry_entities[target_idx];
    let Some(target_tf) = sim.get_component::<SimTransform>(target_ent) else {
        return;
    };
    if let Some(mut rt) = sim.get_component::<SentryRuntimeState>(target_ent) {
        rt.alive = 0;
        rt.hp = 0;
        rt.alertness_permille = 0;
        rt.alert_state_code = AlertState::Unaware as u8;
        let _ = sim.insert_component(target_ent, rt);
    }
    if let Some(mut vis) = sim.get_component::<SentryVisionInterlock>(target_ent) {
        vis.alertness_permille = 0;
        let _ = sim.insert_component(target_ent, vis);
    }

    // Vision-Interlock consequence: any living sentry with line-of-sight to the fallen comrade
    // immediately spikes alertness!
    for (obs_idx, &obs_ent) in sentry_entities.iter().enumerate() {
        if obs_idx == target_idx {
            continue;
        }
        let Some(mut obs_rt) = sim.get_component::<SentryRuntimeState>(obs_ent) else {
            continue;
        };
        if obs_rt.alive == 0 {
            continue;
        }
        let Some(obs_tf) = sim.get_component::<SimTransform>(obs_ent) else {
            continue;
        };
        let Some(mut obs_vis) = sim.get_component::<SentryVisionInterlock>(obs_ent) else {
            continue;
        };

        if is_point_in_sentry_vision(
            obs_tf.position,
            obs_tf.yaw_micro_rad,
            obs_vis,
            target_tf.position,
            occluders,
        ) {
            obs_rt.alertness_permille = obs_rt.alertness_permille.saturating_add(550).min(1000);
            obs_rt.alert_state_code =
                AlertState::from_alertness_permille(obs_rt.alertness_permille) as u8;
            obs_vis.alertness_permille = obs_rt.alertness_permille as u16;
            let _ = sim.insert_component(obs_ent, obs_rt);
            let _ = sim.insert_component(obs_ent, obs_vis);
        }
    }
}

fn resolve_suppressed_shot_ref(
    sim: &mut SimWorld,
    sentry_entities: &[EntityId],
    occluders: &[OccluderAabb],
    shooter_pos: WorldPos,
    shooter_yaw_micro_rad: i32,
) -> Option<usize> {
    let (sin_y, cos_y) = DetMath::sin_cos_f64((shooter_yaw_micro_rad as f64) * 1e-6_f64);
    let fwd_x = -sin_y;
    let fwd_z = -cos_y;

    let mut best_hit: Option<(i128, usize)> = None;

    for (idx, &sentry_ent) in sentry_entities.iter().enumerate() {
        let Some(rt) = sim.get_component::<SentryRuntimeState>(sentry_ent) else {
            continue;
        };
        if rt.alive == 0 {
            continue;
        }
        let Some(s_tf) = sim.get_component::<SimTransform>(sentry_ent) else {
            continue;
        };
        let [dx, _, dz] = s_tf.position.delta_um_i128(shooter_pos);
        let along = DetMath::round_f64((dx as f64) * fwd_x + (dz as f64) * fwd_z) as i128;
        if along <= 0 || along > SUPPRESSED_RIFLE_RANGE_UM {
            continue;
        }
        // Perpendicular distance to XZ shot ray: |dx * (-fwd_z) + dz * fwd_x|.
        let perp =
            DetMath::round_f64((dx as f64) * (-fwd_z) + (dz as f64) * fwd_x).abs() as i128;
        if perp > SUPPRESSED_SHOT_HIT_RADIUS_UM {
            continue;
        }
        if is_line_of_sight_occluded(shooter_pos, s_tf.position, occluders) {
            continue;
        }
        if best_hit.is_none_or(|(best_d, _)| along < best_d) {
            best_hit = Some((along, idx));
        }
    }

    if let Some((_, hit_idx)) = best_hit {
        neutralize_sentry_ref(sim, sentry_entities, occluders, hit_idx);
        Some(hit_idx)
    } else {
        None
    }
}

fn resolve_silent_takedown_ref(
    sim: &mut SimWorld,
    sentry_entities: &[EntityId],
    occluders: &[OccluderAabb],
    scout_pos: WorldPos,
) -> Option<usize> {
    let max_sq = TAKEDOWN_RANGE_UM * TAKEDOWN_RANGE_UM;
    let mut best: Option<(i128, usize)> = None;

    for (idx, &sentry_ent) in sentry_entities.iter().enumerate() {
        let Some(rt) = sim.get_component::<SentryRuntimeState>(sentry_ent) else {
            continue;
        };
        if rt.alive == 0 {
            continue;
        }
        let Some(s_tf) = sim.get_component::<SimTransform>(sentry_ent) else {
            continue;
        };
        let [dx, dy, dz] = s_tf.position.delta_um_i128(scout_pos);
        if dy.abs() > 1_500_000 {
            continue;
        }
        let dist_sq = dx * dx + dz * dz;
        if dist_sq <= max_sq
            && !is_line_of_sight_occluded(scout_pos, s_tf.position, occluders)
            && best.is_none_or(|(d, _)| dist_sq < d)
        {
            best = Some((dist_sq, idx));
        }
    }

    if let Some((_, hit_idx)) = best {
        neutralize_sentry_ref(sim, sentry_entities, occluders, hit_idx);
        Some(hit_idx)
    } else {
        None
    }
}

/// Shared zero-allocation authoritative Mission 01 simulation step over any `SimWorld`.
pub fn step_mission01_sim_world_ref(
    sim: &mut SimWorld,
    scout_entity: EntityId,
    sentry_entities: &[EntityId],
    sentries: &[JinSentrySpec],
    occluders: &[OccluderAabb],
    objective_pos: WorldPos,
    raw_frame: QuantizedInputFrame,
) -> Result<(), AmmoConservationError> {
    let frame = raw_frame.sanitized();
    let sim_buttons = frame.action_buttons_mask & input_bits::SIM_AUTHORITATIVE_MASK;

    let mut scout_state = sim
        .get_component::<ScoutStealthState>(scout_entity)
        .expect("scout has ScoutStealthState");
    let mut scout_tf = sim
        .get_component::<SimTransform>(scout_entity)
        .expect("scout has SimTransform");

    let pressed = sim_buttons & !scout_state.prev_sim_buttons_mask;
    scout_state.prev_sim_buttons_mask = sim_buttons;

    // 1. Crouch / stealth posture toggle.
    if (pressed & input_bits::CROUCH_TOGGLE) != 0 {
        scout_state.crouched = u8::from(scout_state.crouched == 0);
    }

    // 2. Deterministic aim yaw/pitch integration.
    scout_tf.yaw_micro_rad = normalize_yaw_micro_rad(
        i64::from(scout_tf.yaw_micro_rad) + i64::from(frame.aim_yaw_delta_micro_rad),
    );
    scout_tf.pitch_micro_rad = scout_tf
        .pitch_micro_rad
        .saturating_add(frame.aim_pitch_delta_micro_rad)
        .clamp(-1_200_000, 1_200_000);

    // 3. Quantized movement with axis-separated solid AABB sliding collision.
    let move_x = i64::from(frame.move_x_permille);
    let move_z = i64::from(frame.move_z_permille);
    let is_moving = move_x != 0 || move_z != 0;

    if is_moving && scout_state.alive == 1 {
        let speed = if scout_state.crouched == 1 {
            SCOUT_CROUCH_SPEED_UM_PER_TICK
        } else {
            SCOUT_STAND_SPEED_UM_PER_TICK
        };
        let mag_sq = (move_x * move_x + move_z * move_z) as f64;
        let mag = DetMath::sqrt_f64(mag_sq);
        let scale = if mag > 1000.0 { 1000.0 / mag } else { 1.0 };

        let step_x =
            DetMath::round_f64((move_x as f64) * scale * (speed as f64) / 1000.0) as i64;
        let step_z =
            DetMath::round_f64((move_z as f64) * scale * (speed as f64) / 1000.0) as i64;

        let cand_x = scout_tf
            .position
            .0
            .x
            .saturating_add(step_x)
            .clamp(-12 * MICROMETERS_PER_METER, 12 * MICROMETERS_PER_METER);
        if !collides_with_ground_occluder_ref(occluders, cand_x, scout_tf.position.0.z) {
            scout_tf.position.0.x = cand_x;
        }

        let cand_z = scout_tf
            .position
            .0
            .z
            .saturating_add(step_z)
            .clamp(-20 * MICROMETERS_PER_METER, 2 * MICROMETERS_PER_METER);
        if !collides_with_ground_occluder_ref(occluders, scout_tf.position.0.x, cand_z) {
            scout_tf.position.0.z = cand_z;
        }

        // If no explicit aim yaw delta was supplied, align scout heading toward movement vector.
        if frame.aim_yaw_delta_micro_rad == 0 {
            scout_tf.yaw_micro_rad =
                yaw_micro_rad_from_xz_delta(i128::from(step_x), i128::from(step_z));
        }
    }

    // Write updated scout transform before weapon/takedown checks.
    let _ = sim.insert_component(scout_entity, scout_tf);

    // 4. Suppressed weapon firing under strict L2 ModernAmmoStock conservation.
    if (pressed & input_bits::FIRE_SUPPRESSED) != 0 && scout_state.alive == 1 {
        let ammo = sim
            .get_component::<ModernAmmoStock>(scout_entity)
            .expect("scout has ModernAmmoStock");
        ammo.verify_conservation_invariant()?;
        if ammo.current_rounds > 0 {
            let updated_ammo = fire_modern_weapon_system(sim, scout_entity, 1)?;
            updated_ammo.verify_conservation_invariant()?;
            if resolve_suppressed_shot_ref(
                sim,
                sentry_entities,
                occluders,
                scout_tf.position,
                scout_tf.yaw_micro_rad,
            )
            .is_some()
            {
                scout_state.sentries_neutralized =
                    scout_state.sentries_neutralized.saturating_add(1);
            }
        }
    }

    // 5. Silent close-quarters takedown (zero ammo expended).
    if (pressed & input_bits::SILENT_TAKEDOWN) != 0
        && scout_state.alive == 1
        && resolve_silent_takedown_ref(sim, sentry_entities, occluders, scout_tf.position).is_some()
    {
        scout_state.sentries_neutralized = scout_state.sentries_neutralized.saturating_add(1);
    }

    // 6. Advance authoritative simulation tick, patrol sentries, and evaluate vision/alertness.
    let next_tick = sim
        .advance_tick()
        .expect("Mission 01 simulation tick overflow");

    let mut max_alertness = 0u32;
    for idx in 0..sentry_entities.len() {
        let sentry_ent = sentry_entities[idx];
        let Some(mut rt) = sim.get_component::<SentryRuntimeState>(sentry_ent) else {
            continue;
        };
        if rt.alive == 0 {
            continue;
        }
        let Some(mut vis) = sim.get_component::<SentryVisionInterlock>(sentry_ent) else {
            continue;
        };

        let (s_pos, s_yaw) = sentries[idx].pose_at_tick(next_tick);
        let _ = sim.insert_component(
            sentry_ent,
            SimTransform {
                position: s_pos,
                yaw_micro_rad: s_yaw,
                pitch_micro_rad: 0,
            },
        );

        let prev_alarmed = rt.alertness_permille >= 1000;
        let spotted =
            is_point_in_sentry_vision(s_pos, s_yaw, vis, scout_tf.position, occluders);

        // Check standing footstep proximity noise (crouching is silent!).
        let [dx, dy, dz] = scout_tf.position.delta_um_i128(s_pos);
        let heard_footsteps = is_moving
            && scout_state.crouched == 0
            && dy.abs() <= 2_000_000
            && (dx * dx + dz * dz)
                <= (STANDING_FOOTSTEP_NOISE_RANGE_UM * STANDING_FOOTSTEP_NOISE_RANGE_UM);

        if spotted {
            let gain = if scout_state.crouched == 1 { 70 } else { 130 };
            rt.alertness_permille = rt.alertness_permille.saturating_add(gain).min(1000);
        } else if heard_footsteps {
            rt.alertness_permille = rt.alertness_permille.saturating_add(45).min(1000);
        } else if rt.alertness_permille > 0 && rt.alertness_permille < 1000 {
            rt.alertness_permille = rt.alertness_permille.saturating_sub(15);
        }

        if !prev_alarmed && rt.alertness_permille >= 1000 {
            scout_state.alerts_triggered = scout_state.alerts_triggered.saturating_add(1);
        }

        rt.alert_state_code = AlertState::from_alertness_permille(rt.alertness_permille) as u8;
        vis.alertness_permille = rt.alertness_permille as u16;
        max_alertness = max_alertness.max(rt.alertness_permille);

        let _ = sim.insert_component(sentry_ent, rt);
        let _ = sim.insert_component(sentry_ent, vis);
    }

    scout_state.max_alertness_permille = max_alertness;
    let current_alert = AlertState::from_alertness_permille(max_alertness);
    scout_state.alert_state_code = scout_state.alert_state_code.max(current_alert as u8);

    // 7. Check relay_gatehouse infiltration objective completion.
    let [ox, _, oz] = scout_tf.position.delta_um_i128(objective_pos);
    if scout_state.alive == 1 && (ox * ox + oz * oz) <= (OBJECTIVE_RADIUS_UM * OBJECTIVE_RADIUS_UM)
    {
        scout_state.objective_complete = 1;
    }

    let _ = sim.insert_component(scout_entity, scout_state);
    Ok(())
}

/// Playable Mission 01 (*《清河驿夜袭》*) session uniting authoritative `SimWorld` and
/// strictly downstream read-only `PresentationWorld`.
pub struct Mission01Session {
    pub sim: SimWorld,
    pub presentation: PresentationWorld,
    pub scout_entity: EntityId,
    pub sentry_entities: Vec<EntityId>,
    pub sentries: Vec<JinSentrySpec>,
    pub occluders: Vec<OccluderAabb>,
    pub objective_pos: WorldPos,
    /// Presentation-only roof cutaway focus floor (never read by `SimWorld`).
    pub active_cutaway_floor: u16,
    /// Presentation-only previous cutaway button state.
    prev_cutaway_pressed: bool,
    /// Presentation-only per-floor cutaway masks (`ROOF_CUTAWAY_NO_LEAK` above active floor).
    pub floor_visibility_masks: BTreeMap<u16, GeometryVisibilityMask>,
}

impl Default for Mission01Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Mission01Session {
    /// Initializes Mission 01 from the embedded `m01_qinghe_relay` resolved scene lockfile.
    pub fn new() -> Self {
        Self::with_initial_ammo(M01_INITIAL_MODERN_ROUNDS)
    }

    /// Initializes Mission 01 with a custom conserved expedition ammo loadout.
    pub fn with_initial_ammo(initial_rounds: u32) -> Self {
        let lockfile = load_m01_resolved_scene();
        Self::for_mission(crate::campaign::MissionId::M01QingheRelay, &lockfile, initial_rounds)
    }

    /// Initializes a tactical stealth session for any campaign [`crate::campaign::MissionId`]
    /// from its resolved scene lockfile and carried-over modern ammunition count.
    pub fn for_mission(
        mission: crate::campaign::MissionId,
        lockfile: &nomos_world_ir::ResolvedSceneLockfile,
        initial_rounds: u32,
    ) -> Self {
        let occluders = extract_scene_occluders(lockfile);
        let sentries = crate::campaign::build_mission_sentries(mission, lockfile);

        let mut sim = SimWorld::new();

        // Spawn static architectural & prop entities into SimWorld so PresentationWorld mirrors scene geometry.
        for rec in &lockfile.entities {
            let is_actor = rec.id == "vanguard_scout" || sentries.iter().any(|s| s.id == rec.id);
            if !is_actor {
                let e = sim.spawn();
                sim.insert_component(
                    e,
                    SimTransform {
                        position: rec.world_pos,
                        yaw_micro_rad: rec.yaw_micro_rad,
                        pitch_micro_rad: 0,
                    },
                )
                .expect("spawn static entity transform");
            }
        }

        // Spawn vanguard_scout at its lockfile origin.
        let scout_rec = lockfile.entities.iter().find(|r| r.id == "vanguard_scout");
        let scout_pos = scout_rec.map(|r| r.world_pos).unwrap_or(WorldPos::ZERO);
        let scout_yaw = scout_rec.map(|r| r.yaw_micro_rad).unwrap_or(0);

        let scout_entity = sim.spawn();
        sim.insert_component(
            scout_entity,
            SimTransform {
                position: scout_pos,
                yaw_micro_rad: scout_yaw,
                pitch_micro_rad: 0,
            },
        )
        .expect("attach scout SimTransform");
        sim.insert_component(
            scout_entity,
            ModernAmmoStock::new_expedition_loadout(initial_rounds),
        )
        .expect("attach scout ModernAmmoStock");
        sim.insert_component(
            scout_entity,
            ScoutStealthState {
                crouched: 0,
                objective_complete: 0,
                alert_state_code: AlertState::Unaware as u8,
                alive: 1,
                sentries_neutralized: 0,
                alerts_triggered: 0,
                max_alertness_permille: 0,
                prev_sim_buttons_mask: 0,
            },
        )
        .expect("attach ScoutStealthState");

        // Spawn all Jin sentries with SimTransform, SentryVisionInterlock, and SentryRuntimeState.
        let mut sentry_entities = Vec::with_capacity(sentries.len());
        for (idx, spec) in sentries.iter().enumerate() {
            let (pos, yaw) = spec.pose_at_tick(Tick::GENESIS);
            let e = sim.spawn();
            sim.insert_component(
                e,
                SimTransform {
                    position: pos,
                    yaw_micro_rad: yaw,
                    pitch_micro_rad: 0,
                },
            )
            .expect("attach sentry SimTransform");
            sim.insert_component(e, spec.vision)
                .expect("attach SentryVisionInterlock");
            sim.insert_component(
                e,
                SentryRuntimeState {
                    sentry_index: idx as u16,
                    alive: 1,
                    alert_state_code: AlertState::Unaware as u8,
                    alertness_permille: 0,
                    hp: 100,
                    _pad: 0,
                },
            )
            .expect("attach SentryRuntimeState");
            sentry_entities.push(e);
        }

        let mut presentation = PresentationWorld::new(scout_pos);
        {
            let view = sim.view();
            let _ = presentation.sync_from_sim(&view);
        }
        sim.clear_dirty_tracking();

        let floor_visibility_masks = compute_floor_cutaway_masks(0, 1);

        Self {
            sim,
            presentation,
            scout_entity,
            sentry_entities,
            sentries,
            occluders,
            objective_pos: crate::campaign::mission_objective_pos(mission),
            active_cutaway_floor: 0,
            prev_cutaway_pressed: false,
            floor_visibility_masks,
        }
    }

    /// Reads the current authoritative [`ModernAmmoStock`] for `vanguard_scout`.
    pub fn scout_ammo(&self) -> ModernAmmoStock {
        self.sim
            .get_component::<ModernAmmoStock>(self.scout_entity)
            .expect("scout has ModernAmmoStock")
    }

    /// Reads the current authoritative [`ScoutStealthState`].
    pub fn scout_state(&self) -> ScoutStealthState {
        self.sim
            .get_component::<ScoutStealthState>(self.scout_entity)
            .expect("scout has ScoutStealthState")
    }

    /// Reads the current authoritative [`SimTransform`] for `vanguard_scout`.
    pub fn scout_transform(&self) -> SimTransform {
        self.sim
            .get_component::<SimTransform>(self.scout_entity)
            .expect("scout has SimTransform")
    }

    /// Captures a detached [`Mission01SimContext`] for deterministic time-travel scrubbing.
    pub fn sim_context(&self) -> Mission01SimContext {
        Mission01SimContext {
            scout_entity: self.scout_entity,
            sentry_entities: self.sentry_entities.clone(),
            sentries: self.sentries.clone(),
            occluders: self.occluders.clone(),
            objective_pos: self.objective_pos,
        }
    }

    /// Replaces the authoritative [`SimWorld`] with a verified restored snapshot and syncs
    /// `PresentationWorld` strictly one-way through [`nomos_ecs::SimWorldView`].
    pub fn restore_sim_world(&mut self, restored_sim: SimWorld) {
        self.sim = restored_sim;
        let scout_pos = self.scout_transform().position;
        self.presentation.set_camera_origin(scout_pos);
        {
            let view = self.sim.view();
            let _ = self.presentation.sync_from_sim(&view);
        }
        self.sim.clear_dirty_tracking();
    }

    /// Advances Mission 01 by exactly one authoritative simulation tick using `raw_frame`, then
    /// synchronizes `PresentationWorld` one-way through `SimWorldView`.
    pub fn step_frame(
        &mut self,
        raw_frame: QuantizedInputFrame,
    ) -> Result<(), AmmoConservationError> {
        let frame = raw_frame.sanitized();
        step_mission01_sim_world_ref(
            &mut self.sim,
            self.scout_entity,
            &self.sentry_entities,
            &self.sentries,
            &self.occluders,
            self.objective_pos,
            frame,
        )?;
        let scout_tf = self.scout_transform();

        // 8. One-way PresentationWorld sync & presentation-only roof cutaway toggle.
        let cutaway_down = (frame.action_buttons_mask & input_bits::ROOF_CUTAWAY_TOGGLE) != 0;
        if cutaway_down && !self.prev_cutaway_pressed {
            self.active_cutaway_floor = u16::from(self.active_cutaway_floor == 0);
            self.floor_visibility_masks = compute_floor_cutaway_masks(self.active_cutaway_floor, 1);
        }
        self.prev_cutaway_pressed = cutaway_down;

        self.presentation.set_camera_origin(scout_tf.position);
        {
            let view = self.sim.view();
            let _ = self.presentation.sync_from_sim(&view);
        }
        self.sim.clear_dirty_tracking();

        Ok(())
    }

    /// Produces the final [`MissionReplayOutcome`] snapshot including bit-exact `sim_blake3`.
    pub fn outcome(&self) -> MissionReplayOutcome {
        let state = self.scout_state();
        let ammo = self.scout_ammo();
        MissionReplayOutcome {
            final_tick: self.sim.tick(),
            objective_complete: state.objective_complete == 1,
            alert_state: AlertState::from_code(state.alert_state_code),
            remaining_ammo: ammo.current_rounds,
            sim_blake3: self.sim.state_hash_blake3(),
        }
    }
}

/// Executes a full Mission 01 deterministic stealth replay from a slice of [`QuantizedInputFrame`]s.
pub fn run_mission01_replay(
    inputs: &[QuantizedInputFrame],
) -> Result<MissionReplayOutcome, AmmoConservationError> {
    let mut session = Mission01Session::new();
    for &frame in inputs {
        session.step_frame(frame)?;
    }
    Ok(session.outcome())
}

/// Generates a deterministic scripted Mission 01 [`QuantizedInputFrame`] tape directly from the
/// 4D Space-Time A* stealth solution (crouching stealthily along `perimeter_wall_west` to
/// `relay_gatehouse`, optionally firing 1 conserved suppressed shot at the objective).
pub fn build_m01_scripted_infiltration_inputs(fire_suppressed_shot: bool) -> Vec<QuantizedInputFrame> {
    let report = verify_m01_qinghe_stealth();
    assert!(
        report.solvable && report.path_waypoints.len() >= 2,
        "Mission 01 must have a solvable 4D path to build scripted inputs"
    );

    let tpb = DEFAULT_TICKS_PER_BUCKET;
    let mut frames = Vec::with_capacity(report.path_waypoints.len() * (tpb as usize) + 2);
    let mut tick_cursor = 0u64;

    for pair in report.path_waypoints.windows(2) {
        let (ax, az, _) = pair[0];
        let (bx, bz, _) = pair[1];
        let move_x = ((bx - ax) * 1000) as i16;
        let move_z = ((bz - az) * 1000) as i16;

        for sub in 0..tpb {
            let mut mask = 0u32;
            // Toggle crouch ON at tick 0 so 100_000 μm/tick * 10 ticks = exact 1.0 m per bucket!
            if tick_cursor == 0 && sub == 0 {
                mask |= input_bits::CROUCH_TOGGLE;
            }
            frames.push(QuantizedInputFrame {
                tick: Tick(tick_cursor),
                move_x_permille: move_x,
                move_z_permille: move_z,
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: mask,
            });
            tick_cursor += 1;
        }
    }

    if fire_suppressed_shot {
        // Fire 1 conserved suppressed round while holding position at the gatehouse threshold.
        frames.push(QuantizedInputFrame {
            tick: Tick(tick_cursor),
            move_x_permille: 0,
            move_z_permille: 0,
            aim_yaw_delta_micro_rad: 0,
            aim_pitch_delta_micro_rad: 0,
            action_buttons_mask: input_bits::FIRE_SUPPRESSED | input_bits::INTERACT_OBJECTIVE,
        });
    }

    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mission01_quantized_input_replay_is_bit_exact_and_completes_stealth_objective() {
        // 1. Pure ghost infiltration replay (0 shots, 0 alerts, objective complete).
        let ghost_inputs = build_m01_scripted_infiltration_inputs(false);
        let ghost_a = run_mission01_replay(&ghost_inputs).expect("ghost replay A");
        let ghost_b = run_mission01_replay(&ghost_inputs).expect("ghost replay B");

        assert_eq!(ghost_a, ghost_b);
        assert_eq!(ghost_a.sim_blake3, ghost_b.sim_blake3);
        assert!(
            ghost_a.objective_complete,
            "scripted 4D infiltration must complete relay_gatehouse objective"
        );
        assert_eq!(ghost_a.alert_state, AlertState::Unaware);
        assert_eq!(ghost_a.remaining_ammo, M01_INITIAL_MODERN_ROUNDS);
        assert_eq!(ghost_a.final_tick, Tick(ghost_inputs.len() as u64));

        // 2. Suppressed-shot tactical replay (strict L2 ammo depletion + bit-exact BLAKE3).
        let tactical_inputs = build_m01_scripted_infiltration_inputs(true);
        let tac_a = run_mission01_replay(&tactical_inputs).expect("tactical replay A");
        let tac_b = run_mission01_replay(&tactical_inputs).expect("tactical replay B");

        assert_eq!(tac_a.sim_blake3, tac_b.sim_blake3);
        assert!(tac_a.objective_complete);
        assert_eq!(tac_a.remaining_ammo, M01_INITIAL_MODERN_ROUNDS - 1);
        assert_ne!(tac_a.sim_blake3, ghost_a.sim_blake3);

        // 3. Presentation-only roof cutaway toggle MUST NOT alter SimWorld sim_blake3!
        let mut cutaway_inputs = ghost_inputs.clone();
        cutaway_inputs[5].action_buttons_mask |= input_bits::ROOF_CUTAWAY_TOGGLE;
        let mut session = Mission01Session::new();
        for &frame in &cutaway_inputs {
            session.step_frame(frame).expect("step with cutaway toggle");
        }
        assert_eq!(session.active_cutaway_floor, 1);
        assert_eq!(
            session.floor_visibility_masks.get(&1),
            Some(&GeometryVisibilityMask::STANDARD_OPAQUE)
        );
        assert_eq!(
            session.outcome().sim_blake3,
            ghost_a.sim_blake3,
            "presentation-only cutaway toggle must never perturb SimWorld state!"
        );
    }

    #[test]
    fn mission01_suppressed_takedown_triggers_interlock_witness_and_enforces_l2_ammo() {
        // Position scout at (-2m, 0, -4m) looking straight North (-Z) at jin_courtyard_patrol (-2m, 0, -9m)
        // at tick 0 when both jin_gate_sentry and watchtower_archer are watching jin_courtyard_patrol!
        let mut session = Mission01Session::with_initial_ammo(2);
        let aim_pos = WorldPos::from_meters_i64(-2, 0, -4).unwrap();
        session
            .sim
            .insert_component(
                session.scout_entity,
                SimTransform {
                    position: aim_pos,
                    yaw_micro_rad: 0, // North (-Z) directly along x = -2m toward (-2, 0, -9)
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();

        // Shot 1: eliminates jin_courtyard_patrol (index 2) from 5m away!
        session
            .step_frame(QuantizedInputFrame {
                tick: Tick(0),
                move_x_permille: 0,
                move_z_permille: 0,
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: input_bits::FIRE_SUPPRESSED,
            })
            .expect("fire conserved shot 1");

        let ammo_after_1 = session.scout_ammo();
        assert_eq!(ammo_after_1.current_rounds, 1);
        assert_eq!(ammo_after_1.expended_rounds, 1);
        assert!(ammo_after_1.verify_conservation_invariant().is_ok());

        let patrol_rt = session
            .sim
            .get_component::<SentryRuntimeState>(session.sentry_entities[2])
            .unwrap();
        assert_eq!(patrol_rt.alive, 0, "jin_courtyard_patrol must be neutralized");
        assert_eq!(session.scout_state().sentries_neutralized, 1);

        // Vision-Interlock witness check: jin_gate_sentry (0) & watchtower_archer (1) witnessed the kill!
        let gate_rt = session
            .sim
            .get_component::<SentryRuntimeState>(session.sentry_entities[0])
            .unwrap();
        assert!(
            gate_rt.alertness_permille >= 350,
            "interlocked jin_gate_sentry must react to open elimination of comrade, got {}‰",
            gate_rt.alertness_permille
        );

        // Release trigger, fire shot 2 (empties magazine), then dry-fire shots 3 & 4 (must stay at 0!).
        for (tick_idx, mask) in [
            (1, 0),
            (2, input_bits::FIRE_SUPPRESSED),
            (3, 0),
            (4, input_bits::FIRE_SUPPRESSED),
        ] {
            session
                .step_frame(QuantizedInputFrame {
                    tick: Tick(tick_idx),
                    move_x_permille: 0,
                    move_z_permille: 0,
                    aim_yaw_delta_micro_rad: 0,
                    aim_pitch_delta_micro_rad: 0,
                    action_buttons_mask: mask,
                })
                .expect("step conserved firing");
        }
        let final_ammo = session.scout_ammo();
        assert_eq!(final_ammo.current_rounds, 0);
        assert_eq!(final_ammo.expended_rounds, 2);
        assert_eq!(final_ammo.initial_supply_cap, 2);
        assert!(final_ammo.verify_conservation_invariant().is_ok());
    }

    #[test]
    fn mission01_silent_takedown_uses_zero_ammo_and_open_rush_triggers_alarm() {
        // 1. Silent close-quarters takedown within 2m consumes zero modern rifle ammo.
        let mut session = Mission01Session::new();
        session
            .sim
            .insert_component(
                session.scout_entity,
                SimTransform {
                    position: WorldPos::from_meters_i64(2, 0, -16).unwrap(),
                    yaw_micro_rad: 0,
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();
        session
            .step_frame(QuantizedInputFrame {
                tick: Tick(0),
                move_x_permille: 0,
                move_z_permille: 0,
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: input_bits::SILENT_TAKEDOWN,
            })
            .unwrap();
        assert_eq!(session.scout_ammo().current_rounds, M01_INITIAL_MODERN_ROUNDS);
        assert_eq!(session.scout_state().sentries_neutralized, 1);

        // 2. Open straight-line sprint rush from (0, 0) into central courtyard escalates to Alarmed!
        let rush_inputs: Vec<QuantizedInputFrame> = (0..50)
            .map(|t| QuantizedInputFrame {
                tick: Tick(t),
                move_x_permille: 0,
                move_z_permille: -1000,
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: 0,
            })
            .collect();
        let rush_outcome = run_mission01_replay(&rush_inputs).expect("rush replay");
        assert_eq!(
            rush_outcome.alert_state,
            AlertState::Alarmed,
            "straight-line standing rush through sentry cones must trigger full garrison alarm"
        );
    }
}
