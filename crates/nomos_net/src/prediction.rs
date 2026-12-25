//! Client-Side Prediction, Jolt Rollback Reconciliation, 250ms Hitbox Lag Compensation &
//! Deterministic Dual-Snapshot Remote Peer Interpolation.
//!
//! All simulation math uses pure integer micrometers (`WorldPos`) + `i128` deltas +
//! [`nomos_core::math::DetMath`] software math so Native ARM64 and `wasm32-unknown-unknown`
//! produce bit-identical rollback trajectories and ray-vs-capsule hit verification.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use glam::{DVec3, I64Vec3, Vec3};
use nomos_core::{math::DetMath, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::EntityId;
use nomos_physics::{
    BodyCreateDesc, BodyId, BodyMotionKind, ColliderShape, DeterministicPhysicsBackend,
    JoltPhysicsWorld, PhysicsRollbackSnapshot, PhysicsStepConfig,
};
use serde::{Deserialize, Serialize};

use crate::aoi::AoiOccluderAabb;
use crate::{NetContractError, MAX_HITBOX_REWIND_MS};

/// Input action flag: fire primary weapon.
pub const INPUT_FLAG_FIRE: u32 = 1 << 0;
/// Input action flag: crouch stealth posture.
pub const INPUT_FLAG_CROUCH: u32 = 1 << 1;
/// Input action flag: jump impulse.
pub const INPUT_FLAG_JUMP: u32 = 1 << 2;
/// Input action flag: sprint speed boost.
pub const INPUT_FLAG_SPRINT: u32 = 1 << 3;
/// Input action flag: interact / trigger gadget.
pub const INPUT_FLAG_INTERACT: u32 = 1 << 4;

const PI_F64: f64 = core::f64::consts::PI;
const TWO_PI_F64: f64 = 2.0 * core::f64::consts::PI;

/// Quantized deterministic client input command sent every tick to the authoritative server
/// and recorded verbatim into [`crate::session::DeterministicReplayStream`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientInputCmd {
    /// Monotonic per-client sequence number (`1, 2, 3, ...`).
    pub sequence: u32,
    /// Client-predicted simulation tick at which this command applies.
    pub tick: Tick,
    /// Quantized local strafe axis in `[-1000, 1000]` (`+1000` = `+X` Right).
    pub move_x_q: i16,
    /// Quantized local forward/back axis in `[-1000, 1000]` (`-1000` = `-Z` Forward, `+1000` = `+Z` Back).
    pub move_z_q: i16,
    /// Quantized aim yaw in microradians around `+Y` (`0` = `-Z` Forward, `+π/2` = `-X` West).
    pub aim_yaw_micro_rad: i32,
    /// Quantized aim pitch in microradians around `+X` (`+π/2` = `+Y` Up).
    pub aim_pitch_micro_rad: i32,
    /// Action button bitflags (`INPUT_FLAG_*`).
    pub action_flags: u32,
    /// Authoritative remote-interpolation tick the shooter saw on screen when firing (for 250ms lag comp).
    pub perceived_target_tick: Tick,
}

impl ClientInputCmd {
    /// Returns `true` if `INPUT_FLAG_FIRE` is set.
    #[inline]
    pub const fn is_firing(&self) -> bool {
        (self.action_flags & INPUT_FLAG_FIRE) != 0
    }

    /// Returns `true` if `INPUT_FLAG_CROUCH` is set.
    #[inline]
    pub const fn is_crouching(&self) -> bool {
        (self.action_flags & INPUT_FLAG_CROUCH) != 0
    }

    /// Returns `true` if `INPUT_FLAG_SPRINT` is set.
    #[inline]
    pub const fn is_sprinting(&self) -> bool {
        (self.action_flags & INPUT_FLAG_SPRINT) != 0
    }

    /// Deterministic unit aim direction vector matching Nomos Right-Handed `+Y` Up `-Z` Forward.
    pub fn aim_direction_f64(&self) -> DVec3 {
        let yaw = (self.aim_yaw_micro_rad as f64) * 1e-6_f64;
        let pitch = (self.aim_pitch_micro_rad as f64) * 1e-6_f64;
        let (sy, cy) = DetMath::sin_cos_f64(yaw);
        let (sp, cp) = DetMath::sin_cos_f64(pitch);
        DVec3::new(
            DetMath::canonicalize_f64(-sy * cp),
            DetMath::canonicalize_f64(sp),
            DetMath::canonicalize_f64(-cy * cp),
        )
    }
}

/// Deterministic character movement tuning shared identically by server and local client prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActorMoveConfig {
    pub walk_speed_um_per_s: i64,
    pub crouch_speed_um_per_s: i64,
    pub sprint_speed_um_per_s: i64,
    pub capsule_radius_um: i64,
    pub standing_half_height_um: i64,
    pub crouching_half_height_um: i64,
    pub floor_elevation_um: i64,
}

impl Default for ActorMoveConfig {
    fn default() -> Self {
        Self {
            walk_speed_um_per_s: 4_500_000,   // 4.5 m/s
            crouch_speed_um_per_s: 2_250_000, // 2.25 m/s
            sprint_speed_um_per_s: 6_600_000, // 6.6 m/s
            capsule_radius_um: 350_000,       // 0.35 m
            standing_half_height_um: 550_000, // total standing height = 1.80 m
            crouching_half_height_um: 250_000, // total crouch height = 1.20 m
            floor_elevation_um: 0,
        }
    }
}

/// Authoritative/predicted kinematic state of a player-controlled actor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictedActorState {
    pub position: WorldPos,
    pub velocity_um_per_s: [i64; 3],
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub crouching: bool,
    pub grounded: bool,
}

/// Server-authoritative state snapshot used for client prediction reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthoritativeActorSnapshot {
    pub tick: Tick,
    pub last_acked_input_seq: u32,
    pub state: PredictedActorState,
}

/// Steps an actor deterministically by 1 fixed simulation tick using [`ClientInputCmd`] and
/// Jolt BVH static wall collision raycasts (`JoltPhysicsWorld::cast_ray_deterministic`).
pub fn step_actor_kinematics(
    state: &PredictedActorState,
    cmd: &ClientInputCmd,
    cfg: &ActorMoveConfig,
    tick_rate_hz: u32,
    physics: &JoltPhysicsWorld,
    static_wall_bodies: &BTreeSet<BodyId>,
) -> PredictedActorState {
    let hz = i64::from(tick_rate_hz.max(1));
    let crouching = cmd.is_crouching();
    let max_speed = if crouching {
        cfg.crouch_speed_um_per_s
    } else if cmd.is_sprinting() {
        cfg.sprint_speed_um_per_s
    } else {
        cfg.walk_speed_um_per_s
    };

    let mx = i64::from(cmd.move_x_q.clamp(-1000, 1000));
    let mz = i64::from(cmd.move_z_q.clamp(-1000, 1000));

    let (vx, vz) = if mx == 0 && mz == 0 {
        (0_i64, 0_i64)
    } else {
        // Normalize diagonal input deterministically via DetMath::sqrt_f64.
        let fx = (mx as f64) / 1000.0_f64;
        let fz = (mz as f64) / 1000.0_f64;
        let mag = DetMath::sqrt_f64(fx * fx + fz * fz);
        let scale = if mag > 1.0_f64 { 1.0_f64 / mag } else { 1.0_f64 };
        let nx = fx * scale;
        let nz = fz * scale;

        // Rotate local (nx, nz) by aim yaw around +Y:
        // Right = (cy, -sy), Back (+Z) = (sy, cy) so Forward (-Z) = (-sy, -cy).
        let yaw = (cmd.aim_yaw_micro_rad as f64) * 1e-6_f64;
        let (sy, cy) = DetMath::sin_cos_f64(yaw);
        let world_x = nx * cy + nz * sy;
        let world_z = -nx * sy + nz * cy;
        (
            DetMath::round_f64(world_x * (max_speed as f64)) as i64,
            DetMath::round_f64(world_z * (max_speed as f64)) as i64,
        )
    };

    let mut dx = vx / hz;
    let mut dz = vz / hz;

    // Resolve horizontal collision against static walls in JoltPhysicsWorld BVH (slide on impact).
    let probe_y = state.position.0.y.saturating_add(900_000);
    if dx != 0 {
        let sign_x = if dx > 0 { 1_i64 } else { -1_i64 };
        let probe_len_um = dx.abs().saturating_add(cfg.capsule_radius_um);
        let origin = WorldPos::from_micrometers(state.position.0.x, probe_y, state.position.0.z);
        let dir_m = Vec3::new(
            ((sign_x * probe_len_um) as f64 / 1_000_000.0_f64) as f32,
            0.0,
            0.0,
        );
        if ray_hits_static_wall(physics, static_wall_bodies, origin, dir_m) {
            dx = 0;
        }
    }
    if dz != 0 {
        let sign_z = if dz > 0 { 1_i64 } else { -1_i64 };
        let probe_len_um = dz.abs().saturating_add(cfg.capsule_radius_um);
        let origin = WorldPos::from_micrometers(
            state.position.0.x.saturating_add(dx),
            probe_y,
            state.position.0.z,
        );
        let dir_m = Vec3::new(
            0.0,
            0.0,
            ((sign_z * probe_len_um) as f64 / 1_000_000.0_f64) as f32,
        );
        if ray_hits_static_wall(physics, static_wall_bodies, origin, dir_m) {
            dz = 0;
        }
    }

    let next_pos = WorldPos::from_micrometers(
        state.position.0.x.saturating_add(dx),
        cfg.floor_elevation_um,
        state.position.0.z.saturating_add(dz),
    );

    PredictedActorState {
        position: next_pos,
        velocity_um_per_s: [dx.saturating_mul(hz), 0, dz.saturating_mul(hz)],
        yaw_micro_rad: cmd.aim_yaw_micro_rad,
        pitch_micro_rad: cmd.aim_pitch_micro_rad,
        crouching,
        grounded: true,
    }
}

fn ray_hits_static_wall(
    physics: &JoltPhysicsWorld,
    static_wall_bodies: &BTreeSet<BodyId>,
    origin: WorldPos,
    dir_m: Vec3,
) -> bool {
    physics
        .cast_ray_deterministic(origin, dir_m)
        .map(|hits| {
            hits.iter()
                .any(|h| static_wall_bodies.contains(&h.body_id) && h.hit_fraction <= 1.0)
        })
        .unwrap_or(false)
}

/// Authoritative vertical hitbox capsule recorded per tick in [`HitboxHistoryRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitboxCapsule {
    pub entity_id: EntityId,
    pub team_id: u16,
    /// Center of the capsule in micrometers (for standing 1.8m actor on floor y=0, center.y = 900_000).
    pub center: WorldPos,
    pub half_cylinder_height_um: i64,
    pub radius_um: i64,
}

impl HitboxCapsule {
    /// Builds a standing or crouching vertical capsule from foot position `feet_pos`.
    pub fn from_feet_position(
        entity_id: EntityId,
        team_id: u16,
        feet_pos: WorldPos,
        half_cylinder_height_um: i64,
        radius_um: i64,
    ) -> Self {
        let center_y_offset = half_cylinder_height_um.saturating_add(radius_um);
        Self {
            entity_id,
            team_id,
            center: feet_pos.saturating_translate(I64Vec3::new(0, center_y_offset, 0)),
            half_cylinder_height_um,
            radius_um,
        }
    }
}

/// Snapshot of all entity hitbox capsules at a single authoritative simulation tick.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitboxFrameSnapshot {
    pub tick: Tick,
    pub capsules: BTreeMap<EntityId, HitboxCapsule>,
}

/// Deterministic hit confirmation returned by [`HitboxHistoryRing::verify_rewound_shot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LagCompHitResult {
    pub shooter: EntityId,
    pub target: EntityId,
    pub rewound_tick: Tick,
    pub rewind_ms: u32,
    pub hit_distance_um: i64,
    pub hit_world_pos: WorldPos,
    pub headshot: bool,
}

/// Deterministic ray-vs-vertical-capsule intersection in micrometer coordinates.
///
/// Returns `Some((hit_distance_um, hit_world_pos, headshot))` for the earliest intersection
/// along `ray_origin + t * unit_ray_dir` for `t in [0, max_range_um]`.
pub fn ray_vs_vertical_capsule_um(
    ray_origin: WorldPos,
    ray_dir: DVec3,
    max_range_um: i64,
    capsule: &HitboxCapsule,
) -> Option<(i64, WorldPos, bool)> {
    let dir_len = DetMath::sqrt_f64(
        ray_dir.x * ray_dir.x + ray_dir.y * ray_dir.y + ray_dir.z * ray_dir.z,
    );
    if dir_len <= 1e-12 || max_range_um <= 0 || capsule.radius_um <= 0 {
        return None;
    }
    let dx = DetMath::canonicalize_f64(ray_dir.x / dir_len);
    let dy = DetMath::canonicalize_f64(ray_dir.y / dir_len);
    let dz = DetMath::canonicalize_f64(ray_dir.z / dir_len);

    // Work in meters relative to capsule center via exact i128 delta!
    let rel = ray_origin.region_relative_meters_f64(capsule.center);
    let ox = rel.x;
    let oy = rel.y;
    let oz = rel.z;
    let h = (capsule.half_cylinder_height_um.max(0) as f64) / 1_000_000.0_f64;
    let r = (capsule.radius_um as f64) / 1_000_000.0_f64;
    let r2 = r * r;
    let max_t = (max_range_um as f64) / 1_000_000.0_f64;

    let mut best_t: Option<f64> = None;
    let mut consider = |t: f64| {
        if t >= 0.0 && t <= max_t {
            let ct = DetMath::canonicalize_f64(t);
            best_t = Some(match best_t {
                Some(prev) if prev <= ct => prev,
                _ => ct,
            });
        }
    };

    // 1. Infinite cylinder along Y: (ox + t*dx)^2 + (oz + t*dz)^2 = r^2, clamped to y in [-h, +h].
    let a = dx * dx + dz * dz;
    if a > 1e-12 {
        let b = 2.0_f64 * (ox * dx + oz * dz);
        let c = ox * ox + oz * oz - r2;
        let disc = b * b - 4.0_f64 * a * c;
        if disc >= 0.0 {
            let sqrt_d = DetMath::sqrt_f64(disc);
            let inv_2a = 0.5_f64 / a;
            for t in [(-b - sqrt_d) * inv_2a, (-b + sqrt_d) * inv_2a] {
                let y = oy + t * dy;
                if y >= -h && y <= h {
                    consider(t);
                }
            }
        }
    }

    // 2. Top (+h) and bottom (-h) hemispherical caps: sphere of radius r centered at (0, cap_y, 0).
    for cap_y in [h, -h] {
        let cy_off = oy - cap_y;
        let b = 2.0_f64 * (ox * dx + cy_off * dy + oz * dz);
        let c = ox * ox + cy_off * cy_off + oz * oz - r2;
        let disc = b * b - 4.0_f64 * c;
        if disc >= 0.0 {
            let sqrt_d = DetMath::sqrt_f64(disc);
            for t in [0.5_f64 * (-b - sqrt_d), 0.5_f64 * (-b + sqrt_d)] {
                consider(t);
            }
        }
    }

    let t = best_t?;
    let hit_local_m = DVec3::new(ox + t * dx, oy + t * dy, oz + t * dz);
    let hit_world_pos = WorldPos::from_region_relative_meters_f64(capsule.center, hit_local_m)?;
    let hit_distance_um = DetMath::round_f64(t * (MICROMETERS_PER_METER as f64)) as i64;
    // Upper cap / top 35cm region counts as headshot zone.
    let headshot = hit_local_m.y >= h * 0.75_f64;
    Some((hit_distance_um, hit_world_pos, headshot))
}

/// Bounded authoritative ring buffer storing per-tick target hitbox capsules for
/// `<= 250ms` (`MAX_HITBOX_REWIND_MS`) server-side lag compensation.
#[derive(Clone, Debug)]
pub struct HitboxHistoryRing {
    tick_rate_hz: u32,
    max_rewind_ms: u32,
    max_rewind_ticks: u64,
    frames: VecDeque<HitboxFrameSnapshot>,
}

impl HitboxHistoryRing {
    /// Creates a new [`HitboxHistoryRing`] enforcing `max_rewind_ms <= MAX_HITBOX_REWIND_MS` (`250 ms`).
    pub fn new(tick_rate_hz: u32, max_rewind_ms: u32) -> Result<Self, NetContractError> {
        if tick_rate_hz == 0 {
            return Err(NetContractError::InvalidTickRate);
        }
        let clamped_ms = max_rewind_ms.min(MAX_HITBOX_REWIND_MS);
        let max_rewind_ticks = (u64::from(clamped_ms) * u64::from(tick_rate_hz)) / 1000;
        Ok(Self {
            tick_rate_hz,
            max_rewind_ms: clamped_ms,
            max_rewind_ticks,
            frames: VecDeque::with_capacity((max_rewind_ticks as usize) + 4),
        })
    }

    /// Maximum rewind window in milliseconds (`<= 250 ms`).
    #[inline]
    pub const fn max_rewind_ms(&self) -> u32 {
        self.max_rewind_ms
    }

    /// Maximum rewind depth in discrete simulation ticks.
    #[inline]
    pub const fn max_rewind_ticks(&self) -> u64 {
        self.max_rewind_ticks
    }

    /// Number of frames currently retained in the ring buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if no hitbox frames have been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Records the authoritative hitbox capsules for `tick`, evicting frames older than the rewind window.
    pub fn record_frame(&mut self, tick: Tick, capsules: BTreeMap<EntityId, HitboxCapsule>) {
        if let Some(last) = self.frames.back_mut() {
            if last.tick == tick {
                last.capsules = capsules;
                return;
            }
        }
        self.frames.push_back(HitboxFrameSnapshot { tick, capsules });
        let keep_len = (self.max_rewind_ticks as usize) + 2;
        while self.frames.len() > keep_len {
            self.frames.pop_front();
        }
    }

    /// Retrieves the recorded hitbox snapshot at `target_tick` if still within the ring.
    pub fn snapshot_at_tick(&self, target_tick: Tick) -> Option<&HitboxFrameSnapshot> {
        self.frames.iter().find(|f| f.tick == target_tick)
    }

    /// Rewinds all target capsules back to `perceived_target_tick` (strictly capped by
    /// `MAX_HITBOX_REWIND_MS` = `250 ms`), verifies wall occlusion against `occluders`, and
    /// returns the nearest deterministic ray-vs-capsule hit (ignoring `shooter`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_rewound_shot(
        &self,
        shooter: EntityId,
        shooter_team: u16,
        allow_friendly_fire: bool,
        current_server_tick: Tick,
        perceived_target_tick: Tick,
        ray_origin: WorldPos,
        ray_dir: DVec3,
        max_range_um: i64,
        occluders: &[AoiOccluderAabb],
    ) -> Result<Option<LagCompHitResult>, NetContractError> {
        let rewind_ticks = current_server_tick
            .ticks_since(perceived_target_tick)
            .unwrap_or(0);
        let rewind_ms =
            ((rewind_ticks.saturating_mul(1000)) / u64::from(self.tick_rate_hz)) as u32;
        if rewind_ticks > self.max_rewind_ticks || rewind_ms > self.max_rewind_ms {
            return Err(NetContractError::RewindWindowExceeded {
                requested_ms: rewind_ms,
                max_ms: self.max_rewind_ms,
            });
        }

        let Some(frame) = self.snapshot_at_tick(perceived_target_tick) else {
            return Ok(None);
        };

        // Compute furthest point along the shot ray to test static wall occlusion.
        let dir_len = DetMath::sqrt_f64(
            ray_dir.x * ray_dir.x + ray_dir.y * ray_dir.y + ray_dir.z * ray_dir.z,
        );
        if dir_len <= 1e-12 || max_range_um <= 0 {
            return Ok(None);
        }
        let unit_dir = DVec3::new(ray_dir.x / dir_len, ray_dir.y / dir_len, ray_dir.z / dir_len);
        let range_m = (max_range_um as f64) / 1_000_000.0_f64;
        let ray_end = WorldPos::from_region_relative_meters_f64(
            ray_origin,
            DVec3::new(
                unit_dir.x * range_m,
                unit_dir.y * range_m,
                unit_dir.z * range_m,
            ),
        )
        .unwrap_or(ray_origin);

        // Find nearest solid occluder wall distance along the ray so lag-comp shots can't pierce stone walls.
        let mut wall_limit_um = max_range_um;
        for occ in occluders {
            if let Some(frac) = occ.segment_hit_fraction(ray_origin, ray_end) {
                let wall_dist_um = DetMath::round_f64(frac * (max_range_um as f64)) as i64;
                if wall_dist_um < wall_limit_um {
                    wall_limit_um = wall_dist_um;
                }
            }
        }

        let mut best: Option<LagCompHitResult> = None;
        for (&target_id, capsule) in &frame.capsules {
            if target_id == shooter {
                continue;
            }
            if !allow_friendly_fire && shooter_team != 0 && capsule.team_id == shooter_team {
                continue;
            }
            if let Some((dist_um, hit_pos, headshot)) =
                ray_vs_vertical_capsule_um(ray_origin, unit_dir, wall_limit_um, capsule)
            {
                let candidate = LagCompHitResult {
                    shooter,
                    target: target_id,
                    rewound_tick: perceived_target_tick,
                    rewind_ms,
                    hit_distance_um: dist_um,
                    hit_world_pos: hit_pos,
                    headshot,
                };
                best = Some(match best {
                    Some(prev)
                        if (prev.hit_distance_um, prev.target)
                            <= (candidate.hit_distance_um, candidate.target) =>
                    {
                        prev
                    }
                    _ => candidate,
                });
            }
        }
        Ok(best)
    }
}

struct RollbackCheckpoint {
    tick: Tick,
    jolt_snap: PhysicsRollbackSnapshot,
    actor_state: PredictedActorState,
}

/// Telemetry returned by [`ClientPredictionSession::reconcile_server_snapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReconciliationReport {
    pub ack_tick: Tick,
    pub last_acked_input_seq: u32,
    pub pre_reconcile_error_um: u128,
    pub rolled_back: bool,
    pub replayed_ticks: u32,
    pub converged_position: WorldPos,
    pub physics_digest: [u8; 32],
}

/// Client-side local prediction & deterministic Jolt rollback session.
///
/// Maintains a local `JoltPhysicsWorld` with the player's body + static walls, queues unacked
/// [`ClientInputCmd`]s, saves [`PhysicsRollbackSnapshot`] checkpoints per tick, and upon server
/// snapshot disagreement calls [`JoltPhysicsWorld::restore_rollback_state`] and deterministically
/// replays every unacked input up to the current predicted tick.
pub struct ClientPredictionSession {
    pub peer_id: u32,
    pub local_entity: EntityId,
    pub local_body_id: BodyId,
    pub tick_rate_hz: u32,
    pub move_config: ActorMoveConfig,
    pub physics: JoltPhysicsWorld,
    static_wall_bodies: BTreeSet<BodyId>,
    current_state: PredictedActorState,
    unacked_inputs: VecDeque<ClientInputCmd>,
    checkpoints: VecDeque<RollbackCheckpoint>,
    last_acked_seq: u32,
    reconcile_threshold_um: u128,
    total_rollbacks: u64,
    total_replayed_ticks: u64,
    max_observed_error_um: u128,
}

impl ClientPredictionSession {
    /// Creates a new local prediction session backed by a deterministic [`JoltPhysicsWorld`].
    pub fn new(
        peer_id: u32,
        local_entity: EntityId,
        physics_config: PhysicsStepConfig,
        move_config: ActorMoveConfig,
        initial_state: PredictedActorState,
    ) -> Result<Self, NetContractError> {
        if physics_config.tick_rate_hz == 0 {
            return Err(NetContractError::InvalidTickRate);
        }
        let mut physics = JoltPhysicsWorld::new(physics_config)
            .map_err(|e| NetContractError::Physics(e.to_string()))?;

        // Static floor plane at y = floor_elevation_um.
        physics
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::new(128_000_000, 500_000, 128_000_000),
                },
                position: WorldPos::from_micrometers(
                    0,
                    move_config.floor_elevation_um.saturating_sub(500_000),
                    0,
                ),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.6,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .map_err(|e| NetContractError::Physics(e.to_string()))?;

        // Local player's predicted capsule body inside JoltPhysicsWorld.
        let body_center = initial_state.position.saturating_translate(I64Vec3::new(
            0,
            move_config
                .standing_half_height_um
                .saturating_add(move_config.capsule_radius_um),
            0,
        ));
        let local_body_id = physics
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Capsule {
                    half_cylinder_height_um: move_config.standing_half_height_um,
                    radius_um: move_config.capsule_radius_um,
                },
                position: body_center,
                yaw_micro_rad: initial_state.yaw_micro_rad,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        physics.optimize_broad_phase();

        let genesis_snap = physics
            .save_rollback_state()
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        let mut checkpoints = VecDeque::with_capacity(128);
        checkpoints.push_back(RollbackCheckpoint {
            tick: physics.tick(),
            jolt_snap: genesis_snap,
            actor_state: initial_state,
        });

        Ok(Self {
            peer_id,
            local_entity,
            local_body_id,
            tick_rate_hz: physics_config.tick_rate_hz,
            move_config,
            physics,
            static_wall_bodies: BTreeSet::new(),
            current_state: initial_state,
            unacked_inputs: VecDeque::new(),
            checkpoints,
            last_acked_seq: 0,
            reconcile_threshold_um: 0, // bit-exact micrometer reconciliation by default
            total_rollbacks: 0,
            total_replayed_ticks: 0,
            max_observed_error_um: 0,
        })
    }

    /// Adds a static wall box collider mirrored from the authoritative world.
    pub fn add_static_wall(&mut self, aabb: &AoiOccluderAabb) -> Result<BodyId, NetContractError> {
        let (center, half_extents_um) = aabb.center_and_half_extents();
        let id = self
            .physics
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box { half_extents_um },
                position: center,
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.6,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        self.physics.optimize_broad_phase();
        self.static_wall_bodies.insert(id);

        // Refresh checkpoint at current tick so rollbacks include the newly added wall.
        if let Some(back) = self.checkpoints.back_mut() {
            if back.tick == self.physics.tick() {
                back.jolt_snap = self
                    .physics
                    .save_rollback_state()
                    .map_err(|e| NetContractError::Physics(e.to_string()))?;
            }
        }
        Ok(id)
    }

    /// Current predicted actor state.
    #[inline]
    pub const fn current_state(&self) -> PredictedActorState {
        self.current_state
    }

    /// Current predicted physics tick.
    #[inline]
    pub const fn current_tick(&self) -> Tick {
        self.physics.tick()
    }

    /// Number of unacknowledged commands awaiting server confirmation.
    #[inline]
    pub fn unacked_input_count(&self) -> usize {
        self.unacked_inputs.len()
    }

    /// Total rollback events triggered across this session.
    #[inline]
    pub const fn total_rollbacks(&self) -> u64 {
        self.total_rollbacks
    }

    /// Total individual ticks replayed during rollback reconciliations.
    #[inline]
    pub const fn total_replayed_ticks(&self) -> u64 {
        self.total_replayed_ticks
    }

    /// Maximum micrometer prediction error observed before rollback convergence.
    #[inline]
    pub const fn max_observed_error_um(&self) -> u128 {
        self.max_observed_error_um
    }

    /// Predicts 1 local tick immediately for `cmd`, advancing `JoltPhysicsWorld` and storing a
    /// rollback checkpoint via [`JoltPhysicsWorld::save_rollback_state`].
    pub fn predict_tick(
        &mut self,
        cmd: ClientInputCmd,
    ) -> Result<PredictedActorState, NetContractError> {
        let next_state = step_actor_kinematics(
            &self.current_state,
            &cmd,
            &self.move_config,
            self.tick_rate_hz,
            &self.physics,
            &self.static_wall_bodies,
        );
        self.physics
            .step_fixed()
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        self.current_state = next_state;
        self.unacked_inputs.push_back(cmd);

        let jolt_snap = self
            .physics
            .save_rollback_state()
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        self.checkpoints.push_back(RollbackCheckpoint {
            tick: self.physics.tick(),
            jolt_snap,
            actor_state: self.current_state,
        });
        while self.checkpoints.len() > 160 {
            self.checkpoints.pop_front();
        }
        Ok(self.current_state)
    }

    /// Reconciles an authoritative server snapshot against local prediction history.
    ///
    /// If the predicted state at `snap.tick` diverges from `snap.state`, restores Jolt's
    /// [`PhysicsRollbackSnapshot`] via [`JoltPhysicsWorld::restore_rollback_state`], snaps to
    /// server state, and deterministically replays all remaining unacked inputs!
    pub fn reconcile_server_snapshot(
        &mut self,
        snap: &AuthoritativeActorSnapshot,
    ) -> Result<ReconciliationReport, NetContractError> {
        if snap.last_acked_input_seq < self.last_acked_seq {
            return Ok(ReconciliationReport {
                ack_tick: snap.tick,
                last_acked_input_seq: self.last_acked_seq,
                pre_reconcile_error_um: 0,
                rolled_back: false,
                replayed_ticks: 0,
                converged_position: self.current_state.position,
                physics_digest: self.physics.state_recorder_digest(),
            });
        }
        self.last_acked_seq = snap.last_acked_input_seq;

        // Discard acknowledged inputs already integrated by the server.
        while self
            .unacked_inputs
            .front()
            .is_some_and(|cmd| cmd.sequence <= snap.last_acked_input_seq)
        {
            self.unacked_inputs.pop_front();
        }

        // Locate historical checkpoint matching server snapshot tick.
        let Some(cp_pos) = self.checkpoints.iter().position(|c| c.tick == snap.tick) else {
            // If client hasn't predicted up to snap.tick yet (e.g. cold start / fast-forward), adopt state.
            let err = self
                .current_state
                .position
                .manhattan_distance_um(snap.state.position);
            self.current_state = snap.state;
            return Ok(ReconciliationReport {
                ack_tick: snap.tick,
                last_acked_input_seq: snap.last_acked_input_seq,
                pre_reconcile_error_um: err,
                rolled_back: false,
                replayed_ticks: 0,
                converged_position: self.current_state.position,
                physics_digest: self.physics.state_recorder_digest(),
            });
        };

        let predicted_at_ack = self.checkpoints[cp_pos].actor_state;
        let error_um = predicted_at_ack
            .position
            .manhattan_distance_um(snap.state.position);
        if error_um > self.max_observed_error_um {
            self.max_observed_error_um = error_um;
        }

        let state_diverged = error_um > self.reconcile_threshold_um
            || predicted_at_ack.crouching != snap.state.crouching;

        if !state_diverged {
            // Prediction matched server bit-for-bit: prune older checkpoints without rollback.
            while self
                .checkpoints
                .front()
                .is_some_and(|c| c.tick < snap.tick)
            {
                self.checkpoints.pop_front();
            }
            return Ok(ReconciliationReport {
                ack_tick: snap.tick,
                last_acked_input_seq: snap.last_acked_input_seq,
                pre_reconcile_error_um: error_um,
                rolled_back: false,
                replayed_ticks: 0,
                converged_position: self.current_state.position,
                physics_digest: self.physics.state_recorder_digest(),
            });
        }

        // Prediction diverged -> Roll back JoltPhysicsWorld to snap.tick and replay unacked inputs!
        self.physics
            .restore_rollback_state(&self.checkpoints[cp_pos].jolt_snap)
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        self.current_state = snap.state;
        self.checkpoints[cp_pos].actor_state = snap.state;

        // Trim checkpoints strictly newer than snap.tick before replaying.
        self.checkpoints.truncate(cp_pos + 1);
        while self
            .checkpoints
            .front()
            .is_some_and(|c| c.tick < snap.tick)
        {
            self.checkpoints.pop_front();
        }

        let replay_list: Vec<ClientInputCmd> = self.unacked_inputs.iter().copied().collect();
        let mut replayed_ticks = 0u32;
        for cmd in replay_list {
            let next_state = step_actor_kinematics(
                &self.current_state,
                &cmd,
                &self.move_config,
                self.tick_rate_hz,
                &self.physics,
                &self.static_wall_bodies,
            );
            self.physics
                .step_fixed()
                .map_err(|e| NetContractError::Physics(e.to_string()))?;
            self.current_state = next_state;

            let jolt_snap = self
                .physics
                .save_rollback_state()
                .map_err(|e| NetContractError::Physics(e.to_string()))?;
            self.checkpoints.push_back(RollbackCheckpoint {
                tick: self.physics.tick(),
                jolt_snap,
                actor_state: self.current_state,
            });
            replayed_ticks = replayed_ticks.saturating_add(1);
        }

        self.total_rollbacks = self.total_rollbacks.saturating_add(1);
        self.total_replayed_ticks = self
            .total_replayed_ticks
            .saturating_add(u64::from(replayed_ticks));

        Ok(ReconciliationReport {
            ack_tick: snap.tick,
            last_acked_input_seq: snap.last_acked_input_seq,
            pre_reconcile_error_um: error_um,
            rolled_back: true,
            replayed_ticks,
            converged_position: self.current_state.position,
            physics_digest: self.physics.state_recorder_digest(),
        })
    }
}

/// Authoritative snapshot of a remote peer's transform buffered for smooth interpolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteTransformSnapshot {
    pub tick: Tick,
    pub position: WorldPos,
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub crouching: bool,
}

/// Result of deterministic dual-snapshot interpolation for a remote peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterpolatedRemotePose {
    pub from_tick: Tick,
    pub to_tick: Tick,
    pub position: WorldPos,
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub crouching: bool,
}

/// Deterministic dual-snapshot interpolation buffer for remote peers.
///
/// Interpolates [`WorldPos`] strictly via `i128` integer interpolation (zero float LWC drift)
/// and interpolates yaw angles via shortest-arc [`DetMath`] software trigonometry.
#[derive(Clone, Debug)]
pub struct RemoteInterpolationBuffer {
    max_snapshots: usize,
    snapshots: VecDeque<RemoteTransformSnapshot>,
}

impl Default for RemoteInterpolationBuffer {
    fn default() -> Self {
        Self::new(32)
    }
}

impl RemoteInterpolationBuffer {
    /// Creates a bounded interpolation buffer retaining at most `max_snapshots` frames.
    pub fn new(max_snapshots: usize) -> Self {
        Self {
            max_snapshots: max_snapshots.max(2),
            snapshots: VecDeque::with_capacity(max_snapshots.max(2)),
        }
    }

    /// Number of buffered remote snapshots.
    #[inline]
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    /// Returns `true` if no snapshots have been pushed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Pushes an authoritative remote transform snapshot (ignoring stale out-of-order ticks).
    pub fn push_snapshot(&mut self, snap: RemoteTransformSnapshot) {
        if let Some(last) = self.snapshots.back_mut() {
            if snap.tick < last.tick {
                return;
            }
            if snap.tick == last.tick {
                *last = snap;
                return;
            }
        }
        self.snapshots.push_back(snap);
        while self.snapshots.len() > self.max_snapshots {
            self.snapshots.pop_front();
        }
    }

    /// Samples a deterministic interpolated pose at `(render_tick + subtick_alpha_permille / 1000)`.
    pub fn sample_interpolated(
        &self,
        render_tick: Tick,
        subtick_alpha_permille: u32,
    ) -> Option<InterpolatedRemotePose> {
        let first = self.snapshots.front()?;
        let last = self.snapshots.back()?;
        let clamped_alpha = subtick_alpha_permille.min(1000);
        let sample_milli_tick: u128 =
            u128::from(render_tick.0) * 1000 + u128::from(clamped_alpha);
        let first_mt = u128::from(first.tick.0) * 1000;
        let last_mt = u128::from(last.tick.0) * 1000;

        if sample_milli_tick <= first_mt {
            return Some(InterpolatedRemotePose {
                from_tick: first.tick,
                to_tick: first.tick,
                position: first.position,
                yaw_micro_rad: first.yaw_micro_rad,
                pitch_micro_rad: first.pitch_micro_rad,
                crouching: first.crouching,
            });
        }
        if sample_milli_tick >= last_mt {
            return Some(InterpolatedRemotePose {
                from_tick: last.tick,
                to_tick: last.tick,
                position: last.position,
                yaw_micro_rad: last.yaw_micro_rad,
                pitch_micro_rad: last.pitch_micro_rad,
                crouching: last.crouching,
            });
        }

        // Find bracketing pair (a, b) with a.tick <= sample <= b.tick.
        for idx in 0..(self.snapshots.len() - 1) {
            let a = self.snapshots[idx];
            let b = self.snapshots[idx + 1];
            let a_mt = u128::from(a.tick.0) * 1000;
            let b_mt = u128::from(b.tick.0) * 1000;
            if sample_milli_tick >= a_mt && sample_milli_tick <= b_mt {
                let span = (b_mt - a_mt).max(1);
                let elapsed = sample_milli_tick - a_mt;
                let pos = interpolate_world_pos_i128(a.position, b.position, elapsed, span);
                let t_f64 = (elapsed as f64) / (span as f64);
                let yaw = interpolate_angle_shortest_arc_micro_rad(
                    a.yaw_micro_rad,
                    b.yaw_micro_rad,
                    t_f64,
                );
                let pitch = interpolate_angle_shortest_arc_micro_rad(
                    a.pitch_micro_rad,
                    b.pitch_micro_rad,
                    t_f64,
                );
                return Some(InterpolatedRemotePose {
                    from_tick: a.tick,
                    to_tick: b.tick,
                    position: pos,
                    yaw_micro_rad: yaw,
                    pitch_micro_rad: pitch,
                    crouching: if elapsed * 2 >= span {
                        b.crouching
                    } else {
                        a.crouching
                    },
                });
            }
        }
        None
    }
}

/// Overflow-free `i128` linear interpolation of authoritative [`WorldPos`] micrometers.
#[inline]
pub fn interpolate_world_pos_i128(a: WorldPos, b: WorldPos, num: u128, den: u128) -> WorldPos {
    let den_i = (den.max(1)) as i128;
    let num_i = (num.min(den.max(1))) as i128;
    let [dx, dy, dz] = b.delta_um_i128(a);
    let ix = i128::from(a.0.x) + (dx * num_i) / den_i;
    let iy = i128::from(a.0.y) + (dy * num_i) / den_i;
    let iz = i128::from(a.0.z) + (dz * num_i) / den_i;
    WorldPos::from_micrometers(ix as i64, iy as i64, iz as i64)
}

/// Deterministic shortest-arc angular interpolation in microradians using [`DetMath`].
pub fn interpolate_angle_shortest_arc_micro_rad(a_urad: i32, b_urad: i32, t: f64) -> i32 {
    let a = (a_urad as f64) * 1e-6_f64;
    let b = (b_urad as f64) * 1e-6_f64;
    let diff = b - a;
    let (s, c) = DetMath::sin_cos_f64(diff);
    let shortest_delta = DetMath::atan2_f64(s, c);
    let mut interp = a + t.clamp(0.0, 1.0) * shortest_delta;
    while interp > PI_F64 {
        interp -= TWO_PI_F64;
    }
    while interp <= -PI_F64 {
        interp += TWO_PI_F64;
    }
    DetMath::round_f64(interp * 1_000_000.0_f64) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hitbox_history_ring_rewinds_up_to_250ms_and_rejects_excessive_rewind() {
        let m = MICROMETERS_PER_METER;
        let shooter = EntityId::new(1, 1);
        let target = EntityId::new(2, 1);
        let mut ring = HitboxHistoryRing::new(60, MAX_HITBOX_REWIND_MS).unwrap();
        assert_eq!(ring.max_rewind_ticks(), 15); // 250ms @ 60Hz

        // Target strafes East (+X) at 6 m/s (0.10 m/tick) from x = -0.5m at tick 10 -> x = +1.0m at tick 25.
        for tick_num in 10..=25_u64 {
            let x_um = -500_000 + ((tick_num as i64 - 10) * 100_000);
            let mut map = BTreeMap::new();
            map.insert(
                target,
                HitboxCapsule::from_feet_position(
                    target,
                    2,
                    WorldPos::from_micrometers(x_um, 0, -10 * m),
                    550_000,
                    350_000,
                ),
            );
            ring.record_frame(Tick(tick_num), map);
        }

        // At server tick 25, target is at x = +1.0m. Shooter fires straight along -Z (x = 0.0m)
        // aiming at where target stood at tick 15 (x = 0.0m, rewind = 10 ticks = 166ms <= 250ms)!
        let ray_origin = WorldPos::from_micrometers(0, 1_500_000, 0);
        let ray_dir = DVec3::new(0.0, 0.0, -1.0);

        // Without rewind (tick 25), target at x = +1.0m with radius 0.35m is a clean MISS.
        let no_rewind = ring
            .verify_rewound_shot(
                shooter,
                1,
                false,
                Tick(25),
                Tick(25),
                ray_origin,
                ray_dir,
                50 * m,
                &[],
            )
            .unwrap();
        assert!(no_rewind.is_none(), "current tick 25 position should miss");

        // With 166ms lag compensation (tick 15), rewound capsule at x = 0.0m is a confirmed HIT!
        let hit = ring
            .verify_rewound_shot(
                shooter,
                1,
                false,
                Tick(25),
                Tick(15),
                ray_origin,
                ray_dir,
                50 * m,
                &[],
            )
            .unwrap()
            .expect("rewound shot at tick 15 must hit");
        assert_eq!(hit.target, target);
        assert_eq!(hit.rewound_tick, Tick(15));
        assert!(hit.rewind_ms <= MAX_HITBOX_REWIND_MS);
        assert!(hit.headshot);

        // Requesting >250ms rewind (e.g. tick 5 from tick 25 = 333ms) MUST be rejected!
        let err = ring.verify_rewound_shot(
            shooter,
            1,
            false,
            Tick(25),
            Tick(5),
            ray_origin,
            ray_dir,
            50 * m,
            &[],
        );
        assert!(matches!(
            err,
            Err(NetContractError::RewindWindowExceeded {
                max_ms: MAX_HITBOX_REWIND_MS,
                ..
            })
        ));

        // Solid stone wall between shooter (z=0) and target (z=-10m) blocks lag-compensated hit!
        let stone_wall =
            AoiOccluderAabb::new("shield_wall", [-3 * m, 0, -6 * m], [3 * m, 3 * m, -5 * m])
                .unwrap();
        let blocked = ring
            .verify_rewound_shot(
                shooter,
                1,
                false,
                Tick(25),
                Tick(15),
                ray_origin,
                ray_dir,
                50 * m,
                &[stone_wall],
            )
            .unwrap();
        assert!(blocked.is_none(), "solid stone wall must block rewound shot");
    }

    #[test]
    fn client_prediction_exact_match_skips_rollback_and_jolt_digest_is_bit_identical() {
        let initial = PredictedActorState {
            position: WorldPos::from_micrometers(0, 0, 0),
            velocity_um_per_s: [0; 3],
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        };
        let mut client = ClientPredictionSession::new(
            1,
            EntityId::new(1, 1),
            PhysicsStepConfig::default(),
            ActorMoveConfig::default(),
            initial,
        )
        .unwrap();

        for seq in 1..=8_u32 {
            client
                .predict_tick(ClientInputCmd {
                    sequence: seq,
                    tick: Tick(u64::from(seq)),
                    move_x_q: 1000,
                    move_z_q: 0,
                    aim_yaw_micro_rad: 0,
                    aim_pitch_micro_rad: 0,
                    action_flags: 0,
                    perceived_target_tick: Tick(0),
                })
                .unwrap();
        }
        let digest_before = client.physics.state_recorder_digest();

        // Exact server match at tick 4 (4 * 75_000 = 300_000 um on +X) -> zero rollback!
        let exact_snap = AuthoritativeActorSnapshot {
            tick: Tick(4),
            last_acked_input_seq: 4,
            state: PredictedActorState {
                position: WorldPos::from_micrometers(300_000, 0, 0),
                velocity_um_per_s: [4_500_000, 0, 0],
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
                crouching: false,
                grounded: true,
            },
        };
        let report_exact = client.reconcile_server_snapshot(&exact_snap).unwrap();
        assert!(!report_exact.rolled_back);
        assert_eq!(report_exact.replayed_ticks, 0);
        assert_eq!(report_exact.physics_digest, digest_before);
    }

    #[test]
    fn client_prediction_rolls_back_jolt_state_and_replays_unacked_inputs_deterministically() {
        let initial = PredictedActorState {
            position: WorldPos::from_micrometers(0, 0, 0),
            velocity_um_per_s: [0; 3],
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        };
        let mut client = ClientPredictionSession::new(
            1,
            EntityId::new(1, 1),
            PhysicsStepConfig::default(),
            ActorMoveConfig::default(),
            initial,
        )
        .unwrap();

        // Predict 10 ticks moving forward (-Z).
        for seq in 1..=10_u32 {
            client
                .predict_tick(ClientInputCmd {
                    sequence: seq,
                    tick: Tick(u64::from(seq)),
                    move_x_q: 0,
                    move_z_q: -1000,
                    aim_yaw_micro_rad: 0,
                    aim_pitch_micro_rad: 0,
                    action_flags: 0,
                    perceived_target_tick: Tick(0),
                })
                .unwrap();
        }
        assert_eq!(client.current_tick(), Tick(10));
        assert_eq!(client.unacked_input_count(), 10);

        // Suppose server dropped input #4 (3% loss) so at tick 5 server is 1 tick shorter along -Z!
        // Normal step at 4.5 m/s @ 60Hz = 75_000 μm/tick -> 5 ticks = -375_000 μm; with 1 drop -> -300_000 μm.
        let server_snap_tick5 = AuthoritativeActorSnapshot {
            tick: Tick(5),
            last_acked_input_seq: 5,
            state: PredictedActorState {
                position: WorldPos::from_micrometers(0, 0, -300_000),
                velocity_um_per_s: [0, 0, -4_500_000],
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
                crouching: false,
                grounded: true,
            },
        };

        let report = client
            .reconcile_server_snapshot(&server_snap_tick5)
            .unwrap();
        assert!(report.rolled_back);
        assert_eq!(report.replayed_ticks, 5); // Inputs 6..=10 replayed cleanly!
        assert_eq!(report.pre_reconcile_error_um, 75_000);
        // After replaying 5 ticks (-375_000 μm) from server's -300_000 μm -> exact -675_000 μm!
        assert_eq!(
            report.converged_position,
            WorldPos::from_micrometers(0, 0, -675_000)
        );
        assert_eq!(client.current_tick(), Tick(10));
        assert_eq!(client.unacked_input_count(), 5);
        assert_eq!(client.total_rollbacks(), 1);
        assert_eq!(client.total_replayed_ticks(), 5);
    }

    #[test]
    fn remote_interpolation_uses_i128_worldpos_and_shortest_arc_yaw_wrap() {
        let mut buf = RemoteInterpolationBuffer::new(16);
        let base_km = 5_000_000 * MICROMETERS_PER_METER; // 5,000 km away (LWC stress!)
        // Yaw crosses the +-pi seam: +3.00 rad -> -3.00 rad (shortest arc goes through +-pi, delta = +0.283185 rad).
        buf.push_snapshot(RemoteTransformSnapshot {
            tick: Tick(100),
            position: WorldPos::from_micrometers(base_km, 0, 0),
            yaw_micro_rad: 3_000_000,
            pitch_micro_rad: 0,
            crouching: false,
        });
        buf.push_snapshot(RemoteTransformSnapshot {
            tick: Tick(102),
            position: WorldPos::from_micrometers(base_km + 2_000_000, 0, -4_000_000),
            yaw_micro_rad: -3_000_000,
            pitch_micro_rad: 0,
            crouching: true,
        });

        let mid = buf.sample_interpolated(Tick(101), 0).unwrap();
        assert_eq!(
            mid.position,
            WorldPos::from_micrometers(base_km + 1_000_000, 0, -2_000_000)
        );
        // Shortest-arc midpoint between +3.0 rad and -3.0 rad MUST be near +-pi (|yaw| > 3.10 rad), NOT 0!
        assert!(
            mid.yaw_micro_rad.abs() >= 3_130_000,
            "expected shortest-arc wrap near +-pi, got {} urad",
            mid.yaw_micro_rad
        );
    }
}
