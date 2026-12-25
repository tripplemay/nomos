//! Authoritative Simulation Session (`ServerAuthoritativeSession`), Instant Mid-Match Join
//! (`MidMatchSnapshot`), `T+30` [`WorldPatchTransaction`] Staging/Activation Queue, and
//! [`DeterministicReplayStream`] for [`NetMode::DeterministicReplay`].

use std::collections::{BTreeMap, BTreeSet};

use glam::I64Vec3;
use nomos_core::{CellId, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::{EntityId, SimTransform, SimWorld};
use nomos_physics::{
    BodyCreateDesc, BodyId, BodyMotionKind, ColliderShape, DeterministicPhysicsBackend,
    JoltPhysicsWorld, PhysicsStepConfig,
};
use serde::{Deserialize, Serialize};

use crate::aoi::{
    AntiWallhackAoiFilter, AoiOccluderAabb, ClientReplicatedView, DeltaReplicationPacket,
    ObserverReplicationState, ReplicatedEntityState, TransportChannelKind,
};
use crate::prediction::{
    step_actor_kinematics, ActorMoveConfig, ClientInputCmd, HitboxCapsule, HitboxHistoryRing,
    LagCompHitResult, PredictedActorState,
};
use crate::{
    AntiWallhackAoiPolicy, NetContractError, NetMode, WorldPatchTransaction,
    DEFAULT_PATCH_LOOKAHEAD_TICKS, MAX_HITBOX_REWIND_MS,
};

/// Default shot ray range in micrometers (`150 m`).
pub const DEFAULT_WEAPON_RANGE_UM: i64 = 150 * MICROMETERS_PER_METER;
/// Default damage applied on a confirmed torso hit.
pub const DEFAULT_BODY_DAMAGE: u16 = 45;
/// Default damage applied on a confirmed headshot.
pub const DEFAULT_HEADSHOT_DAMAGE: u16 = 100;

/// Structured RON payload carried inside [`WorldPatchTransaction::patch_ron_payload`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldPatchPayload {
    /// Spawns a solid barricade/cover AABB into both physics & anti-wallhack AOI.
    SpawnBarricade {
        label: String,
        min_um: [i64; 3],
        max_um: [i64; 3],
    },
    /// Opens/removes a previously solid gate/wall occluder by label, opening corridor & LOS.
    OpenGate { occluder_label: String },
    /// Adjusts alert meter across hostile entities inside `cell`.
    AlertPatrolWave {
        cell: CellId,
        alert_delta_permille: u16,
    },
    /// Declarative narrative/objective stage transition (e.g. offline fallback seed).
    TacticalDirective {
        directive_tag: String,
        seed_id: u64,
    },
}

impl WorldPatchPayload {
    /// Serializes this payload to deterministic RON text suitable for [`WorldPatchTransaction`].
    pub fn to_ron_string(&self) -> Result<String, NetContractError> {
        ron::to_string(self).map_err(|e| NetContractError::Serialization(e.to_string()))
    }
}

/// Optional deterministic patrol oscillation attached to an NPC actor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicPatrolSpec {
    pub speed_x_um_per_s: i64,
    pub speed_z_um_per_s: i64,
    pub min_x_um: i64,
    pub max_x_um: i64,
    pub min_z_um: i64,
    pub max_z_um: i64,
    pub dir_sign: i8,
}

/// Authoritative record of a player or NPC actor inside [`ServerAuthoritativeSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionActorRecord {
    pub entity_id: EntityId,
    pub peer_id: Option<u32>,
    pub team_id: u16,
    pub state: PredictedActorState,
    pub health: u16,
    pub max_health: u16,
    pub ammo: u16,
    pub alert_level_permille: u16,
    pub capsule_half_height_um: i64,
    pub capsule_radius_um: i64,
    pub patrol: Option<DeterministicPatrolSpec>,
}

impl SessionActorRecord {
    /// Projects this authoritative actor into its replicable wire state.
    pub fn to_replicated_state(&self) -> ReplicatedEntityState {
        ReplicatedEntityState {
            entity_id: self.entity_id,
            team_id: self.team_id,
            position: self.state.position,
            yaw_micro_rad: self.state.yaw_micro_rad,
            pitch_micro_rad: self.state.pitch_micro_rad,
            velocity_um_per_s: self.state.velocity_um_per_s,
            health: self.health,
            ammo: self.ammo,
            crouching: self.state.crouching,
            grounded: self.state.grounded,
            alert_level_permille: self.alert_level_permille,
        }
    }

    /// Derives the authoritative vertical [`HitboxCapsule`] for the current stance.
    pub fn to_hitbox_capsule(&self, move_config: &ActorMoveConfig) -> HitboxCapsule {
        let half_h = if self.state.crouching {
            move_config.crouching_half_height_um
        } else {
            self.capsule_half_height_um
        };
        HitboxCapsule::from_feet_position(
            self.entity_id,
            self.team_id,
            self.state.position,
            half_h,
            self.capsule_radius_um,
        )
    }
}

/// Summary of mutations performed during a single [`ServerAuthoritativeSession::step_tick`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerTickSummary {
    pub tick: Tick,
    pub activated_patch_ids: Vec<u64>,
    pub confirmed_hits: Vec<LagCompHitResult>,
    pub sim_world_blake3: [u8; 32],
    pub physics_blake3: [u8; 32],
}

/// Canonical inner body of [`MidMatchSnapshot`] hashed with BLAKE3 for integrity verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MidMatchSnapshotBody {
    snapshot_tick: Tick,
    mode: NetMode,
    anchor_cell: CellId,
    tick_rate_hz: u32,
    move_config: ActorMoveConfig,
    actors: Vec<SessionActorRecord>,
    peer_channels: Vec<(u32, TransportChannelKind)>,
    static_occluders: Vec<AoiOccluderAabb>,
    active_patches: Vec<WorldPatchTransaction>,
    pending_patches: Vec<WorldPatchTransaction>,
    sim_world_blake3: [u8; 32],
    physics_blake3: [u8; 32],
}

/// Self-verifying BLAKE3 snapshot enabling `<0.5s` instant mid-match join and deterministic replay genesis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidMatchSnapshot {
    pub snapshot_tick: Tick,
    pub mode: NetMode,
    pub anchor_cell: CellId,
    pub tick_rate_hz: u32,
    pub move_config: ActorMoveConfig,
    pub actors: Vec<SessionActorRecord>,
    pub peer_channels: Vec<(u32, TransportChannelKind)>,
    pub static_occluders: Vec<AoiOccluderAabb>,
    pub active_patches: Vec<WorldPatchTransaction>,
    pub pending_patches: Vec<WorldPatchTransaction>,
    pub sim_world_blake3: [u8; 32],
    pub physics_blake3: [u8; 32],
    pub snapshot_blake3: [u8; 32],
}

impl MidMatchSnapshot {
    fn compute_digest(body: &MidMatchSnapshotBody) -> Result<[u8; 32], NetContractError> {
        let canonical = ron::to_string(body)
            .map_err(|e| NetContractError::Serialization(e.to_string()))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_MID_MATCH_SNAPSHOT_V1");
        hasher.update(canonical.as_bytes());
        Ok(*hasher.finalize().as_bytes())
    }

    fn body(&self) -> MidMatchSnapshotBody {
        MidMatchSnapshotBody {
            snapshot_tick: self.snapshot_tick,
            mode: self.mode,
            anchor_cell: self.anchor_cell,
            tick_rate_hz: self.tick_rate_hz,
            move_config: self.move_config,
            actors: self.actors.clone(),
            peer_channels: self.peer_channels.clone(),
            static_occluders: self.static_occluders.clone(),
            active_patches: self.active_patches.clone(),
            pending_patches: self.pending_patches.clone(),
            sim_world_blake3: self.sim_world_blake3,
            physics_blake3: self.physics_blake3,
        }
    }

    /// Verifies the BLAKE3 digest of this snapshot, rejecting any corruption or tampering.
    pub fn verify_integrity(&self) -> Result<(), NetContractError> {
        let expected = Self::compute_digest(&self.body())?;
        if expected != self.snapshot_blake3 {
            return Err(NetContractError::SnapshotDigestMismatch(self.snapshot_tick));
        }
        Ok(())
    }

    /// Serializes this snapshot to compact RON wire bytes.
    pub fn to_ron_bytes(&self) -> Result<Vec<u8>, NetContractError> {
        ron::to_string(self)
            .map(String::into_bytes)
            .map_err(|e| NetContractError::Serialization(e.to_string()))
    }

    /// Deserializes and verifies a [`MidMatchSnapshot`] from RON wire bytes.
    pub fn from_ron_bytes_verified(bytes: &[u8]) -> Result<Self, NetContractError> {
        let text = core::str::from_utf8(bytes)
            .map_err(|e| NetContractError::Serialization(e.to_string()))?;
        let snap: Self =
            ron::from_str(text).map_err(|e| NetContractError::Serialization(e.to_string()))?;
        snap.verify_integrity()?;
        Ok(snap)
    }

    /// Hydrates a late-joining client's [`ClientReplicatedView`] immediately from this verified snapshot.
    pub fn hydrate_client_view(&self) -> Result<ClientReplicatedView, NetContractError> {
        self.verify_integrity()?;
        let mut view = ClientReplicatedView::new();
        if let Some(first) = self.actors.first() {
            let deltas = self
                .actors
                .iter()
                .map(|a| a.to_replicated_state().to_delta(crate::aoi::COMP_ALL))
                .collect();
            let bootstrap_pkt = DeltaReplicationPacket {
                tick: self.snapshot_tick,
                packet_seq: 1,
                channel: TransportChannelKind::Udp,
                observer_entity: first.entity_id,
                ack_input_seq: 0,
                observer_state: first.to_replicated_state(),
                entity_deltas: deltas,
                purged_entities: Vec::new(),
                staged_patches: self.pending_patches.clone(),
            };
            view.apply_delta_packet(&bootstrap_pkt);
        }
        Ok(view)
    }
}

/// Complete deterministic input & patch log for [`NetMode::DeterministicReplay`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicReplayStream {
    pub initial_snapshot: MidMatchSnapshot,
    pub tick_inputs: BTreeMap<Tick, Vec<(u32, ClientInputCmd)>>,
    pub scheduled_patches: Vec<WorldPatchTransaction>,
    pub expected_final_tick: Tick,
    pub expected_sim_blake3: [u8; 32],
    pub expected_physics_blake3: [u8; 32],
    pub expected_activated_patches: Vec<(Tick, u64)>,
}

/// Verification report produced by [`DeterministicReplayStream::replay_and_verify`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayVerificationReport {
    pub ticks_replayed: u64,
    pub final_tick: Tick,
    pub sim_blake3: [u8; 32],
    pub physics_blake3: [u8; 32],
    pub activated_patches: Vec<(Tick, u64)>,
    pub bit_exact_match: bool,
}

impl DeterministicReplayStream {
    /// Replays every tick from `initial_snapshot` in [`NetMode::DeterministicReplay`] and verifies
    /// 100% bit-exact BLAKE3 parity for both `SimWorld`, `JoltPhysicsWorld`, and `WorldPatchTransaction`
    /// activation ticks.
    pub fn replay_and_verify(&self) -> Result<ReplayVerificationReport, NetContractError> {
        self.initial_snapshot.verify_integrity()?;
        let mut session = ServerAuthoritativeSession::restore_from_mid_match_snapshot(
            &self.initial_snapshot,
            NetMode::DeterministicReplay,
            AntiWallhackAoiPolicy::default(),
        )?;

        // Stage patches on the exact ticks they were proposed.
        let mut patches_by_proposed: BTreeMap<Tick, Vec<WorldPatchTransaction>> = BTreeMap::new();
        for patch in &self.scheduled_patches {
            patches_by_proposed
                .entry(patch.proposed_at_tick)
                .or_default()
                .push(patch.clone());
        }

        let start_tick = session.current_tick();
        let total_ticks = self
            .expected_final_tick
            .ticks_since(start_tick)
            .ok_or_else(|| {
                NetContractError::ReplayMismatch(format!(
                    "expected_final_tick {:?} precedes start_tick {:?}",
                    self.expected_final_tick, start_tick
                ))
            })?;

        // Stage any patches proposed at genesis before stepping.
        if let Some(genesis_patches) = patches_by_proposed.remove(&start_tick) {
            for tx in genesis_patches {
                session.stage_world_patch(tx, 0)?;
            }
        }

        for _ in 0..total_ticks {
            let next_tick = session
                .current_tick()
                .next()
                .ok_or(NetContractError::ActivationTickOverflow(
                    session.current_tick(),
                    1,
                ))?;
            if let Some(cmds) = self.tick_inputs.get(&next_tick) {
                for &(peer_id, cmd) in cmds {
                    session.submit_peer_input(peer_id, cmd);
                }
            }
            let _ = session.step_tick()?;

            // Stage any patches proposed at the tick we just reached.
            if let Some(proposed_now) = patches_by_proposed.remove(&next_tick) {
                for tx in proposed_now {
                    session.stage_world_patch(tx, 0)?;
                }
            }
        }

        let sim_blake3 = session.sim_world_blake3();
        let physics_blake3 = session.physics_blake3();
        let activated_patches = session.activated_patches().to_vec();

        if sim_blake3 != self.expected_sim_blake3 {
            return Err(NetContractError::ReplayMismatch(
                "SimWorld BLAKE3 digest diverged during DeterministicReplay".to_owned(),
            ));
        }
        if physics_blake3 != self.expected_physics_blake3 {
            return Err(NetContractError::ReplayMismatch(
                "JoltPhysicsWorld BLAKE3 digest diverged during DeterministicReplay".to_owned(),
            ));
        }
        if activated_patches != self.expected_activated_patches {
            return Err(NetContractError::ReplayMismatch(format!(
                "WorldPatchTransaction activation schedule diverged: expected {:?}, got {:?}",
                self.expected_activated_patches, activated_patches
            )));
        }

        Ok(ReplayVerificationReport {
            ticks_replayed: total_ticks,
            final_tick: session.current_tick(),
            sim_blake3,
            physics_blake3,
            activated_patches,
            bit_exact_match: true,
        })
    }
}

/// Authoritative server session driving fixed-step [`SimWorld`] + [`JoltPhysicsWorld`],
/// 250ms [`HitboxHistoryRing`], [`AntiWallhackAoiFilter`], `T+30` [`WorldPatchTransaction`] queue,
/// instant [`MidMatchSnapshot`], and [`DeterministicReplayStream`].
pub struct ServerAuthoritativeSession {
    mode: NetMode,
    physics_config: PhysicsStepConfig,
    move_config: ActorMoveConfig,
    sim_world: SimWorld,
    physics: JoltPhysicsWorld,
    static_wall_bodies: BTreeSet<BodyId>,
    wall_bodies_by_label: BTreeMap<String, Vec<BodyId>>,
    actors: BTreeMap<EntityId, SessionActorRecord>,
    actor_bodies: BTreeMap<EntityId, BodyId>,
    peer_entities: BTreeMap<u32, EntityId>,
    peer_channels: BTreeMap<u32, TransportChannelKind>,
    peer_last_acked_seq: BTreeMap<u32, u32>,
    peer_processed_seqs: BTreeMap<u32, BTreeSet<u32>>,
    peer_baselines: BTreeMap<u32, ObserverReplicationState>,
    peer_delivered_patch_ids: BTreeMap<u32, BTreeSet<u64>>,
    queued_inputs: BTreeMap<u32, Vec<ClientInputCmd>>,
    hitbox_history: HitboxHistoryRing,
    aoi_filter: AntiWallhackAoiFilter,
    pending_patches: BTreeMap<Tick, Vec<WorldPatchTransaction>>,
    active_patches_full: Vec<WorldPatchTransaction>,
    activated_patches: Vec<(Tick, u64)>,
    combat_hits: Vec<LagCompHitResult>,
    replay_inputs: BTreeMap<Tick, Vec<(u32, ClientInputCmd)>>,
    replay_patches: Vec<WorldPatchTransaction>,
}

impl ServerAuthoritativeSession {
    /// Creates a new authoritative session with floor collider, AOI filter, and 250ms hitbox ring.
    pub fn new(
        mode: NetMode,
        physics_config: PhysicsStepConfig,
        aoi_policy: AntiWallhackAoiPolicy,
    ) -> Result<Self, NetContractError> {
        if physics_config.tick_rate_hz == 0 {
            return Err(NetContractError::InvalidTickRate);
        }
        let move_config = ActorMoveConfig::default();
        let mut physics = JoltPhysicsWorld::new(physics_config)
            .map_err(|e| NetContractError::Physics(e.to_string()))?;

        // Static floor plane at y = 0m.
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
        physics.optimize_broad_phase();

        let hitbox_history =
            HitboxHistoryRing::new(physics_config.tick_rate_hz, MAX_HITBOX_REWIND_MS)?;

        Ok(Self {
            mode,
            physics_config,
            move_config,
            sim_world: SimWorld::new(),
            physics,
            static_wall_bodies: BTreeSet::new(),
            wall_bodies_by_label: BTreeMap::new(),
            actors: BTreeMap::new(),
            actor_bodies: BTreeMap::new(),
            peer_entities: BTreeMap::new(),
            peer_channels: BTreeMap::new(),
            peer_last_acked_seq: BTreeMap::new(),
            peer_processed_seqs: BTreeMap::new(),
            peer_baselines: BTreeMap::new(),
            peer_delivered_patch_ids: BTreeMap::new(),
            queued_inputs: BTreeMap::new(),
            hitbox_history,
            aoi_filter: AntiWallhackAoiFilter::new(aoi_policy),
            pending_patches: BTreeMap::new(),
            active_patches_full: Vec::new(),
            activated_patches: Vec::new(),
            combat_hits: Vec::new(),
            replay_inputs: BTreeMap::new(),
            replay_patches: Vec::new(),
        })
    }

    /// Operating network/replay mode.
    #[inline]
    pub const fn mode(&self) -> NetMode {
        self.mode
    }

    /// Current authoritative [`Tick`].
    #[inline]
    pub const fn current_tick(&self) -> Tick {
        self.sim_world.tick()
    }

    /// Authoritative [`SimWorld`] BLAKE3 state digest.
    #[inline]
    pub fn sim_world_blake3(&self) -> [u8; 32] {
        self.sim_world.state_hash_blake3()
    }

    /// Authoritative [`JoltPhysicsWorld`] BLAKE3 state digest.
    #[inline]
    pub fn physics_blake3(&self) -> [u8; 32] {
        self.physics.state_recorder_digest()
    }

    /// Read-only access to the authoritative AOI filter.
    #[inline]
    pub fn aoi_filter(&self) -> &AntiWallhackAoiFilter {
        &self.aoi_filter
    }

    /// Read-only access to the 250ms hitbox history ring.
    #[inline]
    pub fn hitbox_history(&self) -> &HitboxHistoryRing {
        &self.hitbox_history
    }

    /// Returns all activated `(Tick, transaction_id)` pairs in execution order.
    #[inline]
    pub fn activated_patches(&self) -> &[(Tick, u64)] {
        &self.activated_patches
    }

    /// Returns all confirmed lag-compensated combat hits recorded so far.
    #[inline]
    pub fn combat_hits(&self) -> &[LagCompHitResult] {
        &self.combat_hits
    }

    /// Looks up an actor record by [`EntityId`].
    #[inline]
    pub fn actor(&self, entity: EntityId) -> Option<&SessionActorRecord> {
        self.actors.get(&entity)
    }

    /// Looks up the [`EntityId`] owned by `peer_id`.
    #[inline]
    pub fn peer_entity(&self, peer_id: u32) -> Option<EntityId> {
        self.peer_entities.get(&peer_id).copied()
    }

    /// Adds a solid static wall/gate collider to BOTH [`JoltPhysicsWorld`] and [`AntiWallhackAoiFilter`].
    pub fn add_static_wall(
        &mut self,
        occluder: AoiOccluderAabb,
    ) -> Result<BodyId, NetContractError> {
        let (center, half_extents_um) = occluder.center_and_half_extents();
        let body_id = self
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
        self.static_wall_bodies.insert(body_id);
        self.wall_bodies_by_label
            .entry(occluder.label.clone())
            .or_default()
            .push(body_id);
        self.aoi_filter.add_occluder(occluder);
        Ok(body_id)
    }

    /// Spawns a player-controlled peer actor into `SimWorld` and `JoltPhysicsWorld`.
    pub fn spawn_player(
        &mut self,
        peer_id: u32,
        channel: TransportChannelKind,
        team_id: u16,
        position: WorldPos,
        yaw_micro_rad: i32,
        ammo: u16,
    ) -> Result<EntityId, NetContractError> {
        let entity_id = self.sim_world.spawn();
        let state = PredictedActorState {
            position,
            velocity_um_per_s: [0; 3],
            yaw_micro_rad,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        };
        let record = SessionActorRecord {
            entity_id,
            peer_id: Some(peer_id),
            team_id,
            state,
            health: 100,
            max_health: 100,
            ammo,
            alert_level_permille: 0,
            capsule_half_height_um: self.move_config.standing_half_height_um,
            capsule_radius_um: self.move_config.capsule_radius_um,
            patrol: None,
        };
        self.register_actor_internal(record, Some((peer_id, channel)))?;
        Ok(entity_id)
    }

    /// Spawns a server-controlled NPC/sentry actor with optional deterministic patrol motion.
    pub fn spawn_npc(
        &mut self,
        team_id: u16,
        position: WorldPos,
        yaw_micro_rad: i32,
        health: u16,
        patrol: Option<DeterministicPatrolSpec>,
    ) -> Result<EntityId, NetContractError> {
        let entity_id = self.sim_world.spawn();
        let state = PredictedActorState {
            position,
            velocity_um_per_s: [0; 3],
            yaw_micro_rad,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        };
        let record = SessionActorRecord {
            entity_id,
            peer_id: None,
            team_id,
            state,
            health,
            max_health: health,
            ammo: 30,
            alert_level_permille: 0,
            capsule_half_height_um: self.move_config.standing_half_height_um,
            capsule_radius_um: self.move_config.capsule_radius_um,
            patrol,
        };
        self.register_actor_internal(record, None)?;
        Ok(entity_id)
    }

    fn register_actor_internal(
        &mut self,
        record: SessionActorRecord,
        peer_info: Option<(u32, TransportChannelKind)>,
    ) -> Result<(), NetContractError> {
        self.sim_world
            .insert_component(
                record.entity_id,
                SimTransform {
                    position: record.state.position,
                    yaw_micro_rad: record.state.yaw_micro_rad,
                    pitch_micro_rad: record.state.pitch_micro_rad,
                },
            )
            .map_err(|e| NetContractError::Ecs(e.to_string()))?;

        let cap_center = record.state.position.saturating_translate(I64Vec3::new(
            0,
            record
                .capsule_half_height_um
                .saturating_add(record.capsule_radius_um),
            0,
        ));
        let body_id = self
            .physics
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Capsule {
                    half_cylinder_height_um: record.capsule_half_height_um,
                    radius_um: record.capsule_radius_um,
                },
                position: cap_center,
                yaw_micro_rad: record.state.yaw_micro_rad,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .map_err(|e| NetContractError::Physics(e.to_string()))?;
        self.physics.optimize_broad_phase();

        self.actor_bodies.insert(record.entity_id, body_id);
        self.actors.insert(record.entity_id, record);

        if let Some((peer_id, channel)) = peer_info {
            self.peer_entities.insert(peer_id, record.entity_id);
            self.peer_channels.insert(peer_id, channel);
            self.peer_last_acked_seq.entry(peer_id).or_insert(0);
            self.peer_processed_seqs.entry(peer_id).or_default();
            self.peer_baselines.entry(peer_id).or_default();
            self.peer_delivered_patch_ids.entry(peer_id).or_default();
        }
        self.record_current_hitboxes();
        Ok(())
    }

    /// Queues an inbound [`ClientInputCmd`] from `peer_id` for authoritative processing.
    pub fn submit_peer_input(&mut self, peer_id: u32, cmd: ClientInputCmd) {
        self.queued_inputs.entry(peer_id).or_default().push(cmd);
    }

    /// Verifies and stages a `T+30` [`WorldPatchTransaction`] into the two-phase activation queue.
    pub fn stage_world_patch(
        &mut self,
        tx: WorldPatchTransaction,
        min_lookahead_ticks: u64,
    ) -> Result<(), NetContractError> {
        tx.verify_ready_for_staging(self.current_tick(), min_lookahead_ticks)?;
        self.pending_patches
            .entry(tx.activate_at_tick)
            .or_default()
            .push(tx.clone());
        self.replay_patches.push(tx);
        Ok(())
    }

    /// Convenience helper scheduling a structured [`WorldPatchPayload`] at `current_tick + 30`.
    pub fn schedule_t_plus_30_patch(
        &mut self,
        transaction_id: u64,
        target_cell: CellId,
        generative_slot_id: impl Into<String>,
        payload: &WorldPatchPayload,
    ) -> Result<WorldPatchTransaction, NetContractError> {
        let ron_text = payload.to_ron_string()?;
        let tx = WorldPatchTransaction::schedule_new(
            transaction_id,
            self.current_tick(),
            DEFAULT_PATCH_LOOKAHEAD_TICKS,
            target_cell,
            generative_slot_id,
            ron_text,
        )?;
        self.stage_world_patch(tx.clone(), DEFAULT_PATCH_LOOKAHEAD_TICKS)?;
        Ok(tx)
    }

    /// Advances the authoritative simulation by 1 fixed tick:
    /// 1. Activates any staged [`WorldPatchTransaction`] scheduled for `next_tick`.
    /// 2. Steps player inputs (movement + 250ms lag-compensated shooting) and NPC patrols.
    /// 3. Steps `JoltPhysicsWorld`, syncs `SimWorld` transforms, and records `HitboxHistoryRing`.
    pub fn step_tick(&mut self) -> Result<ServerTickSummary, NetContractError> {
        let next_tick = self
            .sim_world
            .advance_tick()
            .map_err(|e| NetContractError::Ecs(e.to_string()))?;

        // 1. Activate any T+30 WorldPatchTransactions scheduled for this exact tick!
        let mut activated_patch_ids = Vec::new();
        if let Some(due_patches) = self.pending_patches.remove(&next_tick) {
            for tx in due_patches {
                self.apply_activated_patch(&tx)?;
                activated_patch_ids.push(tx.transaction_id);
                self.activated_patches.push((next_tick, tx.transaction_id));
                self.active_patches_full.push(tx);
            }
        }

        // 2. Drain & execute per-peer queued inputs deterministically by peer_id order.
        //    Handles jitter-induced packet clumping (up to 4 commands/tick) and minor out-of-order
        //    arrivals without dropping critical fire commands.
        let mut applied_this_tick: Vec<(u32, ClientInputCmd)> = Vec::new();
        let mut confirmed_hits: Vec<LagCompHitResult> = Vec::new();

        let peer_ids: Vec<u32> = self.peer_entities.keys().copied().collect();
        for peer_id in peer_ids {
            let Some(&entity_id) = self.peer_entities.get(&peer_id) else {
                continue;
            };
            let mut cmds = self.queued_inputs.remove(&peer_id).unwrap_or_default();
            cmds.sort_by_key(|c| c.sequence);

            let processed = self.peer_processed_seqs.entry(peer_id).or_default();
            let mut batch: Vec<ClientInputCmd> = Vec::new();
            let mut remaining: Vec<ClientInputCmd> = Vec::new();
            for cmd in cmds {
                if processed.contains(&cmd.sequence) {
                    continue;
                }
                if batch.len() < 4 {
                    processed.insert(cmd.sequence);
                    batch.push(cmd);
                } else {
                    remaining.push(cmd);
                }
            }
            // Keep processed sequence history bounded (last 256 seqs).
            while processed.len() > 256 {
                if let Some(&oldest) = processed.iter().next() {
                    processed.remove(&oldest);
                } else {
                    break;
                }
            }
            if !remaining.is_empty() {
                self.queued_inputs.insert(peer_id, remaining);
            }

            for cmd in batch {
                let ack = self.peer_last_acked_seq.entry(peer_id).or_insert(0);
                if cmd.sequence > *ack {
                    *ack = cmd.sequence;
                }
                applied_this_tick.push((peer_id, cmd));

                if let Some(actor) = self.actors.get(&entity_id).copied() {
                    let next_state = step_actor_kinematics(
                        &actor.state,
                        &cmd,
                        &self.move_config,
                        self.physics_config.tick_rate_hz,
                        &self.physics,
                        &self.static_wall_bodies,
                    );
                    if let Some(mut_actor) = self.actors.get_mut(&entity_id) {
                        mut_actor.state = next_state;
                    }

                    // Process lag-compensated weapon fire with strict L2 ammo monotonicity.
                    if cmd.is_firing() && actor.ammo > 0 {
                        if let Some(mut_actor) = self.actors.get_mut(&entity_id) {
                            mut_actor.ammo = mut_actor.ammo.saturating_sub(1);
                        }
                        let eye_offset = if next_state.crouching {
                            1_050_000_i64
                        } else {
                            1_550_000_i64
                        };
                        let ray_origin = next_state
                            .position
                            .saturating_translate(I64Vec3::new(0, eye_offset, 0));
                        let ray_dir = cmd.aim_direction_f64();

                        // Rewind hitboxes to shooter's perceived tick (up to MAX_HITBOX_REWIND_MS = 250ms).
                        if let Ok(Some(hit)) = self.hitbox_history.verify_rewound_shot(
                            entity_id,
                            actor.team_id,
                            false,
                            next_tick,
                            cmd.perceived_target_tick,
                            ray_origin,
                            ray_dir,
                            DEFAULT_WEAPON_RANGE_UM,
                            &self.aoi_filter.occluders,
                        ) {
                            let dmg = if hit.headshot {
                                DEFAULT_HEADSHOT_DAMAGE
                            } else {
                                DEFAULT_BODY_DAMAGE
                            };
                            if let Some(victim) = self.actors.get_mut(&hit.target) {
                                victim.health = victim.health.saturating_sub(dmg);
                                victim.alert_level_permille =
                                    victim.alert_level_permille.saturating_add(500).min(1000);
                            }
                            self.combat_hits.push(hit);
                            confirmed_hits.push(hit);
                        }
                    }
                }
            }
        }

        if !applied_this_tick.is_empty() {
            self.replay_inputs.insert(next_tick, applied_this_tick);
        }

        // 3. Advance deterministic NPC patrols.
        let hz = i64::from(self.physics_config.tick_rate_hz.max(1));
        for actor in self.actors.values_mut() {
            if actor.health == 0 {
                actor.state.velocity_um_per_s = [0; 3];
                continue;
            }
            if let Some(mut patrol) = actor.patrol {
                let sign = i64::from(if patrol.dir_sign >= 0 { 1 } else { -1 });
                let vx = patrol.speed_x_um_per_s.saturating_mul(sign);
                let vz = patrol.speed_z_um_per_s.saturating_mul(sign);
                let mut nx = actor.state.position.0.x.saturating_add(vx / hz);
                let mut nz = actor.state.position.0.z.saturating_add(vz / hz);

                if nx >= patrol.max_x_um {
                    nx = patrol.max_x_um;
                    patrol.dir_sign = -1;
                } else if nx <= patrol.min_x_um {
                    nx = patrol.min_x_um;
                    patrol.dir_sign = 1;
                }
                if nz >= patrol.max_z_um {
                    nz = patrol.max_z_um;
                    patrol.dir_sign = -1;
                } else if nz <= patrol.min_z_um {
                    nz = patrol.min_z_um;
                    patrol.dir_sign = 1;
                }
                actor.state.position = WorldPos::from_micrometers(nx, actor.state.position.0.y, nz);
                actor.state.velocity_um_per_s = [vx, 0, vz];
                actor.patrol = Some(patrol);
            }
        }

        // 4. Step deterministic JoltPhysicsWorld and write authoritative transforms into SimWorld.
        self.physics
            .step_fixed()
            .map_err(|e| NetContractError::Physics(e.to_string()))?;

        for (&entity_id, actor) in &self.actors {
            self.sim_world
                .insert_component(
                    entity_id,
                    SimTransform {
                        position: actor.state.position,
                        yaw_micro_rad: actor.state.yaw_micro_rad,
                        pitch_micro_rad: actor.state.pitch_micro_rad,
                    },
                )
                .map_err(|e| NetContractError::Ecs(e.to_string()))?;
        }

        // 5. Record hitbox capsules at next_tick for subsequent 250ms lag-comp verification.
        self.record_current_hitboxes();

        Ok(ServerTickSummary {
            tick: next_tick,
            activated_patch_ids,
            confirmed_hits,
            sim_world_blake3: self.sim_world.state_hash_blake3(),
            physics_blake3: self.physics.state_recorder_digest(),
        })
    }

    fn apply_activated_patch(
        &mut self,
        tx: &WorldPatchTransaction,
    ) -> Result<(), NetContractError> {
        let actual = *blake3::hash(tx.patch_ron_payload.as_bytes()).as_bytes();
        if actual != tx.payload_blake3 {
            return Err(NetContractError::PayloadDigestMismatch(tx.transaction_id));
        }
        if let Ok(payload) = ron::from_str::<WorldPatchPayload>(&tx.patch_ron_payload) {
            match payload {
                WorldPatchPayload::SpawnBarricade {
                    label,
                    min_um,
                    max_um,
                } => {
                    let occ = AoiOccluderAabb::new(label, min_um, max_um)?;
                    self.add_static_wall(occ)?;
                }
                WorldPatchPayload::OpenGate { occluder_label } => {
                    self.aoi_filter.remove_occluder_by_label(&occluder_label);
                    if let Some(body_ids) = self.wall_bodies_by_label.remove(&occluder_label) {
                        for id in body_ids {
                            self.static_wall_bodies.remove(&id);
                        }
                    }
                }
                WorldPatchPayload::AlertPatrolWave {
                    cell,
                    alert_delta_permille,
                } => {
                    for actor in self.actors.values_mut() {
                        if actor.peer_id.is_none() && actor.state.position.cell_id() == cell {
                            actor.alert_level_permille = actor
                                .alert_level_permille
                                .saturating_add(alert_delta_permille)
                                .min(1000);
                        }
                    }
                }
                WorldPatchPayload::TacticalDirective { .. } => {}
            }
        }
        Ok(())
    }

    fn record_current_hitboxes(&mut self) {
        let mut capsules = BTreeMap::new();
        for (&entity_id, actor) in &self.actors {
            if actor.health > 0 {
                capsules.insert(entity_id, actor.to_hitbox_capsule(&self.move_config));
            }
        }
        self.hitbox_history
            .record_frame(self.current_tick(), capsules);
    }

    /// Builds an Anti-DMA-Wallhack AOI-filtered, Iris-delta [`DeltaReplicationPacket`] for `peer_id`.
    pub fn build_delta_packet_for_peer(
        &mut self,
        peer_id: u32,
        packet_seq: u32,
    ) -> Result<DeltaReplicationPacket, NetContractError> {
        let entity_id = *self
            .peer_entities
            .get(&peer_id)
            .ok_or(NetContractError::UnknownPeer(peer_id))?;
        let observer = self
            .actors
            .get(&entity_id)
            .ok_or(NetContractError::UnknownEntity(entity_id))?
            .to_replicated_state();
        let channel = self
            .peer_channels
            .get(&peer_id)
            .copied()
            .unwrap_or(TransportChannelKind::Udp);
        let ack_input_seq = self.peer_last_acked_seq.get(&peer_id).copied().unwrap_or(0);

        let all_entities: BTreeMap<EntityId, ReplicatedEntityState> = self
            .actors
            .iter()
            .map(|(&id, rec)| (id, rec.to_replicated_state()))
            .collect();

        // Piggyback all pending T+30 patches not yet acknowledged by this peer.
        let delivered = self.peer_delivered_patch_ids.entry(peer_id).or_default();
        let mut staged_patches = Vec::new();
        for txs in self.pending_patches.values() {
            for tx in txs {
                if !delivered.contains(&tx.transaction_id) {
                    staged_patches.push(tx.clone());
                }
            }
        }

        let current_tick = self.current_tick();
        let baseline = self.peer_baselines.entry(peer_id).or_default();

        let (packet, _dirty) = baseline.build_delta_packet(
            current_tick,
            packet_seq,
            channel,
            &observer,
            ack_input_seq,
            &all_entities,
            &self.aoi_filter,
            Some((&self.physics, &self.static_wall_bodies)),
            staged_patches,
        );
        Ok(packet)
    }

    /// Marks `tx_id` as reliably received by `peer_id` so subsequent delta packets omit retransmitting it.
    pub fn acknowledge_patch_delivery(&mut self, peer_id: u32, tx_id: u64) {
        self.peer_delivered_patch_ids
            .entry(peer_id)
            .or_default()
            .insert(tx_id);
    }

    /// Captures a complete authoritative [`MidMatchSnapshot`] signed with BLAKE3.
    pub fn capture_mid_match_snapshot(&self) -> Result<MidMatchSnapshot, NetContractError> {
        let pending_patches: Vec<WorldPatchTransaction> = self
            .pending_patches
            .values()
            .flat_map(|v| v.iter().cloned())
            .collect();
        let actors: Vec<SessionActorRecord> = self.actors.values().copied().collect();
        let peer_channels: Vec<(u32, TransportChannelKind)> =
            self.peer_channels.iter().map(|(&k, &v)| (k, v)).collect();

        let body = MidMatchSnapshotBody {
            snapshot_tick: self.current_tick(),
            mode: self.mode,
            anchor_cell: self.physics_config.anchor_cell,
            tick_rate_hz: self.physics_config.tick_rate_hz,
            move_config: self.move_config,
            actors,
            peer_channels,
            static_occluders: self.aoi_filter.occluders.clone(),
            active_patches: self.active_patches_full.clone(),
            pending_patches,
            sim_world_blake3: self.sim_world_blake3(),
            physics_blake3: self.physics_blake3(),
        };
        let snapshot_blake3 = MidMatchSnapshot::compute_digest(&body)?;
        Ok(MidMatchSnapshot {
            snapshot_tick: body.snapshot_tick,
            mode: body.mode,
            anchor_cell: body.anchor_cell,
            tick_rate_hz: body.tick_rate_hz,
            move_config: body.move_config,
            actors: body.actors,
            peer_channels: body.peer_channels,
            static_occluders: body.static_occluders,
            active_patches: body.active_patches,
            pending_patches: body.pending_patches,
            sim_world_blake3: body.sim_world_blake3,
            physics_blake3: body.physics_blake3,
            snapshot_blake3,
        })
    }

    /// Captures an AOI-filtered [`MidMatchSnapshot`] for a late-joining peer so occluded enemies
    /// are NEVER leaked during mid-match room join!
    pub fn capture_mid_match_snapshot_for_joiner(
        &self,
        joining_peer_id: u32,
        joining_team_id: u16,
        spawn_position: WorldPos,
    ) -> Result<MidMatchSnapshot, NetContractError> {
        let mut full = self.capture_mid_match_snapshot()?;
        let synthetic_observer = EntityId::new(u32::MAX - joining_peer_id, 1);
        full.actors.retain(|actor| {
            self.aoi_filter.can_replicate_entity(
                synthetic_observer,
                joining_team_id,
                spawn_position,
                actor.entity_id,
                actor.team_id,
                actor.state.position,
                Some((&self.physics, &self.static_wall_bodies)),
            )
        });
        full.snapshot_blake3 = MidMatchSnapshot::compute_digest(&full.body())?;
        Ok(full)
    }

    /// Reconstructs a deterministic [`ServerAuthoritativeSession`] from a verified [`MidMatchSnapshot`].
    pub fn restore_from_mid_match_snapshot(
        snapshot: &MidMatchSnapshot,
        mode: NetMode,
        aoi_policy: AntiWallhackAoiPolicy,
    ) -> Result<Self, NetContractError> {
        snapshot.verify_integrity()?;
        let physics_config = PhysicsStepConfig {
            tick_rate_hz: snapshot.tick_rate_hz,
            cross_platform_deterministic: true,
            double_precision_rvec3: true,
            anchor_cell: snapshot.anchor_cell,
        };
        let mut session = Self::new(mode, physics_config, aoi_policy)?;
        session.move_config = snapshot.move_config;

        for occ in &snapshot.static_occluders {
            session.add_static_wall(occ.clone())?;
        }

        let channel_map: BTreeMap<u32, TransportChannelKind> =
            snapshot.peer_channels.iter().copied().collect();

        // Spawn actors in strictly ascending EntityId.index order to preserve deterministic EntityIds.
        let mut sorted_actors = snapshot.actors.clone();
        sorted_actors.sort_by_key(|a| a.entity_id.index);
        for actor in sorted_actors {
            let spawned_id = session.sim_world.spawn();
            let mut restored = actor;
            restored.entity_id = spawned_id;
            let peer_info = restored.peer_id.map(|pid| {
                (
                    pid,
                    channel_map
                        .get(&pid)
                        .copied()
                        .unwrap_or(TransportChannelKind::Udp),
                )
            });
            session.register_actor_internal(restored, peer_info)?;
        }

        // Advance logical tick to snapshot_tick if restoring a mid-match point.
        for _ in 0..snapshot.snapshot_tick.0 {
            session
                .sim_world
                .advance_tick()
                .map_err(|e| NetContractError::Ecs(e.to_string()))?;
            session
                .physics
                .step_fixed()
                .map_err(|e| NetContractError::Physics(e.to_string()))?;
        }

        session.active_patches_full = snapshot.active_patches.clone();
        for tx in &snapshot.pending_patches {
            session
                .pending_patches
                .entry(tx.activate_at_tick)
                .or_default()
                .push(tx.clone());
        }
        session.record_current_hitboxes();
        Ok(session)
    }

    /// Exports a complete [`DeterministicReplayStream`] capturing initial genesis snapshot,
    /// all peer inputs, all scheduled `T+30` patches, and expected final BLAKE3 digests.
    pub fn export_replay_stream(
        &self,
        initial_snapshot: MidMatchSnapshot,
    ) -> DeterministicReplayStream {
        DeterministicReplayStream {
            initial_snapshot,
            tick_inputs: self.replay_inputs.clone(),
            scheduled_patches: self.replay_patches.clone(),
            expected_final_tick: self.current_tick(),
            expected_sim_blake3: self.sim_world_blake3(),
            expected_physics_blake3: self.physics_blake3(),
            expected_activated_patches: self.activated_patches.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mid_match_snapshot_verifies_blake3_rejects_tamper_and_replays_bit_exact() {
        let m = MICROMETERS_PER_METER;
        let mut server = ServerAuthoritativeSession::new(
            NetMode::ServerAuthoritative,
            PhysicsStepConfig::default(),
            AntiWallhackAoiPolicy::default(),
        )
        .unwrap();

        server
            .add_static_wall(
                AoiOccluderAabb::new("gate_wall", [-3 * m, 0, -6 * m], [3 * m, 3 * m, -5 * m])
                    .unwrap(),
            )
            .unwrap();
        let _p1 = server
            .spawn_player(
                1,
                TransportChannelKind::Udp,
                1,
                WorldPos::from_micrometers(0, 0, 0),
                0,
                30,
            )
            .unwrap();
        let _enemy = server
            .spawn_npc(
                2,
                WorldPos::from_micrometers(0, 0, -10 * m),
                0,
                100,
                Some(DeterministicPatrolSpec {
                    speed_x_um_per_s: 2 * m,
                    speed_z_um_per_s: 0,
                    min_x_um: -4 * m,
                    max_x_um: 4 * m,
                    min_z_um: -10 * m,
                    max_z_um: -10 * m,
                    dir_sign: 1,
                }),
            )
            .unwrap();

        let genesis_snapshot = server.capture_mid_match_snapshot().unwrap();
        let wire = genesis_snapshot.to_ron_bytes().unwrap();
        let decoded = MidMatchSnapshot::from_ron_bytes_verified(&wire).unwrap();
        assert_eq!(decoded, genesis_snapshot);

        // Tamper 1 byte of snapshot -> BLAKE3 integrity check MUST reject!
        let mut tampered = genesis_snapshot.clone();
        tampered.actors[0].ammo = 9999;
        assert_eq!(
            tampered.verify_integrity(),
            Err(NetContractError::SnapshotDigestMismatch(Tick(0)))
        );

        // Schedule a T+30 OpenGate patch at tick 10 -> activates at Tick(40).
        for step in 1..=60_u64 {
            server.submit_peer_input(
                1,
                ClientInputCmd {
                    sequence: step as u32,
                    tick: Tick(step),
                    move_x_q: if step <= 20 { 500 } else { 0 },
                    move_z_q: -500,
                    aim_yaw_micro_rad: 0,
                    aim_pitch_micro_rad: 0,
                    action_flags: 0,
                    perceived_target_tick: Tick(step.saturating_sub(4)),
                },
            );
            let summary = server.step_tick().unwrap();
            if step == 10 {
                let tx = server
                    .schedule_t_plus_30_patch(
                        501,
                        CellId::ZERO,
                        "slot_gate_breach",
                        &WorldPatchPayload::OpenGate {
                            occluder_label: "gate_wall".to_owned(),
                        },
                    )
                    .unwrap();
                assert_eq!(tx.activate_at_tick, Tick(40));
            }
            if step == 40 {
                assert_eq!(summary.activated_patch_ids, vec![501]);
            }
        }

        // Mid-match snapshot at tick 60 restores cleanly for a late joiner.
        let mid_snap = server
            .capture_mid_match_snapshot_for_joiner(
                99,
                1,
                WorldPos::from_micrometers(0, 0, 0),
            )
            .unwrap();
        mid_snap.verify_integrity().unwrap();
        let late_view = mid_snap.hydrate_client_view().unwrap();
        assert_eq!(late_view.last_applied_tick(), Tick(60));
        assert!(late_view.entity_count() >= 2);

        // Full DeterministicReplay must match SimWorld + JoltPhysicsWorld + T+30 patch tick bit-for-bit!
        let replay_stream = server.export_replay_stream(genesis_snapshot);
        let report = replay_stream.replay_and_verify().unwrap();
        assert!(report.bit_exact_match);
        assert_eq!(report.ticks_replayed, 60);
        assert_eq!(report.activated_patches, vec![(Tick(40), 501)]);
    }
}
