//! Anti-DMA-Wallhack Area-of-Interest (AOI) Filter & Iris-Style Delta Replication.
//!
//! Hardware-grade wallhack prevention guarantees that occluded enemies NEVER have their
//! `EntityId` or authoritative [`WorldPos`] serialized into outbound packets or retained in
//! [`ClientReplicatedView`] memory. When an entity moves behind solid cover, the server
//! transmits an explicit purge instruction so client RAM wipes stale coordinates immediately.

use std::collections::{BTreeMap, BTreeSet};

use glam::{I64Vec3, Vec3};
use nomos_core::{math::DetMath, Tick, WorldPos};
use nomos_ecs::EntityId;
use nomos_nav::NavObstacleAabb;
use nomos_physics::{BodyId, JoltPhysicsWorld};
use serde::{Deserialize, Serialize};

use crate::{AntiWallhackAoiPolicy, NetContractError, WorldPatchTransaction};

/// Component dirty bit: authoritative position + orientation transform.
pub const COMP_TRANSFORM: u64 = 1 << 0;
/// Component dirty bit: authoritative micrometer velocity vector.
pub const COMP_VELOCITY: u64 = 1 << 1;
/// Component dirty bit: health pool.
pub const COMP_HEALTH: u64 = 1 << 2;
/// Component dirty bit: ammunition stock.
pub const COMP_AMMO: u64 = 1 << 3;
/// Component dirty bit: crouch / grounded stance flags.
pub const COMP_STANCE: u64 = 1 << 4;
/// Component dirty bit: AI alert meter (permille).
pub const COMP_ALERT_STATE: u64 = 1 << 5;
/// Bitmask covering all replicated entity components.
pub const COMP_ALL: u64 =
    COMP_TRANSFORM | COMP_VELOCITY | COMP_HEALTH | COMP_AMMO | COMP_STANCE | COMP_ALERT_STATE;

/// Dual transport channel kind supported identically by [`DeltaReplicationPacket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TransportChannelKind {
    /// Native low-latency UDP datagram transport (desktop/console).
    Udp,
    /// Browser-native QUIC/HTTP3 WebTransport channel (WebGPU `<25MB` build).
    WebTransport,
}

/// Solid world-space occluder box in signed micrometers (`1 unit = 1 μm`) used for
/// deterministic 3D segment-vs-AABB line-of-sight occlusion envelopes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AoiOccluderAabb {
    pub label: String,
    pub min_um: [i64; 3],
    pub max_um: [i64; 3],
}

impl AoiOccluderAabb {
    /// Creates a validated axis-aligned solid occluder box (`min_um[i] <= max_um[i]`).
    pub fn new(
        label: impl Into<String>,
        min_um: [i64; 3],
        max_um: [i64; 3],
    ) -> Result<Self, NetContractError> {
        for axis in 0..3 {
            if min_um[axis] > max_um[axis] {
                return Err(NetContractError::Serialization(format!(
                    "invalid AoiOccluderAabb on axis {axis}: min={} > max={}",
                    min_um[axis], max_um[axis]
                )));
            }
        }
        Ok(Self {
            label: label.into(),
            min_um,
            max_um,
        })
    }

    /// Converts from a [`nomos_nav::NavObstacleAabb`] with a descriptive label.
    pub fn from_nav_aabb(label: impl Into<String>, aabb: NavObstacleAabb) -> Self {
        Self {
            label: label.into(),
            min_um: aabb.min_um,
            max_um: aabb.max_um,
        }
    }

    /// Computes center [`WorldPos`] and half-extents in micrometers (for matching Jolt box colliders).
    pub fn center_and_half_extents(&self) -> (WorldPos, I64Vec3) {
        let mut center = [0i64; 3];
        let mut half = [0i64; 3];
        for axis in 0..3 {
            let min_v = i128::from(self.min_um[axis]);
            let max_v = i128::from(self.max_um[axis]);
            let mid = (min_v + max_v) / 2;
            let ext = (max_v - min_v) / 2;
            center[axis] = mid as i64;
            half[axis] = ext.max(1) as i64;
        }
        (
            WorldPos::from_micrometers(center[0], center[1], center[2]),
            I64Vec3::new(half[0], half[1], half[2]),
        )
    }

    /// Deterministic 3D slab test checking whether line segment `[from, to]` intersects this solid AABB.
    ///
    /// Computes all displacements relative to `from` in `i128` micrometers before converting to `f64`,
    /// preserving full precision across arbitrary LWC coordinates with zero raw trig.
    pub fn intersects_segment(&self, from: WorldPos, to: WorldPos) -> bool {
        self.segment_hit_fraction(from, to).is_some()
    }

    /// Returns the earliest intersection fraction `t in [0.0, 1.0]` along `[from, to]`, if any.
    pub fn segment_hit_fraction(&self, from: WorldPos, to: WorldPos) -> Option<f64> {
        let dir = [
            DetMath::canonicalize_f64((i128::from(to.0.x) - i128::from(from.0.x)) as f64),
            DetMath::canonicalize_f64((i128::from(to.0.y) - i128::from(from.0.y)) as f64),
            DetMath::canonicalize_f64((i128::from(to.0.z) - i128::from(from.0.z)) as f64),
        ];
        let bmin = [
            DetMath::canonicalize_f64((i128::from(self.min_um[0]) - i128::from(from.0.x)) as f64),
            DetMath::canonicalize_f64((i128::from(self.min_um[1]) - i128::from(from.0.y)) as f64),
            DetMath::canonicalize_f64((i128::from(self.min_um[2]) - i128::from(from.0.z)) as f64),
        ];
        let bmax = [
            DetMath::canonicalize_f64((i128::from(self.max_um[0]) - i128::from(from.0.x)) as f64),
            DetMath::canonicalize_f64((i128::from(self.max_um[1]) - i128::from(from.0.y)) as f64),
            DetMath::canonicalize_f64((i128::from(self.max_um[2]) - i128::from(from.0.z)) as f64),
        ];

        let mut t_min = 0.0_f64;
        let mut t_max = 1.0_f64;

        for axis in 0..3 {
            if dir[axis] == 0.0 {
                if 0.0 < bmin[axis] || 0.0 > bmax[axis] {
                    return None;
                }
            } else {
                let inv_d = 1.0_f64 / dir[axis];
                let mut t1 = bmin[axis] * inv_d;
                let mut t2 = bmax[axis] * inv_d;
                if t1 > t2 {
                    core::mem::swap(&mut t1, &mut t2);
                }
                if t1 > t_min {
                    t_min = t1;
                }
                if t2 < t_max {
                    t_max = t2;
                }
                if t_min > t_max {
                    return None;
                }
            }
        }
        Some(DetMath::canonicalize_f64(t_min))
    }
}

/// Authoritative server-side Anti-DMA-Wallhack AOI Filter.
///
/// Combines `CellId` Chebyshev radius checks with conservative multi-probe 3D AABB
/// and optional Jolt BVH raycast line-of-sight occlusion envelopes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AntiWallhackAoiFilter {
    pub policy: AntiWallhackAoiPolicy,
    /// When `true`, co-op allies on the exact same team replicate within `CellId` radius even behind cover.
    pub always_replicate_same_team: bool,
    pub occluders: Vec<AoiOccluderAabb>,
}

impl AntiWallhackAoiFilter {
    /// Creates an AOI filter with the supplied policy (allies visible within cell radius; enemies strictly LOS-gated).
    pub fn new(policy: AntiWallhackAoiPolicy) -> Self {
        Self {
            policy,
            always_replicate_same_team: true,
            occluders: Vec::new(),
        }
    }

    /// Registers a solid wall/structure occluder AABB.
    pub fn add_occluder(&mut self, occluder: AoiOccluderAabb) {
        self.occluders.push(occluder);
    }

    /// Removes all occluders matching `label` (e.g. when a `WorldPatchTransaction` opens a gate).
    pub fn remove_occluder_by_label(&mut self, label: &str) -> usize {
        let before = self.occluders.len();
        self.occluders.retain(|o| o.label != label);
        before.saturating_sub(self.occluders.len())
    }

    /// Checks whether a single 3D ray segment `[from, to]` is unobstructed by all AABB occluders.
    pub fn segment_clear_of_occluders(&self, from: WorldPos, to: WorldPos) -> bool {
        !self
            .occluders
            .iter()
            .any(|occ| occ.intersects_segment(from, to))
    }

    /// Computes earliest AABB occluder hit fraction along `[from, to]` (used for lag-comp wall checks).
    pub fn earliest_occluder_hit_fraction(&self, from: WorldPos, to: WorldPos) -> Option<f64> {
        let mut best: Option<f64> = None;
        for occ in &self.occluders {
            if let Some(t) = occ.segment_hit_fraction(from, to) {
                best = Some(match best {
                    Some(prev) if prev <= t => prev,
                    _ => t,
                });
            }
        }
        best
    }

    /// Evaluates conservative line-of-sight envelope from an observer standing at `observer_pos`
    /// to a subject standing at `subject_pos` against AABB occluders and optional Jolt BVH walls.
    ///
    /// Probes head, torso, and left/right shoulder envelope points so peeking targets are revealed
    /// promptly while fully occluded enemies remain 100% hidden.
    pub fn has_line_of_sight_envelope(
        &self,
        observer_pos: WorldPos,
        subject_pos: WorldPos,
        jolt_physics: Option<(&JoltPhysicsWorld, &BTreeSet<BodyId>)>,
    ) -> bool {
        let observer_eye = observer_pos.saturating_translate(I64Vec3::new(0, 1_600_000, 0));
        let probe_offsets = [
            I64Vec3::new(0, 1_600_000, 0),       // head
            I64Vec3::new(0, 1_000_000, 0),       // torso center
            I64Vec3::new(-300_000, 1_300_000, 0), // shoulder -X
            I64Vec3::new(300_000, 1_300_000, 0),  // shoulder +X
            I64Vec3::new(0, 1_300_000, -300_000), // shoulder -Z
            I64Vec3::new(0, 1_300_000, 300_000),  // shoulder +Z
        ];

        for offset in probe_offsets {
            let target_pt = subject_pos.saturating_translate(offset);
            if !self.segment_clear_of_occluders(observer_eye, target_pt) {
                continue;
            }
            if let Some((phys, wall_bodies)) = jolt_physics {
                let dir_m = target_pt.camera_relative_meters_f32(observer_eye);
                let ray_len_sq = dir_m.x * dir_m.x + dir_m.y * dir_m.y + dir_m.z * dir_m.z;
                if ray_len_sq > 1e-8 {
                    let blocked_by_jolt = phys
                        .cast_ray_deterministic(observer_eye, Vec3::new(dir_m.x, dir_m.y, dir_m.z))
                        .map(|hits| {
                            hits.iter().any(|h| {
                                wall_bodies.contains(&h.body_id)
                                    && h.hit_fraction > 0.001
                                    && h.hit_fraction < 0.999
                            })
                        })
                        .unwrap_or(false);
                    if blocked_by_jolt {
                        continue;
                    }
                }
            }
            return true;
        }
        false
    }

    /// Authoritative decision: should `subject` be replicated to `observer`?
    #[allow(clippy::too_many_arguments)]
    pub fn can_replicate_entity(
        &self,
        observer_id: EntityId,
        observer_team: u16,
        observer_pos: WorldPos,
        subject_id: EntityId,
        subject_team: u16,
        subject_pos: WorldPos,
        jolt_physics: Option<(&JoltPhysicsWorld, &BTreeSet<BodyId>)>,
    ) -> bool {
        if observer_id == subject_id {
            return true;
        }
        let obs_cell = observer_pos.cell_id();
        let sub_cell = subject_pos.cell_id();
        if obs_cell.chebyshev_distance(sub_cell) > self.policy.max_cell_radius {
            return false;
        }
        if self.always_replicate_same_team && observer_team == subject_team && observer_team != 0 {
            return true;
        }
        let has_los = if self.policy.enforce_los_occlusion {
            self.has_line_of_sight_envelope(observer_pos, subject_pos, jolt_physics)
        } else {
            true
        };
        self.policy
            .should_replicate_entity(subject_id, obs_cell, sub_cell, has_los)
    }
}

/// Iris-style per-entity dirty component bitmap tracking which fields changed since baseline.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyComponentBitmap {
    masks: BTreeMap<EntityId, u64>,
}

impl DirtyComponentBitmap {
    /// Creates an empty dirty component bitmap.
    pub fn new() -> Self {
        Self {
            masks: BTreeMap::new(),
        }
    }

    /// Marks `component_bits` dirty for `entity`.
    #[inline]
    pub fn mark_dirty(&mut self, entity: EntityId, component_bits: u64) {
        if component_bits == 0 {
            return;
        }
        *self.masks.entry(entity).or_insert(0) |= component_bits;
    }

    /// Returns the dirty bitmask for `entity` (`0` if clean).
    #[inline]
    pub fn dirty_mask(&self, entity: EntityId) -> u64 {
        self.masks.get(&entity).copied().unwrap_or(0)
    }

    /// Checks whether all bits in `component_bits` are marked dirty for `entity`.
    #[inline]
    pub fn is_dirty(&self, entity: EntityId, component_bits: u64) -> bool {
        (self.dirty_mask(entity) & component_bits) == component_bits
    }

    /// Number of entities with at least one dirty component bit.
    #[inline]
    pub fn dirty_entity_count(&self) -> usize {
        self.masks.len()
    }

    /// Clears all dirty bits across all entities.
    #[inline]
    pub fn clear(&mut self) {
        self.masks.clear();
    }

    /// Iterates `(EntityId, dirty_mask)` pairs in deterministic [`EntityId`] order.
    pub fn iter(&self) -> impl Iterator<Item = (EntityId, u64)> + '_ {
        self.masks.iter().map(|(&id, &mask)| (id, mask))
    }
}

/// Complete replicated component state for a visible entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicatedEntityState {
    pub entity_id: EntityId,
    pub team_id: u16,
    pub position: WorldPos,
    pub yaw_micro_rad: i32,
    pub pitch_micro_rad: i32,
    pub velocity_um_per_s: [i64; 3],
    pub health: u16,
    pub ammo: u16,
    pub crouching: bool,
    pub grounded: bool,
    pub alert_level_permille: u16,
}

impl ReplicatedEntityState {
    /// Computes the exact Iris-style component dirty bitmask comparing `self` against `baseline`.
    pub fn diff_mask_against(&self, baseline: &Self) -> u64 {
        let mut mask = 0u64;
        if self.position != baseline.position
            || self.yaw_micro_rad != baseline.yaw_micro_rad
            || self.pitch_micro_rad != baseline.pitch_micro_rad
        {
            mask |= COMP_TRANSFORM;
        }
        if self.velocity_um_per_s != baseline.velocity_um_per_s {
            mask |= COMP_VELOCITY;
        }
        if self.health != baseline.health {
            mask |= COMP_HEALTH;
        }
        if self.ammo != baseline.ammo {
            mask |= COMP_AMMO;
        }
        if self.crouching != baseline.crouching || self.grounded != baseline.grounded {
            mask |= COMP_STANCE;
        }
        if self.alert_level_permille != baseline.alert_level_permille {
            mask |= COMP_ALERT_STATE;
        }
        mask
    }

    /// Builds a sparse [`ReplicatedEntityDelta`] containing ONLY fields set in `dirty_mask`.
    pub fn to_delta(&self, dirty_mask: u64) -> ReplicatedEntityDelta {
        ReplicatedEntityDelta {
            entity_id: self.entity_id,
            team_id: self.team_id,
            dirty_mask,
            position: ((dirty_mask & COMP_TRANSFORM) != 0).then_some(self.position),
            yaw_micro_rad: ((dirty_mask & COMP_TRANSFORM) != 0).then_some(self.yaw_micro_rad),
            pitch_micro_rad: ((dirty_mask & COMP_TRANSFORM) != 0).then_some(self.pitch_micro_rad),
            velocity_um_per_s: ((dirty_mask & COMP_VELOCITY) != 0)
                .then_some(self.velocity_um_per_s),
            health: ((dirty_mask & COMP_HEALTH) != 0).then_some(self.health),
            ammo: ((dirty_mask & COMP_AMMO) != 0).then_some(self.ammo),
            crouching: ((dirty_mask & COMP_STANCE) != 0).then_some(self.crouching),
            grounded: ((dirty_mask & COMP_STANCE) != 0).then_some(self.grounded),
            alert_level_permille: ((dirty_mask & COMP_ALERT_STATE) != 0)
                .then_some(self.alert_level_permille),
        }
    }
}

/// Sparse Iris-style delta payload for a single AOI-approved entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicatedEntityDelta {
    pub entity_id: EntityId,
    pub team_id: u16,
    pub dirty_mask: u64,
    pub position: Option<WorldPos>,
    pub yaw_micro_rad: Option<i32>,
    pub pitch_micro_rad: Option<i32>,
    pub velocity_um_per_s: Option<[i64; 3]>,
    pub health: Option<u16>,
    pub ammo: Option<u16>,
    pub crouching: Option<bool>,
    pub grounded: Option<bool>,
    pub alert_level_permille: Option<u16>,
}

/// Server-side per-observer replication baseline tracking visibility transitions and dirty deltas.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObserverReplicationState {
    known_visible: BTreeMap<EntityId, ReplicatedEntityState>,
}

impl ObserverReplicationState {
    /// Creates an empty observer baseline (no entities currently known to the client).
    pub fn new() -> Self {
        Self {
            known_visible: BTreeMap::new(),
        }
    }

    /// Number of entities currently present in this observer's replicated view.
    #[inline]
    pub fn visible_count(&self) -> usize {
        self.known_visible.len()
    }

    /// Builds an AOI-filtered, Iris-delta-compressed [`DeltaReplicationPacket`] for `observer`.
    ///
    /// Any entity that is occluded behind a wall or outside `CellId` radius is strictly omitted
    /// from `entity_deltas`; if it was previously visible, it is immediately placed into
    /// `purged_entities` and evicted from `known_visible` so client RAM wipes its coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn build_delta_packet(
        &mut self,
        tick: Tick,
        packet_seq: u32,
        channel: TransportChannelKind,
        observer: &ReplicatedEntityState,
        ack_input_seq: u32,
        all_entities: &BTreeMap<EntityId, ReplicatedEntityState>,
        aoi_filter: &AntiWallhackAoiFilter,
        jolt_physics: Option<(&JoltPhysicsWorld, &BTreeSet<BodyId>)>,
        staged_patches: Vec<WorldPatchTransaction>,
    ) -> (DeltaReplicationPacket, DirtyComponentBitmap) {
        let mut dirty_bitmap = DirtyComponentBitmap::new();
        let mut currently_visible_ids = BTreeSet::new();
        let mut entity_deltas = Vec::new();

        for (&entity_id, state) in all_entities {
            let allowed = aoi_filter.can_replicate_entity(
                observer.entity_id,
                observer.team_id,
                observer.position,
                entity_id,
                state.team_id,
                state.position,
                jolt_physics,
            );
            if !allowed {
                continue;
            }
            currently_visible_ids.insert(entity_id);
            let mask = match self.known_visible.get(&entity_id) {
                Some(prev) => state.diff_mask_against(prev),
                None => COMP_ALL,
            };
            if mask != 0 {
                dirty_bitmap.mark_dirty(entity_id, mask);
                entity_deltas.push(state.to_delta(mask));
                self.known_visible.insert(entity_id, *state);
            }
        }

        // Purge any entity that left AOI (occluded behind cover / moved out of CellId range) or despawned.
        let mut purged_entities = Vec::new();
        self.known_visible.retain(|&id, _| {
            if currently_visible_ids.contains(&id) {
                true
            } else {
                purged_entities.push(id);
                false
            }
        });

        let packet = DeltaReplicationPacket {
            tick,
            packet_seq,
            channel,
            observer_entity: observer.entity_id,
            ack_input_seq,
            observer_state: *observer,
            entity_deltas,
            purged_entities,
            staged_patches,
        };
        (packet, dirty_bitmap)
    }
}

/// Outbound server-to-client Iris delta replication packet over UDP or WebTransport.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaReplicationPacket {
    pub tick: Tick,
    pub packet_seq: u32,
    pub channel: TransportChannelKind,
    pub observer_entity: EntityId,
    pub ack_input_seq: u32,
    pub observer_state: ReplicatedEntityState,
    pub entity_deltas: Vec<ReplicatedEntityDelta>,
    pub purged_entities: Vec<EntityId>,
    pub staged_patches: Vec<WorldPatchTransaction>,
}

impl DeltaReplicationPacket {
    /// Serializes this packet deterministically to compact RON wire bytes.
    pub fn to_ron_bytes(&self) -> Result<Vec<u8>, NetContractError> {
        ron::to_string(self)
            .map(String::into_bytes)
            .map_err(|e| NetContractError::Serialization(e.to_string()))
    }

    /// Deserializes a packet from RON wire bytes.
    pub fn from_ron_bytes(bytes: &[u8]) -> Result<Self, NetContractError> {
        let s = core::str::from_utf8(bytes)
            .map_err(|e| NetContractError::Serialization(e.to_string()))?;
        ron::from_str(s).map_err(|e| NetContractError::Serialization(e.to_string()))
    }

    /// Computes a deterministic BLAKE3 digest of the serialized packet payload.
    pub fn payload_blake3(&self) -> Result<[u8; 32], NetContractError> {
        let bytes = self.to_ron_bytes()?;
        Ok(*blake3::hash(&bytes).as_bytes())
    }
}

/// Client-side replicated entity memory table strictly populated from server AOI packets.
///
/// Guarantees that occluded enemy coordinates never exist anywhere in client RAM.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClientReplicatedView {
    last_applied_tick: Tick,
    last_packet_seq: u32,
    entities: BTreeMap<EntityId, ReplicatedEntityState>,
}

impl ClientReplicatedView {
    /// Creates an empty client replicated view.
    pub fn new() -> Self {
        Self::default()
    }

    /// Last simulation tick applied to this view.
    #[inline]
    pub const fn last_applied_tick(&self) -> Tick {
        self.last_applied_tick
    }

    /// Number of entities currently present in client RAM.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Returns `true` iff `entity` exists in client replicated memory.
    #[inline]
    pub fn contains_entity(&self, entity: EntityId) -> bool {
        self.entities.contains_key(&entity)
    }

    /// Reads the client-visible replicated state for `entity`, if present in client RAM.
    #[inline]
    pub fn get(&self, entity: EntityId) -> Option<&ReplicatedEntityState> {
        self.entities.get(&entity)
    }

    /// Iterates all currently known entities in deterministic [`EntityId`] order.
    pub fn iter(&self) -> impl Iterator<Item = (&EntityId, &ReplicatedEntityState)> {
        self.entities.iter()
    }

    /// Applies an inbound [`DeltaReplicationPacket`] to client memory (ignoring out-of-order stale packets).
    pub fn apply_delta_packet(&mut self, packet: &DeltaReplicationPacket) -> bool {
        if packet.packet_seq <= self.last_packet_seq && self.last_packet_seq != 0 {
            return false;
        }
        self.last_packet_seq = packet.packet_seq;
        self.last_applied_tick = packet.tick;

        // Immediately wipe purged/occluded entities from client memory!
        for &purged in &packet.purged_entities {
            self.entities.remove(&purged);
        }

        // Always keep observer's own authoritative state up to date.
        self.entities
            .insert(packet.observer_entity, packet.observer_state);

        // Merge sparse Iris component deltas into existing or newly visible entity entries.
        for delta in &packet.entity_deltas {
            if let Some(existing) = self.entities.get_mut(&delta.entity_id) {
                existing.team_id = delta.team_id;
                if let Some(pos) = delta.position {
                    existing.position = pos;
                }
                if let Some(yaw) = delta.yaw_micro_rad {
                    existing.yaw_micro_rad = yaw;
                }
                if let Some(pitch) = delta.pitch_micro_rad {
                    existing.pitch_micro_rad = pitch;
                }
                if let Some(vel) = delta.velocity_um_per_s {
                    existing.velocity_um_per_s = vel;
                }
                if let Some(hp) = delta.health {
                    existing.health = hp;
                }
                if let Some(ammo) = delta.ammo {
                    existing.ammo = ammo;
                }
                if let Some(crouch) = delta.crouching {
                    existing.crouching = crouch;
                }
                if let Some(grounded) = delta.grounded {
                    existing.grounded = grounded;
                }
                if let Some(alert) = delta.alert_level_permille {
                    existing.alert_level_permille = alert;
                }
            } else {
                let state = ReplicatedEntityState {
                    entity_id: delta.entity_id,
                    team_id: delta.team_id,
                    position: delta.position.unwrap_or(WorldPos::ZERO),
                    yaw_micro_rad: delta.yaw_micro_rad.unwrap_or(0),
                    pitch_micro_rad: delta.pitch_micro_rad.unwrap_or(0),
                    velocity_um_per_s: delta.velocity_um_per_s.unwrap_or([0; 3]),
                    health: delta.health.unwrap_or(100),
                    ammo: delta.ammo.unwrap_or(0),
                    crouching: delta.crouching.unwrap_or(false),
                    grounded: delta.grounded.unwrap_or(true),
                    alert_level_permille: delta.alert_level_permille.unwrap_or(0),
                };
                self.entities.insert(delta.entity_id, state);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use nomos_core::MICROMETERS_PER_METER;
    use nomos_physics::{BodyCreateDesc, BodyMotionKind, ColliderShape, PhysicsStepConfig};

    use super::*;

    #[test]
    fn anti_dma_wallhack_security_proof_occluded_enemy_100_percent_absent_until_los_opens() {
        let m = MICROMETERS_PER_METER;
        let observer_id = EntityId::new(1, 1);
        // Distinct sentinel entity index & coordinate so raw wire-byte inspection is unambiguous.
        let enemy_id = EntityId::new(777, 9);
        let enemy_secret_z = -12_345_678_i64; // ~ -12.35m, strictly inside CellId::ZERO!

        // Solid stone wall at z = -5m spanning X in [-6m..+6m], Y in [0..4m], Z in [-5.5m..-4.5m].
        let stone_wall = AoiOccluderAabb::new(
            "courtyard_stone_wall",
            [-6 * m, 0, -5_500_000],
            [6 * m, 4 * m, -4_500_000],
        )
        .unwrap();

        let mut aoi = AntiWallhackAoiFilter::new(AntiWallhackAoiPolicy::default());
        aoi.add_occluder(stone_wall.clone());

        // Also mirror the stone wall inside Jolt BVH for dual AABB + Jolt raycast verification!
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        let (wall_center, wall_half) = stone_wall.center_and_half_extents();
        let wall_body = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: wall_half,
                },
                position: wall_center,
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.6,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();
        phys.optimize_broad_phase();
        let mut wall_bodies = BTreeSet::new();
        wall_bodies.insert(wall_body);

        let mut observer = ReplicatedEntityState {
            entity_id: observer_id,
            team_id: 1,
            position: WorldPos::from_micrometers(0, 0, -m),
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            velocity_um_per_s: [0; 3],
            health: 100,
            ammo: 30,
            crouching: false,
            grounded: true,
            alert_level_permille: 0,
        };
        let enemy = ReplicatedEntityState {
            entity_id: enemy_id,
            team_id: 2,
            position: WorldPos::from_micrometers(123_456, 0, enemy_secret_z),
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            velocity_um_per_s: [0; 3],
            health: 100,
            ammo: 20,
            crouching: false,
            grounded: true,
            alert_level_permille: 250,
        };

        // Confirm observer & enemy share the EXACT same 64m CellId (Chebyshev distance == 0).
        assert_eq!(observer.position.cell_id(), enemy.position.cell_id());

        let mut all = BTreeMap::new();
        all.insert(observer_id, observer);
        all.insert(enemy_id, enemy);

        let mut baseline = ObserverReplicationState::new();
        let mut client_view = ClientReplicatedView::new();

        // Step 1: Enemy behind solid stone wall -> MUST be 100% absent from packet bytes AND client RAM!
        let (pkt1, _) = baseline.build_delta_packet(
            Tick(10),
            1,
            TransportChannelKind::Udp,
            &observer,
            10,
            &all,
            &aoi,
            Some((&phys, &wall_bodies)),
            Vec::new(),
        );
        let wire1 = pkt1.to_ron_bytes().unwrap();
        let wire1_str = core::str::from_utf8(&wire1).unwrap();
        assert!(
            !wire1_str.contains("777") && !wire1_str.contains("-12345678") && !wire1_str.contains("123456"),
            "SECURITY VIOLATION: occluded enemy leaked into serialized packet: {wire1_str}"
        );
        assert!(pkt1.entity_deltas.iter().all(|d| d.entity_id != enemy_id));

        client_view.apply_delta_packet(&pkt1);
        assert!(
            !client_view.contains_entity(enemy_id),
            "SECURITY VIOLATION: occluded enemy present in ClientReplicatedView memory"
        );
        assert_eq!(client_view.get(enemy_id), None);

        // Step 2: Observer flanks past the east edge of the stone wall (x = +10m) -> LOS opens immediately!
        observer.position = WorldPos::from_micrometers(10 * m, 0, -m);
        all.insert(observer_id, observer);

        let (pkt2, bitmap2) = baseline.build_delta_packet(
            Tick(11),
            2,
            TransportChannelKind::WebTransport,
            &observer,
            11,
            &all,
            &aoi,
            Some((&phys, &wall_bodies)),
            Vec::new(),
        );
        assert_eq!(bitmap2.dirty_mask(enemy_id), COMP_ALL);
        let wire2 = pkt2.to_ron_bytes().unwrap();
        let wire2_str = core::str::from_utf8(&wire2).unwrap();
        assert!(wire2_str.contains("-12345678"));

        let decoded2 = DeltaReplicationPacket::from_ron_bytes(&wire2).unwrap();
        assert_eq!(decoded2, pkt2);
        client_view.apply_delta_packet(&decoded2);

        let revealed = client_view
            .get(enemy_id)
            .expect("enemy must appear immediately once LOS opens");
        assert_eq!(revealed.position, enemy.position);

        // Step 3: Next tick with NO enemy movement -> Iris delta omits unchanged enemy fields!
        let (pkt3, bitmap3) = baseline.build_delta_packet(
            Tick(12),
            3,
            TransportChannelKind::WebTransport,
            &observer,
            12,
            &all,
            &aoi,
            Some((&phys, &wall_bodies)),
            Vec::new(),
        );
        assert_eq!(bitmap3.dirty_mask(enemy_id), 0);
        assert!(pkt3.entity_deltas.iter().all(|d| d.entity_id != enemy_id));

        // Step 4: Observer ducks back behind stone wall -> server emits purge & client wipes enemy RAM!
        observer.position = WorldPos::from_micrometers(0, 0, -m);
        all.insert(observer_id, observer);
        let (pkt4, _) = baseline.build_delta_packet(
            Tick(13),
            4,
            TransportChannelKind::Udp,
            &observer,
            13,
            &all,
            &aoi,
            Some((&phys, &wall_bodies)),
            Vec::new(),
        );
        assert!(pkt4.purged_entities.contains(&enemy_id));
        client_view.apply_delta_packet(&pkt4);
        assert!(
            !client_view.contains_entity(enemy_id),
            "re-occluded enemy must be immediately purged from ClientReplicatedView memory"
        );
    }
}
