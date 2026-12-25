//! Streaming `PhysicsReadinessGate` Chunk Manager & Anti-Fallthrough Gate.
//!
//! Prevents open-world and box-sandbox streaming fall-through bugs by locking dynamic bodies in
//! newly entered 64m [`CellId`] partitions into kinematic stasis until collision geometry is
//! streamed, armed, and explicitly promoted into [`CellPhysicsReadinessState::ActiveSimulation`].

use core::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nomos_core::{CellId, Tick, WorldPos};
use nomos_ecs::{EntityId, SimTransform, SimWorldView};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Streaming lifecycle state for a 64m [`CellId`] partition (`Physics Readiness Gate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CellPhysicsReadinessState {
    Unloaded,
    StreamingCollisionPayload,
    ColliderArmedReady,
    ActiveSimulation,
}

/// Errors returned by the streaming [`CellPhysicsReadinessState`] state machine and chunk manager.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum StreamingGateError {
    #[error("cannot activate simulation in cell {0:?} before ColliderArmedReady (current={1:?})")]
    PhysicsColliderNotReady(CellId, CellPhysicsReadinessState),
    #[error("invalid streaming transition for cell {cell:?}: {from:?} -> {to:?}")]
    InvalidLifecycleTransition {
        cell: CellId,
        from: CellPhysicsReadinessState,
        to: CellPhysicsReadinessState,
    },
    #[error("empty collision payload cannot arm cell {0:?}")]
    EmptyCollisionPayload(CellId),
}

impl CellPhysicsReadinessState {
    /// Returns `true` iff dynamic bodies may safely step gravity inside this cell.
    #[inline]
    pub const fn allows_gravity_step(self) -> bool {
        matches!(self, Self::ActiveSimulation)
    }

    /// Transitions cell from `Unloaded` into `StreamingCollisionPayload`.
    pub const fn begin_streaming(self, cell: CellId) -> Result<Self, StreamingGateError> {
        match self {
            Self::Unloaded => Ok(Self::StreamingCollisionPayload),
            other => Err(StreamingGateError::InvalidLifecycleTransition {
                cell,
                from: other,
                to: Self::StreamingCollisionPayload,
            }),
        }
    }

    /// Transitions cell from `StreamingCollisionPayload` into `ColliderArmedReady`.
    pub const fn mark_collider_armed(self, cell: CellId) -> Result<Self, StreamingGateError> {
        match self {
            Self::StreamingCollisionPayload => Ok(Self::ColliderArmedReady),
            other => Err(StreamingGateError::InvalidLifecycleTransition {
                cell,
                from: other,
                to: Self::ColliderArmedReady,
            }),
        }
    }

    /// Transitions cell into `ActiveSimulation` only after `ColliderArmedReady` is reached.
    pub const fn arm_active_simulation(self, cell: CellId) -> Result<Self, StreamingGateError> {
        match self {
            Self::ColliderArmedReady | Self::ActiveSimulation => Ok(Self::ActiveSimulation),
            other => Err(StreamingGateError::PhysicsColliderNotReady(cell, other)),
        }
    }
}

/// Deterministic lifecycle record tracked per 64m [`CellId`] inside [`StreamingChunkManager`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellStreamingRecord {
    pub cell: CellId,
    pub state: CellPhysicsReadinessState,
    pub last_transition_tick: Tick,
    pub collider_payload_blake3: Option<[u8; 32]>,
    pub collider_body_count: u32,
}

impl CellStreamingRecord {
    /// Creates an initial `Unloaded` record for `cell` at [`Tick::GENESIS`].
    #[inline]
    pub const fn new_unloaded(cell: CellId) -> Self {
        Self {
            cell,
            state: CellPhysicsReadinessState::Unloaded,
            last_transition_tick: Tick::GENESIS,
            collider_payload_blake3: None,
            collider_body_count: 0,
        }
    }
}

/// Deterministic batch of load/unload operations queued by [`StreamingChunkManager::update_focus_cell`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingFocusUpdate {
    pub center: CellId,
    pub load_radius: u32,
    pub unload_radius: u32,
    /// Newly queued cells to load, deterministically ordered nearest-first then by [`CellId`].
    pub queued_loads: Vec<CellId>,
    /// Newly queued cells to unload, deterministically ordered farthest-first then by [`CellId`].
    pub queued_unloads: Vec<CellId>,
}

/// Anti-fallthrough gravity gate decision returned by [`StreamingChunkManager::evaluate_entity_gravity_gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntityGravityGateDecision {
    /// Cell collision geometry is armed and active; dynamic gravity integration is safe.
    StepGravity,
    /// Cell collision geometry is not yet active; hold entity in kinematic stasis to prevent fall-through.
    HoldKinematicStasis {
        cell: CellId,
        state: CellPhysicsReadinessState,
    },
}

impl EntityGravityGateDecision {
    /// Returns `true` iff gravity integration is permitted.
    #[inline]
    pub const fn allows_gravity_step(self) -> bool {
        matches!(self, Self::StepGravity)
    }

    /// Returns `true` iff the entity must remain in kinematic stasis.
    #[inline]
    pub const fn is_kinematic_stasis(self) -> bool {
        matches!(self, Self::HoldKinematicStasis { .. })
    }
}

/// Deterministic streaming chunk manager and anti-fallthrough `PhysicsReadinessGate`.
///
/// Tracks `BTreeMap<CellId, CellStreamingRecord>` lifecycles:
/// `Unloaded -> StreamingCollisionPayload -> ColliderArmedReady -> ActiveSimulation -> Unloaded`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamingChunkManager {
    cells: BTreeMap<CellId, CellStreamingRecord>,
    focus_cell: Option<CellId>,
    load_queue: VecDeque<CellId>,
    load_queue_set: BTreeSet<CellId>,
    unload_queue: VecDeque<CellId>,
    unload_queue_set: BTreeSet<CellId>,
}

impl StreamingChunkManager {
    /// Creates an empty [`StreamingChunkManager`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the most recently updated focus [`CellId`], if any.
    #[inline]
    pub const fn focus_cell(&self) -> Option<CellId> {
        self.focus_cell
    }

    /// Returns the current [`CellPhysicsReadinessState`] of `cell` (defaults to `Unloaded`).
    #[inline]
    pub fn cell_state(&self, cell: CellId) -> CellPhysicsReadinessState {
        self.cells
            .get(&cell)
            .map_or(CellPhysicsReadinessState::Unloaded, |rec| rec.state)
    }

    /// Returns the full [`CellStreamingRecord`] for `cell`, if registered.
    #[inline]
    pub fn cell_record(&self, cell: CellId) -> Option<&CellStreamingRecord> {
        self.cells.get(&cell)
    }

    /// Read-only view of all tracked cell records in canonical [`CellId`] order.
    #[inline]
    pub fn records(&self) -> &BTreeMap<CellId, CellStreamingRecord> {
        &self.cells
    }

    /// Pending deterministic load queue (front = highest priority).
    #[inline]
    pub fn load_queue(&self) -> &VecDeque<CellId> {
        &self.load_queue
    }

    /// Pending deterministic unload queue (front = farthest cell).
    #[inline]
    pub fn unload_queue(&self) -> &VecDeque<CellId> {
        &self.unload_queue
    }

    /// Number of cells currently in [`CellPhysicsReadinessState::ActiveSimulation`].
    pub fn active_cell_count(&self) -> usize {
        self.cells
            .values()
            .filter(|rec| rec.state == CellPhysicsReadinessState::ActiveSimulation)
            .count()
    }

    /// Deterministically updates the focus [`CellId`] and queues cells to load (`<= load_radius`)
    /// or unload (`> unload_radius`, with hysteresis clamped to `unload_radius.max(load_radius)`).
    ///
    /// - Pending loads that moved outside `load_radius` are cancelled.
    /// - Pending unloads that moved back within `effective_unload_radius` are cancelled.
    /// - Newly queued loads are sorted by `(chebyshev_distance, CellId)` (nearest first).
    /// - Newly queued unloads are sorted by `(Reverse(chebyshev_distance), CellId)` (farthest first).
    pub fn update_focus_cell(
        &mut self,
        center: CellId,
        load_radius: u32,
        unload_radius: u32,
    ) -> StreamingFocusUpdate {
        let effective_unload = unload_radius.max(load_radius);
        self.focus_cell = Some(center);

        // Cancel stale pending loads that are no longer within load_radius.
        let cells = &self.cells;
        let load_queue_set = &mut self.load_queue_set;
        self.load_queue.retain(|&cell| {
            let state = cells
                .get(&cell)
                .map_or(CellPhysicsReadinessState::Unloaded, |rec| rec.state);
            let keep = cell.chebyshev_distance(center) <= load_radius
                && state == CellPhysicsReadinessState::Unloaded;
            if !keep {
                load_queue_set.remove(&cell);
            }
            keep
        });

        // Cancel stale pending unloads that moved back within the hysteresis radius.
        let unload_queue_set = &mut self.unload_queue_set;
        self.unload_queue.retain(|&cell| {
            let state = cells
                .get(&cell)
                .map_or(CellPhysicsReadinessState::Unloaded, |rec| rec.state);
            let keep = cell.chebyshev_distance(center) > effective_unload
                && state != CellPhysicsReadinessState::Unloaded;
            if !keep {
                unload_queue_set.remove(&cell);
            }
            keep
        });

        // Enumerate all cells within 3D Chebyshev load_radius using overflow-free i64 bounds.
        let r = i64::from(load_radius);
        let min_x = (i64::from(center.0.x) - r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let max_x = (i64::from(center.0.x) + r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let min_y = (i64::from(center.0.y) - r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let max_y = (i64::from(center.0.y) + r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let min_z = (i64::from(center.0.z) - r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let max_z = (i64::from(center.0.z) + r).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;

        let mut load_candidates = Vec::new();
        for cx in min_x..=max_x {
            for cy in min_y..=max_y {
                for cz in min_z..=max_z {
                    let cell = CellId::new(cx, cy, cz);
                    if self.cell_state(cell) == CellPhysicsReadinessState::Unloaded
                        && !self.load_queue_set.contains(&cell)
                    {
                        load_candidates.push(cell);
                    }
                }
            }
        }
        load_candidates.sort_by_key(|&cell| (cell.chebyshev_distance(center), cell));

        for &cell in &load_candidates {
            self.cells
                .entry(cell)
                .or_insert_with(|| CellStreamingRecord::new_unloaded(cell));
            self.load_queue.push_back(cell);
            self.load_queue_set.insert(cell);
        }
        // Keep the entire pending load queue prioritized nearest-first relative to current center.
        let mut sorted_loads: Vec<CellId> = self.load_queue.drain(..).collect();
        sorted_loads.sort_by_key(|&cell| (cell.chebyshev_distance(center), cell));
        self.load_queue.extend(sorted_loads);

        // Queue any non-unloaded tracked cell beyond effective_unload_radius for unloading.
        let mut unload_candidates = Vec::new();
        for (&cell, rec) in &self.cells {
            if rec.state != CellPhysicsReadinessState::Unloaded
                && cell.chebyshev_distance(center) > effective_unload
                && !self.unload_queue_set.contains(&cell)
            {
                unload_candidates.push(cell);
            }
        }
        unload_candidates.sort_by_key(|&cell| (Reverse(cell.chebyshev_distance(center)), cell));

        for &cell in &unload_candidates {
            self.unload_queue.push_back(cell);
            self.unload_queue_set.insert(cell);
        }
        // Keep the entire pending unload queue prioritized farthest-first relative to current center.
        let mut sorted_unloads: Vec<CellId> = self.unload_queue.drain(..).collect();
        sorted_unloads.sort_by_key(|&cell| (Reverse(cell.chebyshev_distance(center)), cell));
        self.unload_queue.extend(sorted_unloads);

        StreamingFocusUpdate {
            center,
            load_radius,
            unload_radius: effective_unload,
            queued_loads: load_candidates,
            queued_unloads: unload_candidates,
        }
    }

    /// Pops the next highest-priority [`CellId`] from the deterministic load queue.
    pub fn pop_next_load(&mut self) -> Option<CellId> {
        let cell = self.load_queue.pop_front()?;
        self.load_queue_set.remove(&cell);
        Some(cell)
    }

    /// Pops the next farthest [`CellId`] from the deterministic unload queue.
    pub fn pop_next_unload(&mut self) -> Option<CellId> {
        let cell = self.unload_queue.pop_front()?;
        self.unload_queue_set.remove(&cell);
        Some(cell)
    }

    /// Transitions `cell` from `Unloaded -> StreamingCollisionPayload`.
    pub fn begin_streaming_collision(
        &mut self,
        cell: CellId,
        tick: Tick,
    ) -> Result<&CellStreamingRecord, StreamingGateError> {
        let current = self.cell_state(cell);
        let next = current.begin_streaming(cell)?;
        self.remove_from_load_queue(cell);
        let rec = self
            .cells
            .entry(cell)
            .or_insert_with(|| CellStreamingRecord::new_unloaded(cell));
        rec.state = next;
        rec.last_transition_tick = tick;
        rec.collider_payload_blake3 = None;
        rec.collider_body_count = 0;
        Ok(rec)
    }

    /// Transitions `cell` from `StreamingCollisionPayload -> ColliderArmedReady`,
    /// recording the deterministic BLAKE3 digest of the streamed collision payload.
    pub fn mark_collider_armed(
        &mut self,
        cell: CellId,
        collider_payload: &[u8],
        collider_body_count: u32,
        tick: Tick,
    ) -> Result<&CellStreamingRecord, StreamingGateError> {
        if collider_payload.is_empty() {
            return Err(StreamingGateError::EmptyCollisionPayload(cell));
        }
        let current = self.cell_state(cell);
        let next = current.mark_collider_armed(cell)?;
        let digest = *blake3::hash(collider_payload).as_bytes();
        let rec = self
            .cells
            .entry(cell)
            .or_insert_with(|| CellStreamingRecord::new_unloaded(cell));
        rec.state = next;
        rec.last_transition_tick = tick;
        rec.collider_payload_blake3 = Some(digest);
        rec.collider_body_count = collider_body_count;
        Ok(rec)
    }

    /// Promotes `cell` from `ColliderArmedReady -> ActiveSimulation`.
    ///
    /// Rejects `Unloaded` or `StreamingCollisionPayload` cells with
    /// [`StreamingGateError::PhysicsColliderNotReady`].
    pub fn activate_cell_simulation(
        &mut self,
        cell: CellId,
        tick: Tick,
    ) -> Result<&CellStreamingRecord, StreamingGateError> {
        let current = self.cell_state(cell);
        let next = current.arm_active_simulation(cell)?;
        let rec = self
            .cells
            .entry(cell)
            .or_insert_with(|| CellStreamingRecord::new_unloaded(cell));
        rec.state = next;
        rec.last_transition_tick = tick;
        Ok(rec)
    }

    /// Transitions `cell` back to `Unloaded`, releasing collider residency metadata.
    ///
    /// Returns the previous [`CellPhysicsReadinessState`] of `cell`.
    pub fn unload_cell(&mut self, cell: CellId, tick: Tick) -> CellPhysicsReadinessState {
        self.remove_from_load_queue(cell);
        self.remove_from_unload_queue(cell);
        let rec = self
            .cells
            .entry(cell)
            .or_insert_with(|| CellStreamingRecord::new_unloaded(cell));
        let prev = rec.state;
        rec.state = CellPhysicsReadinessState::Unloaded;
        rec.last_transition_tick = tick;
        rec.collider_payload_blake3 = None;
        rec.collider_body_count = 0;
        prev
    }

    /// Reclaims tracked `Unloaded` records that are not currently queued for loading.
    pub fn prune_unloaded_records(&mut self) -> usize {
        let before = self.cells.len();
        let queued = &self.load_queue_set;
        self.cells.retain(|cell, rec| {
            rec.state != CellPhysicsReadinessState::Unloaded || queued.contains(cell)
        });
        before - self.cells.len()
    }

    /// Evaluates the anti-fallthrough gravity gate for `entity` at authoritative [`WorldPos`] `pos`.
    ///
    /// Derives `cell = pos.cell_id()` (`div_euclid(64_000_000)`) and returns
    /// [`EntityGravityGateDecision::StepGravity`] **ONLY** when `cell` is in
    /// [`CellPhysicsReadinessState::ActiveSimulation`]. Otherwise returns
    /// [`EntityGravityGateDecision::HoldKinematicStasis`] so fast entities crossing into
    /// unloaded or still-streaming cells cannot fall through missing floor colliders.
    #[inline]
    pub fn evaluate_entity_gravity_gate(
        &self,
        entity: EntityId,
        pos: WorldPos,
    ) -> EntityGravityGateDecision {
        let _ = entity;
        let cell = pos.cell_id();
        let state = self.cell_state(cell);
        if state.allows_gravity_step() {
            EntityGravityGateDecision::StepGravity
        } else {
            EntityGravityGateDecision::HoldKinematicStasis { cell, state }
        }
    }

    /// Swept anti-fallthrough check across both `current_pos` and predicted `next_pos`.
    ///
    /// Permits [`EntityGravityGateDecision::StepGravity`] only when BOTH the origin cell and
    /// destination cell are in [`CellPhysicsReadinessState::ActiveSimulation`].
    #[inline]
    pub fn evaluate_entity_swept_gravity_gate(
        &self,
        entity: EntityId,
        current_pos: WorldPos,
        next_pos: WorldPos,
    ) -> EntityGravityGateDecision {
        let current_decision = self.evaluate_entity_gravity_gate(entity, current_pos);
        if !current_decision.allows_gravity_step() {
            return current_decision;
        }
        self.evaluate_entity_gravity_gate(entity, next_pos)
    }

    /// Deterministically evaluates the anti-fallthrough gravity gate for every alive entity
    /// holding a [`SimTransform`] in `sim` via the read-only [`SimWorldView`] firewall.
    pub fn evaluate_sim_world_gravity_gates(
        &self,
        sim: &SimWorldView<'_>,
    ) -> BTreeMap<EntityId, EntityGravityGateDecision> {
        let mut decisions = BTreeMap::new();
        let target = sim.alive_count();
        let mut found_alive = 0usize;
        let mut slot = 0u32;
        while found_alive < target {
            if let Some(entity) = sim.entity_at_slot(slot) {
                found_alive += 1;
                if let Some(tf) = sim.get_component::<SimTransform>(entity) {
                    decisions.insert(
                        entity,
                        self.evaluate_entity_gravity_gate(entity, tf.position),
                    );
                }
            }
            slot = match slot.checked_add(1) {
                Some(next) => next,
                None => break,
            };
        }
        decisions
    }

    /// Computes a deterministic 32-byte BLAKE3 digest of the entire streaming manager state.
    pub fn state_hash_blake3(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_STREAMING_GATE_V1");
        match self.focus_cell {
            Some(c) => {
                hasher.update(&[1]);
                hash_cell(&mut hasher, c);
            }
            None => {
                hasher.update(&[0]);
            }
        }
        hasher.update(&(self.cells.len() as u64).to_le_bytes());
        for (&cell, rec) in &self.cells {
            hash_cell(&mut hasher, cell);
            hasher.update(&[state_discriminant(rec.state)]);
            hasher.update(&rec.last_transition_tick.0.to_le_bytes());
            hasher.update(&rec.collider_body_count.to_le_bytes());
            match rec.collider_payload_blake3 {
                Some(digest) => {
                    hasher.update(&[1]);
                    hasher.update(&digest);
                }
                None => {
                    hasher.update(&[0]);
                }
            }
        }
        hasher.update(&(self.load_queue.len() as u64).to_le_bytes());
        for &cell in &self.load_queue {
            hash_cell(&mut hasher, cell);
        }
        hasher.update(&(self.unload_queue.len() as u64).to_le_bytes());
        for &cell in &self.unload_queue {
            hash_cell(&mut hasher, cell);
        }
        *hasher.finalize().as_bytes()
    }

    fn remove_from_load_queue(&mut self, cell: CellId) {
        if self.load_queue_set.remove(&cell) {
            self.load_queue.retain(|&c| c != cell);
        }
    }

    fn remove_from_unload_queue(&mut self, cell: CellId) {
        if self.unload_queue_set.remove(&cell) {
            self.unload_queue.retain(|&c| c != cell);
        }
    }
}

#[inline]
fn hash_cell(hasher: &mut blake3::Hasher, cell: CellId) {
    hasher.update(&cell.0.x.to_le_bytes());
    hasher.update(&cell.0.y.to_le_bytes());
    hasher.update(&cell.0.z.to_le_bytes());
}

#[inline]
const fn state_discriminant(state: CellPhysicsReadinessState) -> u8 {
    match state {
        CellPhysicsReadinessState::Unloaded => 0,
        CellPhysicsReadinessState::StreamingCollisionPayload => 1,
        CellPhysicsReadinessState::ColliderArmedReady => 2,
        CellPhysicsReadinessState::ActiveSimulation => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::I64Vec3;
    use nomos_core::{CELL_SIZE_MICROMETERS, MICROMETERS_PER_METER};
    use nomos_ecs::SimWorld;

    fn arm_and_activate_cell(mgr: &mut StreamingChunkManager, cell: CellId, tick: Tick) {
        mgr.begin_streaming_collision(cell, tick)
            .expect("Unloaded -> StreamingCollisionPayload");
        let payload = format!("jolt_bvh_chunk_{}_{}_{}", cell.0.x, cell.0.y, cell.0.z);
        mgr.mark_collider_armed(cell, payload.as_bytes(), 12, tick.next().unwrap())
            .expect("StreamingCollisionPayload -> ColliderArmedReady");
        mgr.activate_cell_simulation(cell, tick.advance(2).unwrap())
            .expect("ColliderArmedReady -> ActiveSimulation");
    }

    #[test]
    fn fast_movement_across_64m_cell_boundaries_blocks_gravity_until_active_simulation() {
        let mut mgr = StreamingChunkManager::new();
        let origin_cell = CellId::new(0, 0, 0);
        let east_cell = CellId::new(1, 0, 0);
        let west_cell = CellId::new(-1, 0, 0);
        let runner = EntityId::new(7, 1);

        // Arm only the starting cell (0, 0, 0).
        arm_and_activate_cell(&mut mgr, origin_cell, Tick(1));

        // High-speed runner starts at x = 62m, y = 2m inside cell (0, 0, 0).
        let mut pos = WorldPos::from_meters_i64(62, 2, 0).expect("valid start pos");
        let floor_y_um = 0_i64;
        let gravity_drop_per_tick_um = -200_000_i64; // -0.2 m/tick downward acceleration proxy

        // Inside active cell (0,0,0), gravity is permitted.
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, pos),
            EntityGravityGateDecision::StepGravity
        );

        // Sprint eastward at 1.5m/tick across the 64m boundary into cell (1, 0, 0) while UNLOADED.
        for step in 0..4 {
            pos = pos
                .checked_translate(I64Vec3::new(1_500_000, 0, 0))
                .expect("translate east");
            let decision = mgr.evaluate_entity_gravity_gate(runner, pos);
            if pos.cell_id() == origin_cell {
                assert_eq!(decision, EntityGravityGateDecision::StepGravity);
            } else {
                // Crossed 64,000,000 um into (1, 0, 0) -> MUST enter kinematic stasis!
                assert_eq!(
                    decision,
                    EntityGravityGateDecision::HoldKinematicStasis {
                        cell: east_cell,
                        state: CellPhysicsReadinessState::Unloaded,
                    },
                    "step {step} crossed into unloaded cell and must block gravity"
                );
            }
            if decision.allows_gravity_step() {
                pos.0.y = (pos.0.y + gravity_drop_per_tick_um).max(floor_y_um);
            }
        }
        assert_eq!(pos.cell_id(), east_cell);
        let stasis_y = pos.0.y;
        assert!(stasis_y >= floor_y_um, "entity must never fall below floor");

        // Stage 1: begin streaming collision payload -> STILL kinematic stasis & premature activation rejected!
        mgr.begin_streaming_collision(east_cell, Tick(10))
            .expect("begin streaming east cell");
        assert_eq!(
            mgr.activate_cell_simulation(east_cell, Tick(11)),
            Err(StreamingGateError::PhysicsColliderNotReady(
                east_cell,
                CellPhysicsReadinessState::StreamingCollisionPayload,
            ))
        );
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, pos),
            EntityGravityGateDecision::HoldKinematicStasis {
                cell: east_cell,
                state: CellPhysicsReadinessState::StreamingCollisionPayload,
            }
        );

        // Stage 2: collider armed ready -> STILL kinematic stasis until ActiveSimulation completes!
        mgr.mark_collider_armed(east_cell, b"east_chunk_static_floor_bvh", 8, Tick(12))
            .expect("arm east collider");
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, pos),
            EntityGravityGateDecision::HoldKinematicStasis {
                cell: east_cell,
                state: CellPhysicsReadinessState::ColliderArmedReady,
            }
        );
        // Simulate another tick while still ColliderArmedReady -> y remains frozen in stasis.
        if mgr
            .evaluate_entity_gravity_gate(runner, pos)
            .allows_gravity_step()
        {
            pos.0.y += gravity_drop_per_tick_um;
        }
        assert_eq!(pos.0.y, stasis_y);

        // Stage 3: activate simulation -> gravity stepping resumes safely on armed floor!
        mgr.activate_cell_simulation(east_cell, Tick(13))
            .expect("activate east cell");
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, pos),
            EntityGravityGateDecision::StepGravity
        );

        // Also test negative Euclidean boundary crossing (0 -> -1 um maps to cell -1!).
        let just_west = WorldPos::from_micrometers(-1, MICROMETERS_PER_METER, 0);
        assert_eq!(just_west.cell_id(), west_cell);
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, just_west),
            EntityGravityGateDecision::HoldKinematicStasis {
                cell: west_cell,
                state: CellPhysicsReadinessState::Unloaded,
            }
        );

        // Swept boundary check catches crossing from active (0,0,0) into unloaded (-1,0,0).
        let just_inside_origin = WorldPos::from_micrometers(100, MICROMETERS_PER_METER, 0);
        assert_eq!(
            mgr.evaluate_entity_swept_gravity_gate(runner, just_inside_origin, just_west),
            EntityGravityGateDecision::HoldKinematicStasis {
                cell: west_cell,
                state: CellPhysicsReadinessState::Unloaded,
            }
        );

        // Unloading east_cell immediately re-engages kinematic stasis!
        let prev = mgr.unload_cell(east_cell, Tick(20));
        assert_eq!(prev, CellPhysicsReadinessState::ActiveSimulation);
        assert_eq!(
            mgr.evaluate_entity_gravity_gate(runner, pos),
            EntityGravityGateDecision::HoldKinematicStasis {
                cell: east_cell,
                state: CellPhysicsReadinessState::Unloaded,
            }
        );
    }

    #[test]
    fn focus_cell_updates_queue_loads_and_unloads_deterministically_with_hysteresis() {
        let mut mgr_a = StreamingChunkManager::new();
        let mut mgr_b = StreamingChunkManager::new();

        // Focus at origin with load_radius = 1 (3x3x3 = 27 cells), unload_radius = 2.
        let update_a = mgr_a.update_focus_cell(CellId::ZERO, 1, 2);
        let update_b = mgr_b.update_focus_cell(CellId::ZERO, 1, 2);
        assert_eq!(update_a, update_b);
        assert_eq!(update_a.queued_loads.len(), 27);
        assert!(update_a.queued_unloads.is_empty());
        // Center cell (distance 0) MUST always be first in load queue.
        assert_eq!(update_a.queued_loads[0], CellId::ZERO);

        // Activate all 27 queued cells deterministically.
        let mut tick = Tick(1);
        while let Some(cell) = mgr_a.pop_next_load() {
            arm_and_activate_cell(&mut mgr_a, cell, tick);
            let cell_b = mgr_b.pop_next_load().expect("mirror queue pop");
            assert_eq!(cell, cell_b);
            arm_and_activate_cell(&mut mgr_b, cell_b, tick);
            tick = tick.advance(3).unwrap();
        }
        assert_eq!(mgr_a.active_cell_count(), 27);
        assert_eq!(mgr_a.state_hash_blake3(), mgr_b.state_hash_blake3());

        // Move focus +1 cell east to (1, 0, 0):
        // Old west cells at cx = -1 are at distance 2 <= unload_radius(2), so ZERO unloads yet (hysteresis)!
        let step1 = mgr_a.update_focus_cell(CellId::new(1, 0, 0), 1, 2);
        assert_eq!(step1.queued_loads.len(), 9); // New cx = +2 plane (3x3)
        assert!(step1.queued_unloads.is_empty());

        // Move focus further east to (2, 0, 0):
        // Now old west plane cx = -1 is at distance 3 > unload_radius(2) -> queued for unload!
        let step2 = mgr_a.update_focus_cell(CellId::new(2, 0, 0), 1, 2);
        assert_eq!(step2.queued_unloads.len(), 9);
        assert!(step2.queued_unloads.iter().all(|c| c.0.x == -1));

        // Unload all queued cells and verify state returns to Unloaded.
        while let Some(cell) = mgr_a.pop_next_unload() {
            let prev = mgr_a.unload_cell(cell, tick);
            assert_eq!(prev, CellPhysicsReadinessState::ActiveSimulation);
            assert_eq!(mgr_a.cell_state(cell), CellPhysicsReadinessState::Unloaded);
            tick = tick.next().unwrap();
        }
        assert_eq!(mgr_a.active_cell_count(), 18);

        // Prune unloaded records not queued for load, then verify backtrack cancels pending unloads.
        assert_eq!(mgr_a.prune_unloaded_records(), 9);
        let step3 = mgr_a.update_focus_cell(CellId::new(3, 0, 0), 1, 2);
        assert_eq!(step3.queued_unloads.len(), 9);
        assert_eq!(mgr_a.unload_queue().len(), 9);
        // Backtracking to (2, 0, 0) cancels the pending unloads of cx = 0!
        let _backtrack = mgr_a.update_focus_cell(CellId::new(2, 0, 0), 1, 2);
        assert!(mgr_a.unload_queue().is_empty());
        assert_eq!(mgr_a.focus_cell(), Some(CellId::new(2, 0, 0)));
    }

    #[test]
    fn lifecycle_rejects_illegal_state_skips_and_evaluates_sim_world_view() {
        let mut mgr = StreamingChunkManager::new();
        let cell_a = CellId::new(0, 0, 0);
        let cell_b = CellId::new(2, 0, -1);

        // Cannot skip directly from Unloaded to ColliderArmedReady or ActiveSimulation.
        assert_eq!(
            mgr.mark_collider_armed(cell_a, b"mesh", 1, Tick(1)),
            Err(StreamingGateError::InvalidLifecycleTransition {
                cell: cell_a,
                from: CellPhysicsReadinessState::Unloaded,
                to: CellPhysicsReadinessState::ColliderArmedReady,
            })
        );
        assert_eq!(
            mgr.activate_cell_simulation(cell_a, Tick(1)),
            Err(StreamingGateError::PhysicsColliderNotReady(
                cell_a,
                CellPhysicsReadinessState::Unloaded,
            ))
        );

        // Empty collider payload must be rejected.
        mgr.begin_streaming_collision(cell_a, Tick(1)).unwrap();
        assert_eq!(
            mgr.mark_collider_armed(cell_a, b"", 0, Tick(2)),
            Err(StreamingGateError::EmptyCollisionPayload(cell_a))
        );
        mgr.mark_collider_armed(cell_a, b"valid_bvh", 4, Tick(3))
            .unwrap();
        mgr.activate_cell_simulation(cell_a, Tick(4)).unwrap();

        // Evaluate read-only SimWorldView across entities in active vs unloaded cells.
        let mut sim = SimWorld::new();
        let e_active = sim.spawn();
        let e_stasis = sim.spawn();
        sim.insert_component(
            e_active,
            SimTransform {
                position: WorldPos::from_meters_i64(10, 1, 5).unwrap(),
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .unwrap();
        sim.insert_component(
            e_stasis,
            SimTransform {
                position: WorldPos::from_micrometers(
                    2 * CELL_SIZE_MICROMETERS + 500,
                    0,
                    -CELL_SIZE_MICROMETERS + 1,
                ),
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .unwrap();

        let view = sim.view();
        let decisions = mgr.evaluate_sim_world_gravity_gates(&view);
        assert_eq!(
            decisions.get(&e_active),
            Some(&EntityGravityGateDecision::StepGravity)
        );
        assert_eq!(
            decisions.get(&e_stasis),
            Some(&EntityGravityGateDecision::HoldKinematicStasis {
                cell: cell_b,
                state: CellPhysicsReadinessState::Unloaded,
            })
        );
    }
}
