#![forbid(unsafe_code)]
//! `nomos_save` — Streaming `PhysicsReadinessGate` & Deterministic Save Schema Migrator.
//!
//! Prevents open-world / box-sandbox streaming fall-through bugs by locking dynamic bodies in
//! newly entered [`nomos_core::CellId`] partitions until collision geometry is resident and armed.

use nomos_core::{CellId, Tick};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Streaming lifecycle state for a 64m [`CellId`] partition (`Physics Readiness Gate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellPhysicsReadinessState {
    Unloaded,
    StreamingCollisionPayload,
    ColliderArmedReady,
    ActiveSimulation,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum StreamingGateError {
    #[error("cannot activate simulation in cell {0:?} before ColliderArmedReady (current={1:?})")]
    PhysicsColliderNotReady(CellId, CellPhysicsReadinessState),
}

impl CellPhysicsReadinessState {
    /// Returns `true` iff dynamic bodies may safely step gravity inside this cell.
    #[inline]
    pub const fn allows_gravity_step(self) -> bool {
        matches!(self, Self::ActiveSimulation)
    }

    /// Transitions cell into `ActiveSimulation` only after `ColliderArmedReady` is reached.
    pub const fn arm_active_simulation(self, cell: CellId) -> Result<Self, StreamingGateError> {
        match self {
            Self::ColliderArmedReady | Self::ActiveSimulation => Ok(Self::ActiveSimulation),
            other => Err(StreamingGateError::PhysicsColliderNotReady(cell, other)),
        }
    }
}

/// Deterministic savegame envelope stamped with schema version, simulation tick, and BLAKE3 digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveSnapshotHeader {
    pub format_version: u32,
    pub saved_at_tick: Tick,
    pub cartridge_id: String,
    pub state_blake3: [u8; 32],
}

impl SaveSnapshotHeader {
    /// Stamps a [`SaveSnapshotHeader`] over a serialized deterministic state payload.
    pub fn from_payload(
        format_version: u32,
        saved_at_tick: Tick,
        cartridge_id: impl Into<String>,
        payload: &[u8],
    ) -> Self {
        Self {
            format_version,
            saved_at_tick,
            cartridge_id: cartridge_id.into(),
            state_blake3: *blake3::hash(payload).as_bytes(),
        }
    }

    /// Verifies that `payload` matches the recorded BLAKE3 digest.
    #[inline]
    pub fn verify_payload(&self, payload: &[u8]) -> bool {
        *blake3::hash(payload).as_bytes() == self.state_blake3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physics_readiness_gate_blocks_premature_gravity_activation() {
        let cell = CellId::new(0, 0, -1);
        assert!(CellPhysicsReadinessState::StreamingCollisionPayload
            .arm_active_simulation(cell)
            .is_err());
        let armed = CellPhysicsReadinessState::ColliderArmedReady
            .arm_active_simulation(cell)
            .expect("collider ready transitions to active");
        assert!(armed.allows_gravity_step());
    }
}
