#![forbid(unsafe_code)]
//! `nomos_physics` — Deterministic Double-Precision Physics Contract (`oxijolt` Bridge).
//!
//! Enforces region-origin `WorldPos -> glam::DVec3` (`RVec3(f64)`) coordinate feeding and
//! deterministic `(hit_fraction, BodyId)` query sorting across multi-core worker threads.

use core::cmp::Ordering;

use glam::DVec3;
use nomos_core::{math::DetMath, CellId, Tick, WorldPos};
use serde::{Deserialize, Serialize};

/// Deterministic physics body identifier.
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct BodyId(pub u32);

/// Fixed-timestep deterministic physics configuration (`JPH_CROSS_PLATFORM_DETERMINISTIC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicsStepConfig {
    pub tick_rate_hz: u32,
    pub cross_platform_deterministic: bool,
    pub double_precision_rvec3: bool,
    pub anchor_cell: CellId,
}

impl Default for PhysicsStepConfig {
    fn default() -> Self {
        Self {
            tick_rate_hz: 60,
            cross_platform_deterministic: true,
            double_precision_rvec3: true,
            anchor_cell: CellId::ZERO,
        }
    }
}

impl PhysicsStepConfig {
    /// Converts an authoritative [`WorldPos`] to region-relative double-precision meters (`RVec3`).
    #[inline]
    pub fn to_jolt_rvec3(&self, pos: WorldPos) -> DVec3 {
        pos.region_relative_meters_f64(self.anchor_cell.origin_world_pos())
    }
}

/// Raycast / shape-cast intersection record subject to deterministic ordering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsQueryHit {
    pub hit_fraction: f32,
    pub body_id: BodyId,
    pub hit_pos: WorldPos,
}

impl PhysicsQueryHit {
    /// Canonical total comparison ordering by `(canonicalized_hit_fraction, BodyId)`.
    #[inline]
    pub fn deterministic_cmp(&self, other: &Self) -> Ordering {
        let a = DetMath::canonicalize_f32(self.hit_fraction);
        let b = DetMath::canonicalize_f32(other.hit_fraction);
        a.total_cmp(&b)
            .then_with(|| self.body_id.cmp(&other.body_id))
    }
}

/// Sorts concurrent physics query hits deterministically by `(HitFraction, BodyId)`.
pub fn sort_query_hits_deterministic(hits: &mut [PhysicsQueryHit]) {
    hits.sort_by(PhysicsQueryHit::deterministic_cmp);
}

/// Trait implemented by deterministic physics backends (`oxijolt` runtime & `parry3d` offline).
pub trait DeterministicPhysicsBackend {
    fn step_deterministic(&mut self, tick: Tick, config: &PhysicsStepConfig);
    fn state_recorder_digest(&self) -> [u8; 32];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_hits_sort_deterministically_by_fraction_then_body_id() {
        let mut hits = [
            PhysicsQueryHit {
                hit_fraction: 0.5,
                body_id: BodyId(42),
                hit_pos: WorldPos::ZERO,
            },
            PhysicsQueryHit {
                hit_fraction: 0.25,
                body_id: BodyId(99),
                hit_pos: WorldPos::ZERO,
            },
            PhysicsQueryHit {
                hit_fraction: 0.5,
                body_id: BodyId(7),
                hit_pos: WorldPos::ZERO,
            },
        ];
        sort_query_hits_deterministic(&mut hits);
        assert_eq!(hits[0].body_id, BodyId(99));
        assert_eq!(hits[1].body_id, BodyId(7));
        assert_eq!(hits[2].body_id, BodyId(42));
    }
}
