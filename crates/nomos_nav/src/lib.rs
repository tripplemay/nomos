#![forbid(unsafe_code)]
//! `nomos_nav` — Navigation Mesh (`rerecast` / `navmesh-rs` / `landmass`) & `<15ms` Curtain-Buffer Gate.
//!
//! Runtime AI director obstacle/mechanism patches undergo an asynchronous Lookahead Curtain-Buffer
//! poison check (`DetourTileCache` `<2ms` + portal connectivity + pre-baked LOS envelope `<15ms`).
//! Any timeout or soft-lock instantaneously falls back (`0ms`) to an offline verified seed.

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};

/// Hard latency ceiling in microseconds (`15,000 μs = 15 ms`) for Curtain-Buffer verification.
pub const CURTAIN_BUFFER_BUDGET_US: u64 = 15_000;

/// Dynamic `DetourTileCache` slice budget in microseconds (`2,000 μs = 2 ms`).
pub const TILE_CACHE_SLICE_BUDGET_US: u64 = 2_000;

/// Outcome of the `<15ms` Lookahead Curtain-Buffer anti-softlock poison check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurtainPoisonCheckVerdict {
    /// Portal connectivity and LOS stealth corridor preserved within `<15ms`.
    Approved { elapsed_us: u64 },
    /// Rejected due to blocked critical path or budget timeout; instantly switches to offline seed.
    RejectedFallbackOfflineSeed {
        reason: String,
        fallback_seed_id: u64,
    },
}

/// Navigation corridor reachability query between two authoritative world positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavCorridorQuery {
    pub start: WorldPos,
    pub goal: WorldPos,
    pub agent_radius_um: i64,
}
