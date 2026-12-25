//! `<15ms` Lookahead Curtain-Buffer Poison Checker.
//!
//! Applies candidate AI-Director obstacle patches onto a Copy-on-Write clone of
//! [`DynamicTileCache`], verifies all critical stealth corridors via deterministic A* and
//! preserves pre-baked LOS envelopes within `CURTAIN_BUFFER_BUDGET_US` (`15,000 μs`).
//! Any corridor blockage, LOS violation, or latency overrun instantaneously falls back
//! to `fallback_seed_id` without mutating the live navigation cache.

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};

use crate::astar::{find_path_with_stats, DEFAULT_MAX_EXPANDED_NODES};
use crate::grid::{DynamicTileCache, NavObstacleAabb, NavObstacleId};
use crate::{
    CurtainPoisonCheckVerdict, NavCorridorQuery, CURTAIN_BUFFER_BUDGET_US,
    TILE_CACHE_SLICE_BUDGET_US,
};

/// Pre-baked line-of-sight envelope segment verified during Curtain-Buffer poison checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LosSightlineSegment {
    pub label: String,
    pub from: WorldPos,
    pub to: WorldPos,
    /// When `true`, the sightline MUST remain unobstructed; when `false`, cover MUST remain intact.
    pub must_remain_clear: bool,
}

/// Candidate runtime AI-Director navigation patch validated against the Curtain-Buffer contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurtainPatchProposal {
    pub patch_id: u64,
    pub fallback_seed_id: u64,
    pub add_obstacles: Vec<NavObstacleAabb>,
    pub remove_obstacle_ids: Vec<NavObstacleId>,
    pub critical_corridors: Vec<NavCorridorQuery>,
    pub los_envelope: Vec<LosSightlineSegment>,
    /// Total Curtain-Buffer latency ceiling in microseconds (defaults to `15_000 μs`).
    pub budget_us: u64,
    /// Dynamic tile-cache slice latency ceiling in microseconds (defaults to `2_000 μs`).
    pub tile_slice_budget_us: u64,
}

impl CurtainPatchProposal {
    /// Constructs a proposal initialized with canonical engine budgets (`15ms` / `2ms`).
    pub fn new(patch_id: u64, fallback_seed_id: u64) -> Self {
        Self {
            patch_id,
            fallback_seed_id,
            add_obstacles: Vec::new(),
            remove_obstacle_ids: Vec::new(),
            critical_corridors: Vec::new(),
            los_envelope: Vec::new(),
            budget_us: CURTAIN_BUFFER_BUDGET_US,
            tile_slice_budget_us: TILE_CACHE_SLICE_BUDGET_US,
        }
    }
}

/// Budget timer abstraction: uses host wall-clock on non-wasm32 targets (behind local `#[allow]`)
/// and a deterministic work-unit step counter on `wasm32-unknown-unknown`.
struct BudgetClock {
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_types)]
    start: std::time::Instant,
    deterministic_steps_us: u64,
    force_deterministic: bool,
}

impl BudgetClock {
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    fn start(force_deterministic: bool) -> Self {
        Self {
            start: std::time::Instant::now(),
            deterministic_steps_us: 0,
            force_deterministic,
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn start(force_deterministic: bool) -> Self {
        Self {
            deterministic_steps_us: 0,
            force_deterministic,
        }
    }

    #[inline]
    fn record_work_units(&mut self, units_us: u64) {
        self.deterministic_steps_us = self.deterministic_steps_us.saturating_add(units_us);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    fn elapsed_us(&self) -> u64 {
        if self.force_deterministic {
            self.deterministic_steps_us
        } else {
            self.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[inline]
    fn elapsed_us(&self) -> u64 {
        let _ = self.force_deterministic;
        self.deterministic_steps_us
    }
}

/// Verifies a [`CurtainPatchProposal`] against a Copy-on-Write clone of `base_cache`.
///
/// Guarantees:
/// 1. `base_cache` is never mutated.
/// 2. Dynamic tile-cache updates execute on CoW-cloned tiles within `tile_slice_budget_us` (`<2ms`).
/// 3. Every critical [`NavCorridorQuery`] remains reachable via deterministic A*.
/// 4. Every pre-baked [`LosSightlineSegment`] preserves its clear/occluded envelope.
/// 5. Any failure or budget overrun immediately returns `RejectedFallbackOfflineSeed`.
pub fn verify_curtain_buffer_patch(
    base_cache: &DynamicTileCache,
    proposal: &CurtainPatchProposal,
) -> CurtainPoisonCheckVerdict {
    verify_curtain_buffer_patch_inner(base_cache, proposal, false).0
}

/// Pure deterministic step-counter variant of [`verify_curtain_buffer_patch`] whose reported
/// `elapsed_us` is bit-identical across Native and `wasm32-unknown-unknown` runs.
pub fn verify_curtain_buffer_patch_deterministic(
    base_cache: &DynamicTileCache,
    proposal: &CurtainPatchProposal,
) -> CurtainPoisonCheckVerdict {
    verify_curtain_buffer_patch_inner(base_cache, proposal, true).0
}

/// Runs the Curtain-Buffer poison check and returns the mutated CoW [`DynamicTileCache`] on approval.
pub fn verify_and_prepare_curtain_patch(
    base_cache: &DynamicTileCache,
    proposal: &CurtainPatchProposal,
) -> (CurtainPoisonCheckVerdict, Option<DynamicTileCache>) {
    verify_curtain_buffer_patch_inner(base_cache, proposal, false)
}

fn verify_curtain_buffer_patch_inner(
    base_cache: &DynamicTileCache,
    proposal: &CurtainPatchProposal,
    force_deterministic_clock: bool,
) -> (CurtainPoisonCheckVerdict, Option<DynamicTileCache>) {
    let mut clock = BudgetClock::start(force_deterministic_clock);

    // Stage 1: O(1) Copy-on-Write snapshot clone + incremental dynamic tile mutations (<2ms slice).
    let mut cow_cache = base_cache.clone();
    let slice_start_us = clock.elapsed_us();

    for &obs_id in &proposal.remove_obstacle_ids {
        if let Err(err) = cow_cache.remove_dynamic_obstacle(obs_id) {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!("patch {}: remove failed ({err})", proposal.patch_id),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }
        clock.record_work_units(5);
    }

    for &obstacle in &proposal.add_obstacles {
        if let Err(err) = cow_cache.add_dynamic_obstacle(obstacle) {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!("patch {}: invalid obstacle ({err})", proposal.patch_id),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }
        clock.record_work_units(10);
    }

    let tile_slice_us = clock.elapsed_us().saturating_sub(slice_start_us);
    if tile_slice_us > proposal.tile_slice_budget_us {
        return (
            CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                reason: format!(
                    "patch {}: tile-cache slice exceeded budget ({}us > {}us)",
                    proposal.patch_id, tile_slice_us, proposal.tile_slice_budget_us
                ),
                fallback_seed_id: proposal.fallback_seed_id,
            },
            None,
        );
    }

    // Stage 2: Critical portal/stealth corridor connectivity verification.
    for (idx, corridor) in proposal.critical_corridors.iter().enumerate() {
        if clock.elapsed_us() > proposal.budget_us {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!(
                        "patch {}: Curtain-Buffer budget exceeded before corridor #{idx} ({}us > {}us)",
                        proposal.patch_id,
                        clock.elapsed_us(),
                        proposal.budget_us
                    ),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }

        let res = find_path_with_stats(&cow_cache, corridor, DEFAULT_MAX_EXPANDED_NODES);
        clock.record_work_units((res.expanded_nodes as u64).max(1));

        if res.waypoints.is_none() {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!(
                        "patch {}: critical corridor #{idx} soft-locked/unreachable",
                        proposal.patch_id
                    ),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }
    }

    // Stage 3: Pre-baked LOS envelope preservation verification.
    for sightline in &proposal.los_envelope {
        if clock.elapsed_us() > proposal.budget_us {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!(
                        "patch {}: Curtain-Buffer budget exceeded during LOS check '{}'",
                        proposal.patch_id, sightline.label
                    ),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }

        let occluded = cow_cache
            .all_active_obstacles()
            .any(|aabb| aabb.intersects_segment(sightline.from, sightline.to));
        clock.record_work_units(2);

        if sightline.must_remain_clear && occluded {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!(
                        "patch {}: LOS envelope violated — sightline '{}' occluded",
                        proposal.patch_id, sightline.label
                    ),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }
        if !sightline.must_remain_clear && !occluded {
            return (
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    reason: format!(
                        "patch {}: LOS cover envelope broken — sightline '{}' exposed",
                        proposal.patch_id, sightline.label
                    ),
                    fallback_seed_id: proposal.fallback_seed_id,
                },
                None,
            );
        }
    }

    let elapsed_us = clock.elapsed_us();
    if elapsed_us > proposal.budget_us {
        return (
            CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                reason: format!(
                    "patch {}: total Curtain-Buffer latency exceeded budget ({}us > {}us)",
                    proposal.patch_id, elapsed_us, proposal.budget_us
                ),
                fallback_seed_id: proposal.fallback_seed_id,
            },
            None,
        );
    }

    (
        CurtainPoisonCheckVerdict::Approved { elapsed_us },
        Some(cow_cache),
    )
}
