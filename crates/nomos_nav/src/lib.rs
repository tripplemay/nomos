#![forbid(unsafe_code)]
//! `nomos_nav` — Navigation Mesh (`rerecast` / `navmesh-rs` / `landmass`) & `<15ms` Curtain-Buffer Gate.
//!
//! Runtime AI director obstacle/mechanism patches undergo an asynchronous Lookahead Curtain-Buffer
//! poison check (`DetourTileCache` `<2ms` + portal connectivity + pre-baked LOS envelope `<15ms`).
//! Any timeout or soft-lock instantaneously falls back (`0ms`) to an offline verified seed.

pub mod astar;
pub mod crowd;
pub mod curtain;
pub mod grid;

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use astar::{find_path, find_path_with_stats, AStarSearchResult, DEFAULT_MAX_EXPANDED_NODES};
pub use crowd::{CrowdAgent, CrowdSteerOutput, CrowdSteeringConfig, CrowdSteeringSolver};
pub use curtain::{
    verify_and_prepare_curtain_patch, verify_curtain_buffer_patch,
    verify_curtain_buffer_patch_deterministic, CurtainPatchProposal, LosSightlineSegment,
};
pub use grid::{
    DynamicTileCache, NavCellCoord, NavGridConfig, NavObstacleAabb, NavObstacleId, NavTile,
    NavTileGrid, TileKey, DEFAULT_AGENT_HEIGHT_UM, DEFAULT_AGENT_RADIUS_UM, DEFAULT_CELL_SIZE_UM,
    DEFAULT_MAX_STEP_HEIGHT_UM, TILE_SIDE_CELLS,
};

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

/// Errors produced during navigation grid construction or dynamic obstacle mutation.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NavError {
    #[error("invalid navigation grid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid obstacle AABB bounds: {0}")]
    InvalidObstacleBounds(String),
    #[error("dynamic obstacle {0:?} not found in tile cache")]
    ObstacleNotFound(NavObstacleId),
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use nomos_core::{CellId, MICROMETERS_PER_METER};
    use nomos_world_ir::{
        BoundsUm, CardinalDirection, PrefabColliderSpec, PrefabRef, ResolvedEntityRecord,
        ResolvedSceneLockfile,
    };

    use super::*;

    /// Builds a deterministic `m01_qinghe_relay`-like [`ResolvedSceneLockfile`] using only
    /// universal `nomos_world_ir` types (zero reverse dependency on `cartridges/*`).
    fn build_qinghe_like_lockfile() -> ResolvedSceneLockfile {
        let m = MICROMETERS_PER_METER;
        let entities = vec![
            // Central courtyard divider wall blocking straight North-South line from (0, 0) to (0, -14m)
            ResolvedEntityRecord {
                id: "courtyard_screen_wall".to_owned(),
                prefab: PrefabRef("cas://test_nav/rammed_earth_wall_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(0, 0, -7 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: CardinalDirection::NorthNegZ.to_yaw_micro_rad(),
                bounds_um: BoundsUm {
                    min_um: [-4 * m, 0, -500_000],
                    max_um: [4 * m, 3 * m, 500_000],
                },
                merged_fields: BTreeMap::new(),
                collider: Some(PrefabColliderSpec::Box {
                    half_extents_um: [4 * m, 1_500_000, 500_000],
                }),
            },
            // East watchtower (10m, 0, -12m)
            ResolvedEntityRecord {
                id: "watchtower_east".to_owned(),
                prefab: PrefabRef("cas://test_nav/song_watchtower_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(10 * m, 0, -12 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: CardinalDirection::WestNegX.to_yaw_micro_rad(),
                bounds_um: BoundsUm {
                    min_um: [-1_500_000, 0, -1_500_000],
                    max_um: [1_500_000, 6_500_000, 1_500_000],
                },
                merged_fields: BTreeMap::new(),
                collider: Some(PrefabColliderSpec::Box {
                    half_extents_um: [1_500_000, 3_250_000, 1_500_000],
                }),
            },
            // West perimeter wall rotated EastPosX so it runs along Z from -16m to -8m at x=-8m
            ResolvedEntityRecord {
                id: "perimeter_wall_west".to_owned(),
                prefab: PrefabRef("cas://test_nav/rammed_earth_wall_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(-8 * m, 0, -12 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: CardinalDirection::EastPosX.to_yaw_micro_rad(),
                bounds_um: BoundsUm {
                    min_um: [-4 * m, 0, -500_000],
                    max_um: [4 * m, 3 * m, 500_000],
                },
                merged_fields: BTreeMap::new(),
                collider: Some(PrefabColliderSpec::Box {
                    half_extents_um: [4 * m, 1_500_000, 500_000],
                }),
            },
            // Supply crate next to west wall
            ResolvedEntityRecord {
                id: "supply_crate_01".to_owned(),
                prefab: PrefabRef("cas://test_nav/supply_crate_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(-6_950_000, 500_000, -12 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: 0,
                bounds_um: BoundsUm {
                    min_um: [-500_000, -500_000, -500_000],
                    max_um: [500_000, 500_000, 500_000],
                },
                merged_fields: BTreeMap::new(),
                collider: Some(PrefabColliderSpec::Box {
                    half_extents_um: [500_000, 500_000, 500_000],
                }),
            },
            // Elevated oil lantern (collider=None, should NOT block walking)
            ResolvedEntityRecord {
                id: "watchtower_lantern".to_owned(),
                prefab: PrefabRef("cas://test_nav/oil_lantern_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(0, 3_500_000, -3 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: 0,
                bounds_um: BoundsUm {
                    min_um: [-150_000, -250_000, -150_000],
                    max_um: [150_000, 250_000, 150_000],
                },
                merged_fields: BTreeMap::new(),
                collider: None,
            },
            // Dynamic Capsule sentry (should NOT be baked as static wall)
            ResolvedEntityRecord {
                id: "jin_gate_sentry".to_owned(),
                prefab: PrefabRef("cas://test_nav/jin_heavy_sentry_v1".to_owned()),
                world_pos: WorldPos::from_micrometers(2 * m, 0, -15 * m),
                cell_id: CellId::ZERO,
                yaw_micro_rad: CardinalDirection::SouthPosZ.to_yaw_micro_rad(),
                bounds_um: BoundsUm {
                    min_um: [-350_000, 0, -350_000],
                    max_um: [350_000, 1_800_000, 350_000],
                },
                merged_fields: BTreeMap::new(),
                collider: Some(PrefabColliderSpec::Capsule {
                    half_cylinder_height_um: 550_000,
                    radius_um: 350_000,
                }),
            },
        ];

        let resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&entities);
        ResolvedSceneLockfile {
            format_version: ResolvedSceneLockfile::FORMAT_VERSION,
            scene_id: "m01_qinghe_nav_fixture".to_owned(),
            anchor_cell: CellId::ZERO,
            source_blake3: resolved_blake3.clone(),
            resolved_blake3,
            entities,
        }
    }

    #[test]
    fn navmesh_build_from_qinghe_obstacles_and_astar_routes_around_walls() {
        let m = MICROMETERS_PER_METER;
        let lockfile = build_qinghe_like_lockfile();
        let config = NavGridConfig::default()
            .with_bounds_from_lockfile(&lockfile, 6 * m)
            .expect("valid bounds");
        let grid = NavTileGrid::from_resolved_lockfile(&lockfile, config).expect("build grid");

        // Wall center (0, 0, -7m) must be blocked; capsule sentry & lantern locations remain walkable.
        assert!(!grid.is_walkable(grid.world_to_cell(WorldPos::from_micrometers(0, 0, -7 * m))));
        assert!(grid.is_walkable(grid.world_to_cell(WorldPos::from_micrometers(0, 0, -3 * m))));
        assert!(grid.is_walkable(grid.world_to_cell(WorldPos::from_micrometers(2 * m, 0, -15 * m))));

        let query = NavCorridorQuery {
            start: WorldPos::from_micrometers(0, 0, 0),
            goal: WorldPos::from_micrometers(0, 0, -14 * m),
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
        };
        let path_a = grid.find_path(&query).expect("path around central wall");
        let path_b = grid.find_path(&query).expect("deterministic repeat path");
        assert_eq!(path_a, path_b);
        assert_eq!(path_a.first().copied(), Some(query.start));
        assert_eq!(path_a.last().copied(), Some(query.goal));

        // Path must detour outside the inflated central wall [-4.35m..+4.35m] when crossing z = -7m.
        let detoured = path_a
            .iter()
            .any(|p| p.0.x.abs() >= 4 * m + DEFAULT_AGENT_RADIUS_UM);
        assert!(detoured, "expected A* path to detour around wall, got {path_a:?}");
    }

    #[test]
    fn dynamic_obstacle_cow_reroute_under_2ms_and_clean_removal() {
        let m = MICROMETERS_PER_METER;
        let lockfile = build_qinghe_like_lockfile();
        let config = NavGridConfig::default()
            .with_bounds_from_lockfile(&lockfile, 6 * m)
            .expect("valid bounds");
        let base_cache =
            DynamicTileCache::from_resolved_lockfile(&lockfile, config).expect("build cache");
        let base_digest = base_cache.blake3_digest();

        let query = NavCorridorQuery {
            start: WorldPos::from_micrometers(0, 0, 0),
            goal: WorldPos::from_micrometers(0, 0, -14 * m),
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
        };
        let initial_path = base_cache.find_path(&query).expect("initial path");
        let initial_went_west = initial_path.iter().any(|p| p.0.x <= -4 * m);

        // CoW clone shares all tiles before mutation.
        let mut live_cache = base_cache.clone();
        assert_eq!(live_cache.shared_tile_count(), live_cache.tile_count());
        assert!(live_cache.tile_count() > 0);

        // Block whichever side (west or east) A* initially chose, forcing a dynamic re-route!
        let dynamic_barricade = if initial_went_west {
            NavObstacleAabb::new([-10 * m, 0, -8 * m], [-3 * m, 2 * m, -6 * m]).unwrap()
        } else {
            NavObstacleAabb::new([3 * m, 0, -8 * m], [12 * m, 2 * m, -6 * m]).unwrap()
        };

        #[cfg(not(target_arch = "wasm32"))]
        #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
        let t0 = std::time::Instant::now();

        let obs_id = live_cache
            .add_dynamic_obstacle(dynamic_barricade)
            .expect("add dynamic barricade");
        let rerouted_path = live_cache.find_path(&query).expect("rerouted path");

        #[cfg(not(target_arch = "wasm32"))]
        {
            let elapsed_us = t0.elapsed().as_micros() as u64;
            let budget_us = if cfg!(debug_assertions) {
                TILE_CACHE_SLICE_BUDGET_US * 15
            } else {
                TILE_CACHE_SLICE_BUDGET_US
            };
            assert!(
                elapsed_us < budget_us,
                "dynamic obstacle update + re-route took {elapsed_us}us (budget {budget_us}us)"
            );
        }

        // Only touched tiles were CoW-cloned; untouched tiles remain shared and base_cache is untouched!
        assert!(live_cache.shared_tile_count() < live_cache.tile_count());
        assert_eq!(base_cache.blake3_digest(), base_digest);
        assert_ne!(rerouted_path, initial_path);
        if initial_went_west {
            assert!(rerouted_path.iter().any(|p| p.0.x >= 4 * m));
        } else {
            assert!(rerouted_path.iter().any(|p| p.0.x <= -4 * m));
        }

        // Removing the dynamic barricade restores exact original reachability & path.
        live_cache
            .remove_dynamic_obstacle(obs_id)
            .expect("remove barricade");
        assert_eq!(live_cache.dynamic_obstacle_count(), 0);
        let restored_path = live_cache.find_path(&query).expect("restored path");
        assert_eq!(restored_path, initial_path);
    }

    #[test]
    fn crowd_steering_separates_four_converging_agents_without_interpenetration_or_deadlock() {
        let m = MICROMETERS_PER_METER;
        let radius = 400_000_i64; // 0.4 m
        let max_speed = 2_000_000_i64; // 2.0 m/s
        let goals = [
            WorldPos::from_micrometers(5 * m, 0, 0),
            WorldPos::from_micrometers(-5 * m, 0, 0),
            WorldPos::from_micrometers(0, 0, 5 * m),
            WorldPos::from_micrometers(0, 0, -5 * m),
        ];

        let mut agents = vec![
            CrowdAgent {
                id: 1,
                position: WorldPos::from_micrometers(-5 * m, 0, 0),
                velocity_um_per_s: [0, 0],
                preferred_velocity_um_per_s: [max_speed, 0],
                radius_um: radius,
                max_speed_um_per_s: max_speed,
            },
            CrowdAgent {
                id: 2,
                position: WorldPos::from_micrometers(5 * m, 0, 0),
                velocity_um_per_s: [0, 0],
                preferred_velocity_um_per_s: [-max_speed, 0],
                radius_um: radius,
                max_speed_um_per_s: max_speed,
            },
            CrowdAgent {
                id: 3,
                position: WorldPos::from_micrometers(0, 0, -5 * m),
                velocity_um_per_s: [0, 0],
                preferred_velocity_um_per_s: [0, max_speed],
                radius_um: radius,
                max_speed_um_per_s: max_speed,
            },
            CrowdAgent {
                id: 4,
                position: WorldPos::from_micrometers(0, 0, 5 * m),
                velocity_um_per_s: [0, 0],
                preferred_velocity_um_per_s: [0, -max_speed],
                radius_um: radius,
                max_speed_um_per_s: max_speed,
            },
        ];

        let solver = CrowdSteeringSolver::new(CrowdSteeringConfig::default());
        let min_allowed_dist_um = (2 * radius) as u128;
        let min_allowed_sq = min_allowed_dist_um * min_allowed_dist_um;

        // Simulate 160 ticks at 50ms = 8.0 seconds of crossing.
        for step in 0..160 {
            for (agent, &goal) in agents.iter_mut().zip(goals.iter()) {
                let [dx, _, dz] = goal.delta_um_i128(agent.position);
                let dist_sq = (dx as f64) * (dx as f64) + (dz as f64) * (dz as f64);
                let dist = nomos_core::math::DetMath::sqrt_f64(dist_sq);
                if dist < 50_000.0 {
                    agent.preferred_velocity_um_per_s = [0, 0];
                } else {
                    let speed = (max_speed as f64).min(dist * 2.0);
                    agent.preferred_velocity_um_per_s = [
                        nomos_core::math::DetMath::round_f64((dx as f64 / dist) * speed) as i64,
                        nomos_core::math::DetMath::round_f64((dz as f64 / dist) * speed) as i64,
                    ];
                }
            }

            let _ = solver.step_agents(&mut agents, 50);

            // Pairwise separation invariant: zero interpenetration at every single tick!
            for i in 0..agents.len() {
                for j in (i + 1)..agents.len() {
                    let dist_sq = agents[i]
                        .position
                        .distance_squared_um(agents[j].position)
                        .expect("dist_sq");
                    assert!(
                        dist_sq >= min_allowed_sq,
                        "interpenetration at tick {step} between agents {} and {}: dist_sq={dist_sq} < {min_allowed_sq}",
                        agents[i].id,
                        agents[j].id
                    );
                }
            }
        }

        // Every agent must reach its opposite goal (zero deadlock!).
        for (agent, &goal) in agents.iter().zip(goals.iter()) {
            let dist_sq = agent.position.distance_squared_um(goal).expect("dist_sq");
            let tol_um = 500_000_u128; // within 0.5m of goal
            assert!(
                dist_sq <= tol_um * tol_um,
                "agent {} deadlocked / failed to reach goal: pos={:?}, goal={:?}",
                agent.id,
                agent.position.0,
                goal.0
            );
        }
    }

    #[test]
    fn curtain_buffer_approves_safe_patch_and_rejects_corridor_blocking_wall_with_fallback() {
        let m = MICROMETERS_PER_METER;
        // Narrow 4m-wide stealth corridor bounded on X in [-2m..+2m], Z in [-10m..+2m].
        let config = NavGridConfig {
            cell_size_um: DEFAULT_CELL_SIZE_UM,
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
            agent_height_um: DEFAULT_AGENT_HEIGHT_UM,
            max_step_height_um: DEFAULT_MAX_STEP_HEIGHT_UM,
            floor_elevation_um: 0,
            min_cell_x: -4, // -2.0m
            max_cell_x: 3,  // +2.0m
            min_cell_z: -20, // -10.0m
            max_cell_z: 4,   // +2.5m
        };
        let base_cache = DynamicTileCache::new(config).expect("corridor cache");
        let base_digest = base_cache.blake3_digest();

        let critical_corridor = NavCorridorQuery {
            start: WorldPos::from_micrometers(0, 0, 1_500_000),
            goal: WorldPos::from_micrometers(0, 0, -9 * m),
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
        };
        let sightline = LosSightlineSegment {
            label: "gate_watch_los".to_owned(),
            from: WorldPos::from_micrometers(-1_500_000, 1_500_000, 0),
            to: WorldPos::from_micrometers(-1_500_000, 1_500_000, -8 * m),
            must_remain_clear: true,
        };

        // Case 1: Safe crate tucked into East alcove — leaves corridor & West LOS intact -> Approved <15ms!
        let mut safe_proposal = CurtainPatchProposal::new(101, 777);
        safe_proposal.add_obstacles.push(
            NavObstacleAabb::new([1_000_000, 0, -4_500_000], [1_800_000, 1_200_000, -3_500_000])
                .unwrap(),
        );
        safe_proposal.critical_corridors.push(critical_corridor);
        safe_proposal.los_envelope.push(sightline.clone());

        let verdict_ok = verify_curtain_buffer_patch(&base_cache, &safe_proposal);
        match verdict_ok {
            CurtainPoisonCheckVerdict::Approved { elapsed_us } => {
                assert!(elapsed_us <= CURTAIN_BUFFER_BUDGET_US);
            }
            other => panic!("expected Approved, got {other:?}"),
        }

        // Case 2: Poison wall spanning full corridor width [-2m..+2m] -> Instant RejectedFallbackOfflineSeed!
        let mut poison_proposal = CurtainPatchProposal::new(102, 9_001);
        poison_proposal.add_obstacles.push(
            NavObstacleAabb::new([-2 * m, 0, -5 * m], [2 * m, 3 * m, -4 * m]).unwrap(),
        );
        poison_proposal.critical_corridors.push(critical_corridor);
        poison_proposal.los_envelope.push(sightline.clone());

        let verdict_poison = verify_curtain_buffer_patch(&base_cache, &poison_proposal);
        assert!(
            matches!(
                verdict_poison,
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    fallback_seed_id: 9_001,
                    ..
                }
            ),
            "expected instant fallback rejection, got {verdict_poison:?}"
        );

        // Case 3: Small pillar leaving corridor passable, but breaking mandatory LOS sightline -> Rejected!
        let mut los_poison = CurtainPatchProposal::new(103, 9_002);
        los_poison.add_obstacles.push(
            NavObstacleAabb::new([-1_800_000, 0, -4_500_000], [-1_200_000, 2_500_000, -3_500_000])
                .unwrap(),
        );
        los_poison.critical_corridors.push(critical_corridor);
        los_poison.los_envelope.push(sightline);

        let verdict_los = verify_curtain_buffer_patch(&base_cache, &los_poison);
        assert!(
            matches!(
                verdict_los,
                CurtainPoisonCheckVerdict::RejectedFallbackOfflineSeed {
                    fallback_seed_id: 9_002,
                    ..
                }
            ),
            "expected LOS violation rejection, got {verdict_los:?}"
        );

        // Base cache must remain 100% unmutated across all poison checks!
        assert_eq!(base_cache.blake3_digest(), base_digest);

        // Deterministic step-counter check is identical across repeated invocations.
        let det_a = verify_curtain_buffer_patch_deterministic(&base_cache, &safe_proposal);
        let det_b = verify_curtain_buffer_patch_deterministic(&base_cache, &safe_proposal);
        assert_eq!(det_a, det_b);
    }

    #[test]
    fn overlapping_dynamic_obstacles_use_refcounts_and_elevation_steps_are_enforced() {
        let m = MICROMETERS_PER_METER;
        let cfg = NavGridConfig {
            min_cell_x: -4,
            max_cell_x: 4,
            min_cell_z: -4,
            max_cell_z: 4,
            ..NavGridConfig::default()
        };
        let mut cache = DynamicTileCache::new(cfg).expect("cache");
        let obs_a = NavObstacleAabb::new([0, 0, 0], [m, 2 * m, m]).unwrap();
        let obs_b = NavObstacleAabb::new([500_000, 0, 0], [1_500_000, 2 * m, m]).unwrap();

        let id_a = cache.add_dynamic_obstacle(obs_a).unwrap();
        let id_b = cache.add_dynamic_obstacle(obs_b).unwrap();
        let shared_cell = cache.world_to_cell(WorldPos::from_micrometers(750_000, 0, 250_000));
        assert!(!cache.is_walkable(shared_cell));

        // Removing only obs_a leaves shared overlap cell blocked by obs_b.
        cache.remove_dynamic_obstacle(id_a).unwrap();
        assert!(!cache.is_walkable(shared_cell));

        // Removing obs_b unblocks shared overlap cell cleanly.
        cache.remove_dynamic_obstacle(id_b).unwrap();
        assert!(cache.is_walkable(shared_cell));

        // 2.5D cliff exceeding max_step_height_um (0.4m) blocks direct path, while a 0.3m ramp allows it.
        let mut cliff_grid = NavTileGrid::new(cfg).unwrap();
        for cx in -4..=4 {
            cliff_grid.set_cell_elevation_um(NavCellCoord::new(cx, -2), 1_200_000);
        }
        let cliff_goal = cliff_grid.cell_to_world(NavCellCoord::new(0, -2));
        let q = NavCorridorQuery {
            start: cliff_grid.cell_to_world(NavCellCoord::new(0, 1)),
            goal: cliff_goal,
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
        };
        assert!(cliff_grid.find_path(&q).is_none());

        // Add intermediate ramp steps (0 -> 300mm -> 600mm -> 900mm) within 400mm max_step_height_um.
        cliff_grid.set_cell_elevation_um(NavCellCoord::new(0, 0), 300_000);
        cliff_grid.set_cell_elevation_um(NavCellCoord::new(0, -1), 600_000);
        cliff_grid.set_cell_elevation_um(NavCellCoord::new(0, -2), 900_000);
        let q_ramp = NavCorridorQuery {
            start: cliff_grid.cell_to_world(NavCellCoord::new(0, 1)),
            goal: cliff_grid.cell_to_world(NavCellCoord::new(0, -2)),
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
        };
        assert!(cliff_grid.find_path(&q_ramp).is_some());
    }

    #[test]
    fn crowd_steering_is_input_order_independent() {
        let m = MICROMETERS_PER_METER;
        let a1 = CrowdAgent {
            id: 10,
            position: WorldPos::from_micrometers(-2 * m, 0, 0),
            velocity_um_per_s: [1_500_000, 0],
            preferred_velocity_um_per_s: [1_500_000, 0],
            radius_um: 400_000,
            max_speed_um_per_s: 2_000_000,
        };
        let a2 = CrowdAgent {
            id: 20,
            position: WorldPos::from_micrometers(2 * m, 0, 200_000),
            velocity_um_per_s: [-1_500_000, 0],
            preferred_velocity_um_per_s: [-1_500_000, 0],
            radius_um: 400_000,
            max_speed_um_per_s: 2_000_000,
        };
        let a3 = CrowdAgent {
            id: 30,
            position: WorldPos::from_micrometers(0, 0, -2 * m),
            velocity_um_per_s: [0, 1_500_000],
            preferred_velocity_um_per_s: [0, 1_500_000],
            radius_um: 400_000,
            max_speed_um_per_s: 2_000_000,
        };

        let solver = CrowdSteeringSolver::default();
        let fwd = solver.compute_velocities(&[a1, a2, a3], 50);
        let rev = solver.compute_velocities(&[a3, a2, a1], 50);
        assert_eq!(fwd[0], rev[2]);
        assert_eq!(fwd[1], rev[1]);
        assert_eq!(fwd[2], rev[0]);
    }
}
