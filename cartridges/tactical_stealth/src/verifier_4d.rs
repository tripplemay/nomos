//! 4D Space-Time A* Offline Anti-Cheese Verifier.
//!
//! Searches discrete space-time states `(grid_x, grid_z, time_bucket)` across the synchronized
//! sentry patrol cycle (`1 m` grid, `0.5 s` time buckets) from `vanguard_scout` spawn `(0, 0)`
//! to the `relay_gatehouse` infiltration objective `(0, -18 m)`, proving:
//! 1. Mission 01 has a mathematically valid zero-detection stealth path (`solvable == true`), AND
//! 2. No trivial 0-stealth straight-line rush succeeds (`cheese_spawn_skip_detected == false`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use nomos_core::{Tick, WorldPos, MICROMETERS_PER_METER};
use serde::{Deserialize, Serialize};

use crate::vision::{
    build_m01_qinghe_sentries, extract_scene_occluders, is_point_in_sentry_vision,
    load_m01_resolved_scene, segment_intersects_aabb_xz, JinSentrySpec, OccluderAabb,
    MISSION_TICK_RATE_HZ,
};

/// Default time bucket width (`10` ticks = `0.5 s` at `20 Hz`).
pub const DEFAULT_TICKS_PER_BUCKET: u32 = MISSION_TICK_RATE_HZ / 2;

/// Actor horizontal collision clearance radius (`0.35 m` matching `operative_scout_v1` capsule).
const SCOUT_CLEARANCE_RADIUS_UM: i64 = 350_000;

/// Configuration for the 4D Space-Time A* stealth solvability verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceTimeVerifierConfig {
    pub min_x_m: i32,
    pub max_x_m: i32,
    pub min_z_m: i32,
    pub max_z_m: i32,
    pub elevation_um: i64,
    pub spawn_grid: (i32, i32),
    pub objective_grid: (i32, i32),
    /// Ticks per discrete time bucket (`10` = `0.5 s` at `20 Hz`).
    pub ticks_per_bucket: u32,
    /// Hard upper bound on search depth in time buckets.
    pub max_time_buckets: u32,
}

impl SpaceTimeVerifierConfig {
    /// Canonical Mission 01 (`m01_qinghe_relay`) verification bounds:
    /// `spawn (0, 0) -> relay_gatehouse infiltration threshold (0, -18 m)`.
    pub const fn m01_default() -> Self {
        Self {
            min_x_m: -12,
            max_x_m: 12,
            min_z_m: -20,
            max_z_m: 2,
            elevation_um: 0,
            spawn_grid: (0, 0),
            objective_grid: (0, -18),
            ticks_per_bucket: DEFAULT_TICKS_PER_BUCKET,
            max_time_buckets: 160,
        }
    }
}

/// Mathematical solvability and anti-cheese report emitted by the 4D Space-Time A* verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceTimeVerificationReport {
    pub solvable: bool,
    pub min_infiltration_ticks: u64,
    pub cheese_spawn_skip_detected: bool,
    /// Sequence of `(grid_x, grid_z, time_bucket)` waypoints from spawn to objective.
    pub path_waypoints: Vec<(i32, i32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenState {
    f_score: u32,
    g_bucket: u32,
    gx: i32,
    gz: i32,
}

impl Ord for OpenState {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; reverse order for smallest f_score, then smallest g_bucket,
        // then deterministic lexicographic (gx, gz) tie-break.
        other
            .f_score
            .cmp(&self.f_score)
            .then_with(|| other.g_bucket.cmp(&self.g_bucket))
            .then_with(|| other.gx.cmp(&self.gx))
            .then_with(|| other.gz.cmp(&self.gz))
    }
}

impl PartialOrd for OpenState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_u64(a, b)).saturating_mul(b)
}

/// Computes the combined patrol cycle period in discrete time buckets across all sentries.
fn compute_cycle_buckets(sentries: &[JinSentrySpec], ticks_per_bucket: u32) -> u32 {
    let tpb = u64::from(ticks_per_bucket.max(1));
    let mut period_ticks = 0u64;
    for sentry in sentries {
        let c = sentry.patrol.cycle_ticks();
        if c > 0 {
            period_ticks = if period_ticks == 0 {
                c
            } else {
                lcm_u64(period_ticks, c).min(4_800)
            };
        }
    }
    if period_ticks == 0 {
        1
    } else {
        u32::try_from(period_ticks.div_ceil(tpb).max(1)).unwrap_or(1)
    }
}

#[inline]
fn grid_to_world(gx: i32, gz: i32, elevation_um: i64) -> WorldPos {
    WorldPos::from_micrometers(
        i64::from(gx) * MICROMETERS_PER_METER,
        elevation_um,
        i64::from(gz) * MICROMETERS_PER_METER,
    )
}

/// Checks whether a discrete 1 m grid cell is walkable (clear of solid occluder interiors).
///
/// Uses actor clearance expansion (`0.35 m`) for general obstacles while permitting the exact
/// `objective_grid` threshold (e.g. `(0, -18)` flush on the south doorway of `relay_gatehouse`)
/// as long as it is not strictly inside any solid wall.
pub fn is_grid_cell_walkable(
    gx: i32,
    gz: i32,
    config: SpaceTimeVerifierConfig,
    occluders: &[OccluderAabb],
) -> bool {
    if gx < config.min_x_m || gx > config.max_x_m || gz < config.min_z_m || gz > config.max_z_m {
        return false;
    }
    let x_um = i64::from(gx) * MICROMETERS_PER_METER;
    let z_um = i64::from(gz) * MICROMETERS_PER_METER;
    let is_threshold = (gx, gz) == config.objective_grid || (gx, gz) == config.spawn_grid;

    for occ in occluders {
        if occ.min_um[1] > config.elevation_um || occ.max_um[1] <= config.elevation_um {
            continue;
        }
        if is_threshold {
            if occ.contains_xz_strict(x_um, z_um) {
                return false;
            }
        } else if occ.contains_xz_expanded_strict(x_um, z_um, SCOUT_CLEARANCE_RADIUS_UM) {
            return false;
        }
    }
    true
}

/// Checks whether stepping from `(ax, az)` to `(bx, bz)` passes through any solid ground obstacle.
fn is_step_unobstructed(
    ax: i32,
    az: i32,
    bx: i32,
    bz: i32,
    elevation_um: i64,
    occluders: &[OccluderAabb],
) -> bool {
    if ax == bx && az == bz {
        return true;
    }
    let start = grid_to_world(ax, az, elevation_um);
    let end = grid_to_world(bx, bz, elevation_um);
    for occ in occluders {
        if occ.min_um[1] > elevation_um || occ.max_um[1] <= elevation_um {
            continue;
        }
        if segment_intersects_aabb_xz(start, end, occ) {
            return false;
        }
    }
    true
}

/// Returns `true` iff ANY sentry sees `pos` at the start or midpoint of `time_bucket`.
fn is_position_spotted_in_bucket(
    pos: WorldPos,
    time_bucket: u32,
    ticks_per_bucket: u32,
    sentries: &[JinSentrySpec],
    occluders: &[OccluderAabb],
) -> bool {
    let t_start = u64::from(time_bucket) * u64::from(ticks_per_bucket);
    let t_mid = t_start + u64::from(ticks_per_bucket / 2);

    for check_tick in [Tick(t_start), Tick(t_mid)] {
        for sentry in sentries {
            let (s_pos, s_yaw) = sentry.pose_at_tick(check_tick);
            if is_point_in_sentry_vision(s_pos, s_yaw, sentry.vision, pos, occluders) {
                return true;
            }
        }
    }
    false
}

/// Tests whether a naive 0-stealth straight-line rush (walk 1 m/bucket OR sprint 2 m/bucket)
/// from `spawn_grid` straight to `objective_grid` succeeds without waiting or getting spotted.
fn detect_straight_line_cheese(
    sentries: &[JinSentrySpec],
    occluders: &[OccluderAabb],
    config: SpaceTimeVerifierConfig,
) -> bool {
    let (sx, sz) = config.spawn_grid;
    let (gx, gz) = config.objective_grid;
    let steps = (gx - sx).abs().max((gz - sz).abs());
    if steps == 0 {
        return !is_position_spotted_in_bucket(
            grid_to_world(sx, sz, config.elevation_um),
            0,
            config.ticks_per_bucket,
            sentries,
            occluders,
        );
    }

    // Build discrete straight-line cells from spawn to objective.
    let mut line_cells = Vec::with_capacity((steps as usize) + 1);
    for k in 0..=steps {
        let cx = sx + ((gx - sx) * k) / steps;
        let cz = sz + ((gz - sz) * k) / steps;
        line_cells.push((cx, cz));
    }

    // Check both standard walk pace (1 cell/bucket) and sprint rush pace (2 cells/bucket).
    for cells_per_bucket in [1usize, 2usize] {
        let mut cheese_succeeded = true;
        for (idx, &(cx, cz)) in line_cells.iter().enumerate() {
            if !is_grid_cell_walkable(cx, cz, config, occluders) {
                cheese_succeeded = false;
                break;
            }
            if idx > 0 {
                let (px, pz) = line_cells[idx - 1];
                if !is_step_unobstructed(px, pz, cx, cz, config.elevation_um, occluders) {
                    cheese_succeeded = false;
                    break;
                }
            }
            let bucket = (idx / cells_per_bucket) as u32;
            let pos = grid_to_world(cx, cz, config.elevation_um);
            if is_position_spotted_in_bucket(
                pos,
                bucket,
                config.ticks_per_bucket,
                sentries,
                occluders,
            ) {
                cheese_succeeded = false;
                break;
            }
        }
        if cheese_succeeded {
            return true;
        }
    }

    false
}

#[inline]
fn manhattan_heuristic(gx: i32, gz: i32, goal_x: i32, goal_z: i32) -> u32 {
    gx.abs_diff(goal_x) + gz.abs_diff(goal_z)
}

/// Runs the deterministic 4D Space-Time A* verifier over `(grid_x, grid_z, time_bucket)`.
///
/// Guarantees optimal minimum-time stealth path discovery when solvable, and guaranteed finite
/// termination (`solvable: false`) when blocked by impassable obstacles or inescapable vision cones.
pub fn verify_space_time_stealth(
    sentries: &[JinSentrySpec],
    occluders: &[OccluderAabb],
    config: SpaceTimeVerifierConfig,
) -> SpaceTimeVerificationReport {
    let ticks_per_bucket = config.ticks_per_bucket.max(1);
    let cheese_spawn_skip_detected = detect_straight_line_cheese(sentries, occluders, config);

    let (sx, sz) = config.spawn_grid;
    let (goal_x, goal_z) = config.objective_grid;

    if !is_grid_cell_walkable(sx, sz, config, occluders)
        || !is_grid_cell_walkable(goal_x, goal_z, config, occluders)
    {
        return SpaceTimeVerificationReport {
            solvable: false,
            min_infiltration_ticks: 0,
            cheese_spawn_skip_detected,
            path_waypoints: Vec::new(),
        };
    }

    // Precompute walkable grid + cyclic visibility table for O(1) deterministic state checks.
    let width = usize::try_from(config.max_x_m - config.min_x_m + 1).unwrap_or(0);
    let height = usize::try_from(config.max_z_m - config.min_z_m + 1).unwrap_or(0);
    let cycle_buckets = compute_cycle_buckets(sentries, ticks_per_bucket);
    let cycle_len = cycle_buckets as usize;

    let mut walkable = vec![false; width * height];
    for gx in config.min_x_m..=config.max_x_m {
        for gz in config.min_z_m..=config.max_z_m {
            let idx = ((gx - config.min_x_m) as usize) * height + ((gz - config.min_z_m) as usize);
            walkable[idx] = is_grid_cell_walkable(gx, gz, config, occluders);
        }
    }

    // Lazy visibility cache: 0 = unknown, 1 = safe, 2 = spotted.
    let mut vis_cache = vec![0u8; width * height * cycle_len];
    let mut is_safe_cell = |gx: i32, gz: i32, t_bucket: u32| -> bool {
        if gx < config.min_x_m || gx > config.max_x_m || gz < config.min_z_m || gz > config.max_z_m
        {
            return false;
        }
        let cell_idx =
            ((gx - config.min_x_m) as usize) * height + ((gz - config.min_z_m) as usize);
        if !walkable[cell_idx] {
            return false;
        }
        let t_mod = (t_bucket % cycle_buckets) as usize;
        let cache_idx = cell_idx * cycle_len + t_mod;
        match vis_cache[cache_idx] {
            1 => true,
            2 => false,
            _ => {
                let pos = grid_to_world(gx, gz, config.elevation_um);
                let spotted = is_position_spotted_in_bucket(
                    pos,
                    t_mod as u32,
                    ticks_per_bucket,
                    sentries,
                    occluders,
                );
                vis_cache[cache_idx] = if spotted { 2 } else { 1 };
                !spotted
            }
        }
    };

    if !is_safe_cell(sx, sz, 0) {
        return SpaceTimeVerificationReport {
            solvable: false,
            min_infiltration_ticks: 0,
            cheese_spawn_skip_detected,
            path_waypoints: Vec::new(),
        };
    }

    // A* search with modular-cycle pruning: reaching (gx, gz) at identical patrol phase with
    // strictly higher time cost can never lead to a better stealth path.
    let mut best_g_by_phase: BTreeMap<(i32, i32, u32), u32> = BTreeMap::new();
    let mut came_from: BTreeMap<(i32, i32, u32), (i32, i32, u32)> = BTreeMap::new();
    let mut open = BinaryHeap::new();

    best_g_by_phase.insert((sx, sz, 0), 0);
    open.push(OpenState {
        f_score: manhattan_heuristic(sx, sz, goal_x, goal_z),
        g_bucket: 0,
        gx: sx,
        gz: sz,
    });

    // 5 deterministic transitions: North (-Z), West (-X), East (+X), South (+Z), Wait in cover.
    const MOVES: [(i32, i32); 5] = [(0, -1), (-1, 0), (1, 0), (0, 1), (0, 0)];

    let mut goal_reached: Option<(i32, i32, u32)> = None;

    while let Some(cur) = open.pop() {
        let phase = cur.g_bucket % cycle_buckets;
        if let Some(&recorded_g) = best_g_by_phase.get(&(cur.gx, cur.gz, phase)) {
            if cur.g_bucket > recorded_g {
                continue;
            }
        }

        if cur.gx == goal_x && cur.gz == goal_z {
            goal_reached = Some((cur.gx, cur.gz, cur.g_bucket));
            break;
        }

        if cur.g_bucket >= config.max_time_buckets {
            continue;
        }

        let next_t = cur.g_bucket + 1;
        let next_phase = next_t % cycle_buckets;

        for (dx, dz) in MOVES {
            let nx = cur.gx + dx;
            let nz = cur.gz + dz;

            if !is_safe_cell(nx, nz, next_t) {
                continue;
            }
            if !is_step_unobstructed(cur.gx, cur.gz, nx, nz, config.elevation_um, occluders) {
                continue;
            }

            // Also verify midpoint during movement step is not crossing straight through a cone.
            if dx != 0 || dz != 0 {
                let mid_pos = WorldPos::from_micrometers(
                    ((i64::from(cur.gx) + i64::from(nx)) * MICROMETERS_PER_METER) / 2,
                    config.elevation_um,
                    ((i64::from(cur.gz) + i64::from(nz)) * MICROMETERS_PER_METER) / 2,
                );
                if is_position_spotted_in_bucket(
                    mid_pos,
                    cur.g_bucket % cycle_buckets,
                    ticks_per_bucket,
                    sentries,
                    occluders,
                ) {
                    continue;
                }
            }

            let phase_key = (nx, nz, next_phase);
            if best_g_by_phase
                .get(&phase_key)
                .is_some_and(|&prev_g| prev_g <= next_t)
            {
                continue;
            }

            best_g_by_phase.insert(phase_key, next_t);
            came_from.insert((nx, nz, next_t), (cur.gx, cur.gz, cur.g_bucket));
            let h = manhattan_heuristic(nx, nz, goal_x, goal_z);
            open.push(OpenState {
                f_score: next_t + h,
                g_bucket: next_t,
                gx: nx,
                gz: nz,
            });
        }
    }

    if let Some(goal_state) = goal_reached {
        let mut waypoints = Vec::new();
        let mut cursor = goal_state;
        waypoints.push(cursor);
        while let Some(&prev) = came_from.get(&cursor) {
            waypoints.push(prev);
            cursor = prev;
        }
        waypoints.reverse();

        SpaceTimeVerificationReport {
            solvable: true,
            min_infiltration_ticks: u64::from(goal_state.2) * u64::from(ticks_per_bucket),
            cheese_spawn_skip_detected,
            path_waypoints: waypoints,
        }
    } else {
        SpaceTimeVerificationReport {
            solvable: false,
            min_infiltration_ticks: 0,
            cheese_spawn_skip_detected,
            path_waypoints: Vec::new(),
        }
    }
}

/// Runs the canonical 4D Space-Time A* verification directly on Mission 01 (`m01_qinghe_relay`).
pub fn verify_m01_qinghe_stealth() -> SpaceTimeVerificationReport {
    let lockfile = load_m01_resolved_scene();
    let occluders = extract_scene_occluders(&lockfile);
    let sentries = build_m01_qinghe_sentries(&lockfile);
    verify_space_time_stealth(&sentries, &occluders, SpaceTimeVerifierConfig::m01_default())
}

#[cfg(test)]
mod tests {
    use nomos_world_ir::PI_MICRO_RAD;

    use super::*;
    use crate::vision::{PatrolRoute, PatrolWaypoint};
    use crate::SentryVisionInterlock;

    #[test]
    fn space_time_astar_proves_m01_solvable_and_no_straight_line_cheese() {
        let report = verify_m01_qinghe_stealth();

        assert!(
            report.solvable,
            "Mission 01 must have a legitimate 4D stealth solution"
        );
        assert!(
            !report.cheese_spawn_skip_detected,
            "Mission 01 must NOT allow a trivial 0-stealth straight-line rush"
        );
        assert_eq!(report.path_waypoints.first(), Some(&(0, 0, 0)));
        let last = *report.path_waypoints.last().expect("non-empty path");
        assert_eq!((last.0, last.1), (0, -18));

        // Flanking around cover must take strictly more ticks than the 18-step straight line (180 ticks).
        assert!(
            report.min_infiltration_ticks > 18 * u64::from(DEFAULT_TICKS_PER_BUCKET),
            "expected flanking/timing delay > 180 ticks, got {}",
            report.min_infiltration_ticks
        );

        // Verify every waypoint on the discovered path is genuinely undetected & unobstructed!
        let lockfile = load_m01_resolved_scene();
        let occluders = extract_scene_occluders(&lockfile);
        let sentries = build_m01_qinghe_sentries(&lockfile);
        let cfg = SpaceTimeVerifierConfig::m01_default();

        for &(gx, gz, bucket) in &report.path_waypoints {
            assert!(is_grid_cell_walkable(gx, gz, cfg, &occluders));
            let pos = grid_to_world(gx, gz, cfg.elevation_um);
            assert!(
                !is_position_spotted_in_bucket(pos, bucket, cfg.ticks_per_bucket, &sentries, &occluders),
                "waypoint ({gx}, {gz}, t={bucket}) was unexpectedly spotted!"
            );
        }
    }

    #[test]
    fn space_time_astar_detects_unsolvable_when_all_seeing_turret_blocks_gate() {
        let lockfile = load_m01_resolved_scene();
        let occluders = extract_scene_occluders(&lockfile);
        let mut sentries = build_m01_qinghe_sentries(&lockfile);

        // Place an invincible 360-degree all-seeing turret right at the gatehouse entrance (0, -18m).
        let turret_pos = WorldPos::from_meters_i64(0, 0, -18).unwrap();
        sentries.push(JinSentrySpec {
            id: "invincible_gate_turret".to_owned(),
            initial_pos: turret_pos,
            initial_yaw_micro_rad: 0,
            vision: SentryVisionInterlock {
                sight_range_um: 10 * MICROMETERS_PER_METER,
                half_fov_micro_rad: PI_MICRO_RAD as i32, // 360-degree omnidirectional
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![PatrolWaypoint {
                    position: turret_pos,
                    dwell_yaw_micro_rad: 0,
                    dwell_ticks: 160,
                    travel_ticks_to_next: 0,
                }],
            },
        });

        let report =
            verify_space_time_stealth(&sentries, &occluders, SpaceTimeVerifierConfig::m01_default());
        assert!(
            !report.solvable,
            "an all-seeing 360° turret on the gatehouse objective MUST make stealth unsolvable!"
        );
        assert!(report.path_waypoints.is_empty());
        assert_eq!(report.min_infiltration_ticks, 0);
        assert!(!report.cheese_spawn_skip_detected);
    }

    #[test]
    fn space_time_astar_flags_straight_line_cheese_when_courtyard_is_unguarded() {
        let lockfile = load_m01_resolved_scene();
        let occluders = extract_scene_occluders(&lockfile);
        let report =
            verify_space_time_stealth(&[], &occluders, SpaceTimeVerifierConfig::m01_default());
        assert!(report.solvable);
        assert!(
            report.cheese_spawn_skip_detected,
            "unguarded straight-line rush from (0,0) to (0,-18) must be flagged as cheese!"
        );
        assert_eq!(
            report.min_infiltration_ticks,
            18 * u64::from(DEFAULT_TICKS_PER_BUCKET)
        );
    }
}
