//! Deterministic integer-cost 8-connected A* pathfinder with strict `(f_cost, g_cost, tile_x, tile_z)` tie-breaking.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use nomos_core::WorldPos;

use crate::grid::{DynamicTileCache, NavCellCoord};
use crate::NavCorridorQuery;

/// Fixed-point cardinal step cost (`1.000`).
const CARDINAL_COST: u64 = 1_000;

/// Fixed-point diagonal step cost (`1.414`, strictly admissible `<= 1000 * sqrt(2)`).
const DIAGONAL_COST: u64 = 1_414;

/// Default maximum A* node expansions before deterministically terminating.
pub const DEFAULT_MAX_EXPANDED_NODES: usize = 65_536;

/// Deterministic pathfinding outcome paired with exact expansion telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AStarSearchResult {
    pub waypoints: Option<Vec<WorldPos>>,
    pub expanded_nodes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenNode {
    f_cost: u64,
    g_cost: u64,
    tile_x: i32,
    tile_z: i32,
}

impl Ord for OpenNode {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (self.f_cost, self.g_cost, self.tile_x, self.tile_z).cmp(&(
            other.f_cost,
            other.g_cost,
            other.tile_x,
            other.tile_z,
        ))
    }
}

impl PartialOrd for OpenNode {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Admissible and consistent pure-integer octile heuristic on the XZ grid.
#[inline]
fn octile_heuristic(a: NavCellCoord, b: NavCellCoord) -> u64 {
    let dx = (i64::from(a.x) - i64::from(b.x)).unsigned_abs();
    let dz = (i64::from(a.z) - i64::from(b.z)).unsigned_abs();
    let min_d = dx.min(dz);
    let max_d = dx.max(dz);
    max_d
        .saturating_mul(CARDINAL_COST)
        .saturating_add(min_d.saturating_mul(DIAGONAL_COST - CARDINAL_COST))
}

/// Executes deterministic A* pathfinding on a [`DynamicTileCache`], returning waypoints on success.
pub fn find_path(cache: &DynamicTileCache, query: &NavCorridorQuery) -> Option<Vec<WorldPos>> {
    find_path_with_stats(cache, query, DEFAULT_MAX_EXPANDED_NODES).waypoints
}

/// Executes deterministic A* pathfinding with a node-expansion budget and exact node count.
pub fn find_path_with_stats(
    cache: &DynamicTileCache,
    query: &NavCorridorQuery,
    max_expanded_nodes: usize,
) -> AStarSearchResult {
    if query.agent_radius_um < 0 {
        return AStarSearchResult {
            waypoints: None,
            expanded_nodes: 0,
        };
    }

    let start = cache.world_to_cell(query.start);
    let goal = cache.world_to_cell(query.goal);

    if !cache.is_walkable_for_radius(start, query.agent_radius_um)
        || !cache.is_walkable_for_radius(goal, query.agent_radius_um)
    {
        return AStarSearchResult {
            waypoints: None,
            expanded_nodes: 0,
        };
    }

    if start == goal {
        let mut pts = Vec::with_capacity(2);
        pts.push(query.start);
        if query.goal != query.start {
            pts.push(query.goal);
        }
        return AStarSearchResult {
            waypoints: Some(pts),
            expanded_nodes: 1,
        };
    }

    const NEIGHBORS: [(i32, i32, u64); 8] = [
        (0, -1, CARDINAL_COST),
        (1, 0, CARDINAL_COST),
        (0, 1, CARDINAL_COST),
        (-1, 0, CARDINAL_COST),
        (1, -1, DIAGONAL_COST),
        (1, 1, DIAGONAL_COST),
        (-1, 1, DIAGONAL_COST),
        (-1, -1, DIAGONAL_COST),
    ];

    let max_step_um = cache.config().max_step_height_um;
    let mut open: BinaryHeap<Reverse<OpenNode>> = BinaryHeap::new();
    let mut g_scores: BTreeMap<NavCellCoord, u64> = BTreeMap::new();
    let mut came_from: BTreeMap<NavCellCoord, NavCellCoord> = BTreeMap::new();

    g_scores.insert(start, 0);
    open.push(Reverse(OpenNode {
        f_cost: octile_heuristic(start, goal),
        g_cost: 0,
        tile_x: start.x,
        tile_z: start.z,
    }));

    let mut expanded_nodes = 0_usize;

    while let Some(Reverse(current)) = open.pop() {
        let cur_cell = NavCellCoord::new(current.tile_x, current.tile_z);
        let best_g = g_scores.get(&cur_cell).copied().unwrap_or(u64::MAX);
        if current.g_cost > best_g {
            continue;
        }
        expanded_nodes += 1;

        if cur_cell == goal {
            let waypoints = reconstruct_waypoints(cache, query, start, goal, &came_from);
            return AStarSearchResult {
                waypoints: Some(waypoints),
                expanded_nodes,
            };
        }

        if expanded_nodes >= max_expanded_nodes {
            break;
        }

        let cur_elev = cache.cell_elevation_um(cur_cell);

        for (dx, dz, step_cost) in NEIGHBORS {
            let Some(nx) = cur_cell.x.checked_add(dx) else {
                continue;
            };
            let Some(nz) = cur_cell.z.checked_add(dz) else {
                continue;
            };
            let next_cell = NavCellCoord::new(nx, nz);
            if !cache.is_walkable_for_radius(next_cell, query.agent_radius_um) {
                continue;
            }
            let next_elev = cache.cell_elevation_um(next_cell);
            if (next_elev - cur_elev).unsigned_abs() > (max_step_um as u64) {
                continue;
            }

            // Prevent diagonal corner-cutting across blocked adjacent cardinal cells.
            if dx != 0 && dz != 0 {
                let adj_x = NavCellCoord::new(nx, cur_cell.z);
                let adj_z = NavCellCoord::new(cur_cell.x, nz);
                if !cache.is_walkable_for_radius(adj_x, query.agent_radius_um)
                    || !cache.is_walkable_for_radius(adj_z, query.agent_radius_um)
                {
                    continue;
                }
                let ex = cache.cell_elevation_um(adj_x);
                let ez = cache.cell_elevation_um(adj_z);
                if (ex - cur_elev).unsigned_abs() > (max_step_um as u64)
                    || (ez - cur_elev).unsigned_abs() > (max_step_um as u64)
                {
                    continue;
                }
            }

            let tentative_g = current.g_cost.saturating_add(step_cost);
            let prev_g = g_scores.get(&next_cell).copied().unwrap_or(u64::MAX);
            if tentative_g < prev_g {
                g_scores.insert(next_cell, tentative_g);
                came_from.insert(next_cell, cur_cell);
                let f_cost = tentative_g.saturating_add(octile_heuristic(next_cell, goal));
                open.push(Reverse(OpenNode {
                    f_cost,
                    g_cost: tentative_g,
                    tile_x: next_cell.x,
                    tile_z: next_cell.z,
                }));
            }
        }
    }

    AStarSearchResult {
        waypoints: None,
        expanded_nodes,
    }
}

fn reconstruct_waypoints(
    cache: &DynamicTileCache,
    query: &NavCorridorQuery,
    start: NavCellCoord,
    goal: NavCellCoord,
    came_from: &BTreeMap<NavCellCoord, NavCellCoord>,
) -> Vec<WorldPos> {
    let mut cell_path = Vec::new();
    let mut cursor = goal;
    cell_path.push(cursor);
    while cursor != start {
        if let Some(&prev) = came_from.get(&cursor) {
            cursor = prev;
            cell_path.push(cursor);
        } else {
            break;
        }
    }
    cell_path.reverse();

    // Prune strictly collinear interior grid cells while preserving every turn and elevation change.
    let mut simplified = Vec::with_capacity(cell_path.len());
    for (idx, &cell) in cell_path.iter().enumerate() {
        if idx == 0 || idx + 1 == cell_path.len() {
            simplified.push(cell);
            continue;
        }
        let prev = cell_path[idx - 1];
        let next = cell_path[idx + 1];
        let dx1 = cell.x - prev.x;
        let dz1 = cell.z - prev.z;
        let dx2 = next.x - cell.x;
        let dz2 = next.z - cell.z;
        let same_dir = dx1 == dx2 && dz1 == dz2;
        let same_elev = cache.cell_elevation_um(prev) == cache.cell_elevation_um(cell)
            && cache.cell_elevation_um(cell) == cache.cell_elevation_um(next);
        if !(same_dir && same_elev) {
            simplified.push(cell);
        }
    }

    let mut waypoints = Vec::with_capacity(simplified.len());
    for (idx, cell) in simplified.into_iter().enumerate() {
        if idx == 0 {
            waypoints.push(query.start);
        } else {
            waypoints.push(cache.cell_to_world(cell));
        }
    }
    if let Some(last) = waypoints.last_mut() {
        *last = query.goal;
    }
    waypoints
}
