//! 2.5D deterministic voxel/tile walkable grid & Copy-on-Write (`DynamicTileCache`) storage.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::I64Vec3;
use nomos_core::{math::DetMath, WorldPos};
use nomos_world_ir::{
    rotate_xz_um_by_yaw, PrefabColliderSpec, ResolvedEntityRecord, ResolvedSceneLockfile,
};
use serde::{Deserialize, Serialize};

use crate::{astar, NavCorridorQuery, NavError};

/// Default walkable cell resolution (`500,000 μm = 0.5 m`).
pub const DEFAULT_CELL_SIZE_UM: i64 = 500_000;

/// Default agent capsule radius (`350,000 μm = 0.35 m`).
pub const DEFAULT_AGENT_RADIUS_UM: i64 = 350_000;

/// Default agent standing height (`1,800,000 μm = 1.8 m`).
pub const DEFAULT_AGENT_HEIGHT_UM: i64 = 1_800_000;

/// Default maximum climbable vertical step height (`400,000 μm = 0.4 m`).
pub const DEFAULT_MAX_STEP_HEIGHT_UM: i64 = 400_000;

/// Number of cells along each XZ axis of a single Copy-on-Write tile (`16 × 16 = 256` cells).
pub const TILE_SIDE_CELLS: i32 = 16;

const TILE_CELL_COUNT: usize = (TILE_SIDE_CELLS as usize) * (TILE_SIDE_CELLS as usize);

/// Configuration governing deterministic 2.5D tile-grid baking and bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavGridConfig {
    /// Edge length of a single walkable XZ cell in micrometers (`> 0`, e.g. `500_000` = 0.5 m).
    pub cell_size_um: i64,
    /// Horizontal obstacle inflation radius in micrometers (`>= 0`).
    pub agent_radius_um: i64,
    /// Vertical agent clearance height in micrometers (`> 0`).
    pub agent_height_um: i64,
    /// Maximum traversable elevation difference between adjacent cells in micrometers (`>= 0`).
    pub max_step_height_um: i64,
    /// Baseline walkable floor elevation in micrometers.
    pub floor_elevation_um: i64,
    /// Minimum inclusive X cell index of the navigable domain.
    pub min_cell_x: i32,
    /// Maximum inclusive X cell index of the navigable domain.
    pub max_cell_x: i32,
    /// Minimum inclusive Z cell index of the navigable domain.
    pub min_cell_z: i32,
    /// Maximum inclusive Z cell index of the navigable domain.
    pub max_cell_z: i32,
}

impl Default for NavGridConfig {
    fn default() -> Self {
        Self {
            cell_size_um: DEFAULT_CELL_SIZE_UM,
            agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
            agent_height_um: DEFAULT_AGENT_HEIGHT_UM,
            max_step_height_um: DEFAULT_MAX_STEP_HEIGHT_UM,
            floor_elevation_um: 0,
            min_cell_x: -64,
            max_cell_x: 64,
            min_cell_z: -64,
            max_cell_z: 64,
        }
    }
}

impl NavGridConfig {
    /// Validates grid invariants before baking or pathfinding.
    pub fn validate(&self) -> Result<(), NavError> {
        if self.cell_size_um <= 0 {
            return Err(NavError::InvalidConfig(format!(
                "cell_size_um must be positive, got {}",
                self.cell_size_um
            )));
        }
        if self.agent_radius_um < 0 {
            return Err(NavError::InvalidConfig(format!(
                "agent_radius_um must be non-negative, got {}",
                self.agent_radius_um
            )));
        }
        if self.agent_height_um <= 0 {
            return Err(NavError::InvalidConfig(format!(
                "agent_height_um must be positive, got {}",
                self.agent_height_um
            )));
        }
        if self.max_step_height_um < 0 {
            return Err(NavError::InvalidConfig(format!(
                "max_step_height_um must be non-negative, got {}",
                self.max_step_height_um
            )));
        }
        if self.min_cell_x > self.max_cell_x || self.min_cell_z > self.max_cell_z {
            return Err(NavError::InvalidConfig(format!(
                "invalid cell bounds x:[{}..={}], z:[{}..={}]",
                self.min_cell_x, self.max_cell_x, self.min_cell_z, self.max_cell_z
            )));
        }
        Ok(())
    }

    /// Computes tight navigable bounds around a [`ResolvedSceneLockfile`] with `padding_um` margin.
    pub fn with_bounds_from_lockfile(
        mut self,
        lockfile: &ResolvedSceneLockfile,
        padding_um: i64,
    ) -> Result<Self, NavError> {
        if self.cell_size_um <= 0 {
            return Err(NavError::InvalidConfig(format!(
                "cell_size_um must be positive, got {}",
                self.cell_size_um
            )));
        }
        if lockfile.entities.is_empty() {
            return Ok(self);
        }
        let mut min_x = i64::MAX;
        let mut max_x = i64::MIN;
        let mut min_z = i64::MAX;
        let mut max_z = i64::MIN;

        for rec in &lockfile.entities {
            if let Some(aabb) = NavObstacleAabb::from_resolved_record(rec) {
                min_x = min_x.min(aabb.min_um[0]);
                max_x = max_x.max(aabb.max_um[0]);
                min_z = min_z.min(aabb.min_um[2]);
                max_z = max_z.max(aabb.max_um[2]);
            } else {
                min_x = min_x.min(rec.world_pos.0.x);
                max_x = max_x.max(rec.world_pos.0.x);
                min_z = min_z.min(rec.world_pos.0.z);
                max_z = max_z.max(rec.world_pos.0.z);
            }
        }

        let pad = padding_um.max(0);
        let min_cx = min_x.saturating_sub(pad).div_euclid(self.cell_size_um);
        let max_cx = max_x.saturating_add(pad).div_euclid(self.cell_size_um);
        let min_cz = min_z.saturating_sub(pad).div_euclid(self.cell_size_um);
        let max_cz = max_z.saturating_add(pad).div_euclid(self.cell_size_um);

        self.min_cell_x = i32::try_from(min_cx)
            .map_err(|_| NavError::InvalidConfig("min_cell_x overflows i32".to_owned()))?;
        self.max_cell_x = i32::try_from(max_cx)
            .map_err(|_| NavError::InvalidConfig("max_cell_x overflows i32".to_owned()))?;
        self.min_cell_z = i32::try_from(min_cz)
            .map_err(|_| NavError::InvalidConfig("min_cell_z overflows i32".to_owned()))?;
        self.max_cell_z = i32::try_from(max_cz)
            .map_err(|_| NavError::InvalidConfig("max_cell_z overflows i32".to_owned()))?;
        self.validate()?;
        Ok(self)
    }
}

/// Stable monotonic handle for a dynamic obstacle inserted into [`DynamicTileCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NavObstacleId(pub u64);

/// World-space axis-aligned obstacle volume in signed micrometers (`1 unit = 1 μm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavObstacleAabb {
    pub min_um: [i64; 3],
    pub max_um: [i64; 3],
}

impl NavObstacleAabb {
    /// Constructs a validated world-space AABB (`min_um[i] <= max_um[i]`).
    pub fn new(min_um: [i64; 3], max_um: [i64; 3]) -> Result<Self, NavError> {
        for axis in 0..3 {
            if min_um[axis] > max_um[axis] {
                return Err(NavError::InvalidObstacleBounds(format!(
                    "axis {axis}: min_um ({}) > max_um ({})",
                    min_um[axis], max_um[axis]
                )));
            }
        }
        Ok(Self { min_um, max_um })
    }

    /// Constructs a validated world-space AABB from center [`WorldPos`] and non-negative half extents.
    pub fn from_center_half_extents(
        center: WorldPos,
        half_extents_um: [i64; 3],
    ) -> Result<Self, NavError> {
        for (axis, &h) in half_extents_um.iter().enumerate() {
            if h < 0 {
                return Err(NavError::InvalidObstacleBounds(format!(
                    "axis {axis}: negative half_extent {h}"
                )));
            }
        }
        Ok(Self {
            min_um: [
                center.0.x.saturating_sub(half_extents_um[0]),
                center.0.y.saturating_sub(half_extents_um[1]),
                center.0.z.saturating_sub(half_extents_um[2]),
            ],
            max_um: [
                center.0.x.saturating_add(half_extents_um[0]),
                center.0.y.saturating_add(half_extents_um[1]),
                center.0.z.saturating_add(half_extents_um[2]),
            ],
        })
    }

    /// Derives a yaw-rotated world-space AABB from a [`ResolvedEntityRecord`].
    ///
    /// Returns `None` if the entity's local bounds are zero-volume.
    pub fn from_resolved_record(rec: &ResolvedEntityRecord) -> Option<Self> {
        if rec.bounds_um.is_zero_volume() {
            return None;
        }
        let [min_x_l, min_y_l, min_z_l] = rec.bounds_um.min_um;
        let [max_x_l, max_y_l, max_z_l] = rec.bounds_um.max_um;
        let corners = [
            [min_x_l, 0, min_z_l],
            [min_x_l, 0, max_z_l],
            [max_x_l, 0, min_z_l],
            [max_x_l, 0, max_z_l],
        ];
        let wx = i128::from(rec.world_pos.0.x);
        let wy = i128::from(rec.world_pos.0.y);
        let wz = i128::from(rec.world_pos.0.z);

        let mut min_x = i128::MAX;
        let mut max_x = i128::MIN;
        let mut min_z = i128::MAX;
        let mut max_z = i128::MIN;

        for corner in corners {
            let rot = rotate_xz_um_by_yaw(corner, rec.yaw_micro_rad);
            let px = wx + i128::from(rot[0]);
            let pz = wz + i128::from(rot[2]);
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_z = min_z.min(pz);
            max_z = max_z.max(pz);
        }

        let clamp_i64 = |v: i128| -> i64 { v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64 };
        Some(Self {
            min_um: [
                clamp_i64(min_x),
                clamp_i64(wy + i128::from(min_y_l)),
                clamp_i64(min_z),
            ],
            max_um: [
                clamp_i64(max_x),
                clamp_i64(wy + i128::from(max_y_l)),
                clamp_i64(max_z),
            ],
        })
    }

    /// Returns `true` iff this obstacle vertically intrudes into the agent's walkable headroom
    /// `(floor_elevation_um + max_step_height_um, floor_elevation_um + agent_height_um)`.
    #[inline]
    pub const fn blocks_walkable_layer(
        &self,
        floor_elevation_um: i64,
        max_step_height_um: i64,
        agent_height_um: i64,
    ) -> bool {
        let step_ceiling = floor_elevation_um.saturating_add(max_step_height_um);
        let head_ceiling = floor_elevation_um.saturating_add(agent_height_um);
        self.max_um[1] > step_ceiling && self.min_um[1] < head_ceiling
    }

    /// Returns a copy inflated horizontally along X and Z by `radius_um`.
    #[inline]
    pub const fn inflate_xz(&self, radius_um: i64) -> Self {
        let r = if radius_um < 0 { 0 } else { radius_um };
        Self {
            min_um: [
                self.min_um[0].saturating_sub(r),
                self.min_um[1],
                self.min_um[2].saturating_sub(r),
            ],
            max_um: [
                self.max_um[0].saturating_add(r),
                self.max_um[1],
                self.max_um[2].saturating_add(r),
            ],
        }
    }

    /// Exact deterministic 3D slab test checking whether line segment `[from, to]` intersects this AABB.
    ///
    /// Computes all displacements relative to `from` in `i128` micrometers before scaling to `f64`
    /// meters, preserving precision across arbitrary LWC coordinates with zero raw trig.
    pub fn intersects_segment(&self, from: WorldPos, to: WorldPos) -> bool {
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
                    return false;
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
                    return false;
                }
            }
        }
        true
    }
}

/// Discrete 2.5D navigation cell coordinate on the XZ plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NavCellCoord {
    pub x: i32,
    pub z: i32,
}

impl NavCellCoord {
    #[inline]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    /// Maps this cell coordinate to its owning [`TileKey`] and tile-local `(lx, lz)` indices.
    #[inline]
    pub const fn to_tile_and_local(self) -> (TileKey, usize, usize) {
        let tx = self.x.div_euclid(TILE_SIDE_CELLS);
        let tz = self.z.div_euclid(TILE_SIDE_CELLS);
        let lx = self.x.rem_euclid(TILE_SIDE_CELLS) as usize;
        let lz = self.z.rem_euclid(TILE_SIDE_CELLS) as usize;
        (TileKey { tx, tz }, lx, lz)
    }
}

/// Spatial tile partition key (`16 × 16` cells per tile) for Copy-on-Write updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TileKey {
    pub tx: i32,
    pub tz: i32,
}

/// Copy-on-Write 2.5D tile storing static obstacle bits, dynamic refcounts, and cell elevations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NavTile {
    pub key: TileKey,
    static_blocked: [u16; TILE_SIDE_CELLS as usize],
    dynamic_refcounts: [u16; TILE_CELL_COUNT],
    elevations_um: [i64; TILE_CELL_COUNT],
    pub revision: u64,
}

impl NavTile {
    /// Creates an all-walkable tile initialized to `floor_elevation_um`.
    pub fn new_walkable(key: TileKey, floor_elevation_um: i64) -> Self {
        Self {
            key,
            static_blocked: [0u16; TILE_SIDE_CELLS as usize],
            dynamic_refcounts: [0u16; TILE_CELL_COUNT],
            elevations_um: [floor_elevation_um; TILE_CELL_COUNT],
            revision: 0,
        }
    }

    #[inline]
    const fn local_index(lx: usize, lz: usize) -> usize {
        lz * (TILE_SIDE_CELLS as usize) + lx
    }

    /// Returns `true` iff local cell `(lx, lz)` is blocked by a static OR dynamic obstacle.
    #[inline]
    pub fn is_local_blocked(&self, lx: usize, lz: usize) -> bool {
        let static_bit = (self.static_blocked[lz] >> lx) & 1 != 0;
        static_bit || self.dynamic_refcounts[Self::local_index(lx, lz)] > 0
    }

    /// Returns `true` iff local cell `(lx, lz)` is blocked by static world geometry.
    #[inline]
    pub fn is_local_statically_blocked(&self, lx: usize, lz: usize) -> bool {
        (self.static_blocked[lz] >> lx) & 1 != 0
    }

    /// Returns active dynamic obstacle overlap count at local cell `(lx, lz)`.
    #[inline]
    pub fn local_dynamic_refcount(&self, lx: usize, lz: usize) -> u16 {
        self.dynamic_refcounts[Self::local_index(lx, lz)]
    }

    /// Returns the 2.5D walkable elevation at local cell `(lx, lz)` in micrometers.
    #[inline]
    pub fn local_elevation_um(&self, lx: usize, lz: usize) -> i64 {
        self.elevations_um[Self::local_index(lx, lz)]
    }

    /// Marks or clears static blockage on local cell `(lx, lz)`.
    #[inline]
    pub fn set_local_static_blocked(&mut self, lx: usize, lz: usize, blocked: bool) {
        let mask = 1u16 << lx;
        if blocked {
            self.static_blocked[lz] |= mask;
        } else {
            self.static_blocked[lz] &= !mask;
        }
    }

    /// Sets the 2.5D floor elevation at local cell `(lx, lz)` in micrometers.
    #[inline]
    pub fn set_local_elevation_um(&mut self, lx: usize, lz: usize, elevation_um: i64) {
        self.elevations_um[Self::local_index(lx, lz)] = elevation_um;
    }

    #[inline]
    fn inc_local_dynamic(&mut self, lx: usize, lz: usize) {
        let idx = Self::local_index(lx, lz);
        self.dynamic_refcounts[idx] = self.dynamic_refcounts[idx].saturating_add(1);
    }

    #[inline]
    fn dec_local_dynamic(&mut self, lx: usize, lz: usize) {
        let idx = Self::local_index(lx, lz);
        self.dynamic_refcounts[idx] = self.dynamic_refcounts[idx].saturating_sub(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellRect {
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DynamicObstacleEntry {
    aabb: NavObstacleAabb,
    rasterized_rect: Option<CellRect>,
}

fn compute_clamped_cell_rect(
    config: &NavGridConfig,
    inflated: &NavObstacleAabb,
) -> Option<CellRect> {
    if inflated.min_um[0] >= inflated.max_um[0] || inflated.min_um[2] >= inflated.max_um[2] {
        return None;
    }
    let raw_min_x = inflated.min_um[0].div_euclid(config.cell_size_um);
    let raw_max_x = inflated
        .max_um[0]
        .saturating_sub(1)
        .div_euclid(config.cell_size_um);
    let raw_min_z = inflated.min_um[2].div_euclid(config.cell_size_um);
    let raw_max_z = inflated
        .max_um[2]
        .saturating_sub(1)
        .div_euclid(config.cell_size_um);

    let min_x = raw_min_x.max(i64::from(config.min_cell_x));
    let max_x = raw_max_x.min(i64::from(config.max_cell_x));
    let min_z = raw_min_z.max(i64::from(config.min_cell_z));
    let max_z = raw_max_z.min(i64::from(config.max_cell_z));

    if min_x > max_x || min_z > max_z {
        return None;
    }
    Some(CellRect {
        min_x: min_x as i32,
        max_x: max_x as i32,
        min_z: min_z as i32,
        max_z: max_z as i32,
    })
}

/// Static 2.5D deterministic voxel/tile walkable navigation grid baked from a [`ResolvedSceneLockfile`].
#[derive(Clone, Debug)]
pub struct NavTileGrid {
    config: NavGridConfig,
    tiles: BTreeMap<TileKey, Arc<NavTile>>,
    static_obstacles: Vec<NavObstacleAabb>,
}

impl NavTileGrid {
    /// Creates an empty walkable [`NavTileGrid`] with the given configuration.
    pub fn new(config: NavGridConfig) -> Result<Self, NavError> {
        config.validate()?;
        Ok(Self {
            config,
            tiles: BTreeMap::new(),
            static_obstacles: Vec::new(),
        })
    }

    /// Bakes a deterministic 2.5D walkable tile grid directly from a [`ResolvedSceneLockfile`].
    ///
    /// Solid architectural and prop obstacles (`PrefabColliderSpec::Box` / `Sphere`) intersecting
    /// the walkable headroom layer are inflated by `config.agent_radius_um` and marked blocked.
    /// Movable `Capsule` actors and non-colliding decorative props are not baked as static walls.
    pub fn from_resolved_lockfile(
        lockfile: &ResolvedSceneLockfile,
        config: NavGridConfig,
    ) -> Result<Self, NavError> {
        let mut grid = Self::new(config)?;
        for rec in &lockfile.entities {
            let is_static_solid = matches!(
                rec.collider,
                Some(PrefabColliderSpec::Box { .. } | PrefabColliderSpec::Sphere { .. })
            );
            if !is_static_solid {
                continue;
            }
            if let Some(aabb) = NavObstacleAabb::from_resolved_record(rec) {
                grid.add_static_obstacle(aabb)?;
            }
        }
        Ok(grid)
    }

    /// Returns the grid configuration.
    #[inline]
    pub fn config(&self) -> &NavGridConfig {
        &self.config
    }

    /// Returns all baked static obstacle AABBs (uninflated world bounds).
    #[inline]
    pub fn static_obstacles(&self) -> &[NavObstacleAabb] {
        &self.static_obstacles
    }

    /// Adds a static solid obstacle AABB, inflating horizontally by `config.agent_radius_um`.
    pub fn add_static_obstacle(&mut self, obstacle: NavObstacleAabb) -> Result<(), NavError> {
        let _ = NavObstacleAabb::new(obstacle.min_um, obstacle.max_um)?;
        self.static_obstacles.push(obstacle);
        if !obstacle.blocks_walkable_layer(
            self.config.floor_elevation_um,
            self.config.max_step_height_um,
            self.config.agent_height_um,
        ) {
            return Ok(());
        }
        let inflated = obstacle.inflate_xz(self.config.agent_radius_um);
        let Some(rect) = compute_clamped_cell_rect(&self.config, &inflated) else {
            return Ok(());
        };
        let min_tx = rect.min_x.div_euclid(TILE_SIDE_CELLS);
        let max_tx = rect.max_x.div_euclid(TILE_SIDE_CELLS);
        let min_tz = rect.min_z.div_euclid(TILE_SIDE_CELLS);
        let max_tz = rect.max_z.div_euclid(TILE_SIDE_CELLS);

        for tx in min_tx..=max_tx {
            let tile_x0 = tx * TILE_SIDE_CELLS;
            let cx0 = rect.min_x.max(tile_x0);
            let cx1 = rect.max_x.min(tile_x0 + TILE_SIDE_CELLS - 1);
            for tz in min_tz..=max_tz {
                let tile_z0 = tz * TILE_SIDE_CELLS;
                let cz0 = rect.min_z.max(tile_z0);
                let cz1 = rect.max_z.min(tile_z0 + TILE_SIDE_CELLS - 1);

                let key = TileKey { tx, tz };
                let floor = self.config.floor_elevation_um;
                let entry = self
                    .tiles
                    .entry(key)
                    .or_insert_with(|| Arc::new(NavTile::new_walkable(key, floor)));
                let tile = Arc::make_mut(entry);
                for cz in cz0..=cz1 {
                    let lz = (cz - tile_z0) as usize;
                    for cx in cx0..=cx1 {
                        let lx = (cx - tile_x0) as usize;
                        tile.set_local_static_blocked(lx, lz, true);
                    }
                }
                tile.revision = tile.revision.saturating_add(1);
            }
        }
        Ok(())
    }

    /// Sets the 2.5D floor elevation at a specific walkable cell.
    pub fn set_cell_elevation_um(&mut self, cell: NavCellCoord, elevation_um: i64) {
        if !self.in_bounds(cell) {
            return;
        }
        let (key, lx, lz) = cell.to_tile_and_local();
        let floor = self.config.floor_elevation_um;
        let entry = self
            .tiles
            .entry(key)
            .or_insert_with(|| Arc::new(NavTile::new_walkable(key, floor)));
        let tile = Arc::make_mut(entry);
        tile.set_local_elevation_um(lx, lz, elevation_um);
        tile.revision = tile.revision.saturating_add(1);
    }

    /// Converts an authoritative [`WorldPos`] to its owning [`NavCellCoord`] via `div_euclid`.
    #[inline]
    pub fn world_to_cell(&self, pos: WorldPos) -> NavCellCoord {
        let cx = pos
            .0
            .x
            .div_euclid(self.config.cell_size_um)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let cz = pos
            .0
            .z
            .div_euclid(self.config.cell_size_um)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        NavCellCoord { x: cx, z: cz }
    }

    /// Converts a [`NavCellCoord`] to its authoritative center [`WorldPos`] at the cell's 2.5D elevation.
    #[inline]
    pub fn cell_to_world(&self, cell: NavCellCoord) -> WorldPos {
        let half = self.config.cell_size_um / 2;
        let x = i64::from(cell.x)
            .saturating_mul(self.config.cell_size_um)
            .saturating_add(half);
        let z = i64::from(cell.z)
            .saturating_mul(self.config.cell_size_um)
            .saturating_add(half);
        let y = self.cell_elevation_um(cell);
        WorldPos(I64Vec3::new(x, y, z))
    }

    /// Returns `true` iff `cell` lies within the configured navigable domain.
    #[inline]
    pub fn in_bounds(&self, cell: NavCellCoord) -> bool {
        cell.x >= self.config.min_cell_x
            && cell.x <= self.config.max_cell_x
            && cell.z >= self.config.min_cell_z
            && cell.z <= self.config.max_cell_z
    }

    /// Returns the 2.5D elevation of `cell` in micrometers.
    #[inline]
    pub fn cell_elevation_um(&self, cell: NavCellCoord) -> i64 {
        let (key, lx, lz) = cell.to_tile_and_local();
        self.tiles
            .get(&key)
            .map_or(self.config.floor_elevation_um, |t| {
                t.local_elevation_um(lx, lz)
            })
    }

    /// Returns `true` iff `cell` is in bounds and unblocked.
    #[inline]
    pub fn is_walkable(&self, cell: NavCellCoord) -> bool {
        if !self.in_bounds(cell) {
            return false;
        }
        let (key, lx, lz) = cell.to_tile_and_local();
        self.tiles
            .get(&key)
            .is_none_or(|tile| !tile.is_local_blocked(lx, lz))
    }

    /// Upgrades this static [`NavTileGrid`] into a Copy-on-Write [`DynamicTileCache`].
    pub fn into_dynamic_cache(self) -> DynamicTileCache {
        DynamicTileCache::from_grid(self)
    }

    /// Runs deterministic A* pathfinding directly over this static tile grid.
    pub fn find_path(&self, query: &NavCorridorQuery) -> Option<Vec<WorldPos>> {
        let cache = DynamicTileCache::from_grid(self.clone());
        cache.find_path(query)
    }
}

/// Incremental Copy-on-Write dynamic tile cache (`<2ms` slice updates via `clone_cow_tile`).
///
/// Cloning a [`DynamicTileCache`] shares all unmodified [`NavTile`] pages via `Arc`; mutating
/// obstacles clones only the touched tile(s) via [`Self::clone_cow_tile`].
#[derive(Clone, Debug)]
pub struct DynamicTileCache {
    config: NavGridConfig,
    tiles: BTreeMap<TileKey, Arc<NavTile>>,
    static_obstacles: Vec<NavObstacleAabb>,
    dynamic_obstacles: BTreeMap<NavObstacleId, DynamicObstacleEntry>,
    next_obstacle_id: u64,
    cache_revision: u64,
}

impl DynamicTileCache {
    /// Creates an empty walkable [`DynamicTileCache`].
    pub fn new(config: NavGridConfig) -> Result<Self, NavError> {
        Ok(Self::from_grid(NavTileGrid::new(config)?))
    }

    /// Wraps a baked [`NavTileGrid`] as a Copy-on-Write [`DynamicTileCache`].
    pub fn from_grid(grid: NavTileGrid) -> Self {
        Self {
            config: grid.config,
            tiles: grid.tiles,
            static_obstacles: grid.static_obstacles,
            dynamic_obstacles: BTreeMap::new(),
            next_obstacle_id: 1,
            cache_revision: 0,
        }
    }

    /// Builds a [`DynamicTileCache`] directly from a [`ResolvedSceneLockfile`].
    pub fn from_resolved_lockfile(
        lockfile: &ResolvedSceneLockfile,
        config: NavGridConfig,
    ) -> Result<Self, NavError> {
        Ok(Self::from_grid(NavTileGrid::from_resolved_lockfile(
            lockfile, config,
        )?))
    }

    /// Returns the grid configuration.
    #[inline]
    pub fn config(&self) -> &NavGridConfig {
        &self.config
    }

    /// Monotonic revision counter bumped on every dynamic obstacle mutation.
    #[inline]
    pub fn cache_revision(&self) -> u64 {
        self.cache_revision
    }

    /// Number of currently materialized tiles in this cache.
    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Number of materialized tiles currently Copy-on-Write shared (`Arc::strong_count > 1`).
    pub fn shared_tile_count(&self) -> usize {
        self.tiles
            .values()
            .filter(|tile| Arc::strong_count(tile) > 1)
            .count()
    }

    /// Number of active dynamic obstacles currently registered in the cache.
    #[inline]
    pub fn dynamic_obstacle_count(&self) -> usize {
        self.dynamic_obstacles.len()
    }

    /// Read-only access to a materialized tile by [`TileKey`].
    #[inline]
    pub fn tile(&self, key: TileKey) -> Option<&NavTile> {
        self.tiles.get(&key).map(Arc::as_ref)
    }

    /// Copy-on-Write tile acquisition: allocates a default tile if absent, or detaches a private
    /// mutable copy ONLY if this tile is currently shared with another cache snapshot.
    pub fn clone_cow_tile(&mut self, key: TileKey) -> &mut NavTile {
        let floor = self.config.floor_elevation_um;
        let entry = self
            .tiles
            .entry(key)
            .or_insert_with(|| Arc::new(NavTile::new_walkable(key, floor)));
        Arc::make_mut(entry)
    }

    /// Incrementally inserts a dynamic obstacle AABB into the CoW tile cache (`<2ms` slice).
    ///
    /// Returns a stable [`NavObstacleId`] for deterministic removal.
    pub fn add_dynamic_obstacle(
        &mut self,
        obstacle: NavObstacleAabb,
    ) -> Result<NavObstacleId, NavError> {
        let _ = NavObstacleAabb::new(obstacle.min_um, obstacle.max_um)?;
        let id = NavObstacleId(self.next_obstacle_id);
        self.next_obstacle_id = self.next_obstacle_id.saturating_add(1);

        let rasterized_rect = if obstacle.blocks_walkable_layer(
            self.config.floor_elevation_um,
            self.config.max_step_height_um,
            self.config.agent_height_um,
        ) {
            let inflated = obstacle.inflate_xz(self.config.agent_radius_um);
            compute_clamped_cell_rect(&self.config, &inflated)
        } else {
            None
        };

        if let Some(rect) = rasterized_rect {
            self.apply_dynamic_rect(rect, true);
        }

        self.dynamic_obstacles.insert(
            id,
            DynamicObstacleEntry {
                aabb: obstacle,
                rasterized_rect,
            },
        );
        self.cache_revision = self.cache_revision.saturating_add(1);
        Ok(id)
    }

    /// Incrementally removes a previously added dynamic obstacle by [`NavObstacleId`].
    pub fn remove_dynamic_obstacle(
        &mut self,
        id: NavObstacleId,
    ) -> Result<NavObstacleAabb, NavError> {
        let entry = self
            .dynamic_obstacles
            .remove(&id)
            .ok_or(NavError::ObstacleNotFound(id))?;
        if let Some(rect) = entry.rasterized_rect {
            self.apply_dynamic_rect(rect, false);
        }
        self.cache_revision = self.cache_revision.saturating_add(1);
        Ok(entry.aabb)
    }

    fn apply_dynamic_rect(&mut self, rect: CellRect, add: bool) {
        let min_tx = rect.min_x.div_euclid(TILE_SIDE_CELLS);
        let max_tx = rect.max_x.div_euclid(TILE_SIDE_CELLS);
        let min_tz = rect.min_z.div_euclid(TILE_SIDE_CELLS);
        let max_tz = rect.max_z.div_euclid(TILE_SIDE_CELLS);

        for tx in min_tx..=max_tx {
            let tile_x0 = tx * TILE_SIDE_CELLS;
            let cx0 = rect.min_x.max(tile_x0);
            let cx1 = rect.max_x.min(tile_x0 + TILE_SIDE_CELLS - 1);
            for tz in min_tz..=max_tz {
                let tile_z0 = tz * TILE_SIDE_CELLS;
                let cz0 = rect.min_z.max(tile_z0);
                let cz1 = rect.max_z.min(tile_z0 + TILE_SIDE_CELLS - 1);

                let key = TileKey { tx, tz };
                let tile = self.clone_cow_tile(key);
                for cz in cz0..=cz1 {
                    let lz = (cz - tile_z0) as usize;
                    for cx in cx0..=cx1 {
                        let lx = (cx - tile_x0) as usize;
                        if add {
                            tile.inc_local_dynamic(lx, lz);
                        } else {
                            tile.dec_local_dynamic(lx, lz);
                        }
                    }
                }
                tile.revision = tile.revision.saturating_add(1);
            }
        }
    }

    /// Converts an authoritative [`WorldPos`] to its owning [`NavCellCoord`] via `div_euclid`.
    #[inline]
    pub fn world_to_cell(&self, pos: WorldPos) -> NavCellCoord {
        let cx = pos
            .0
            .x
            .div_euclid(self.config.cell_size_um)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let cz = pos
            .0
            .z
            .div_euclid(self.config.cell_size_um)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        NavCellCoord { x: cx, z: cz }
    }

    /// Converts a [`NavCellCoord`] to its authoritative world-space center [`WorldPos`].
    #[inline]
    pub fn cell_to_world(&self, cell: NavCellCoord) -> WorldPos {
        let half = self.config.cell_size_um / 2;
        let x = i64::from(cell.x)
            .saturating_mul(self.config.cell_size_um)
            .saturating_add(half);
        let z = i64::from(cell.z)
            .saturating_mul(self.config.cell_size_um)
            .saturating_add(half);
        let y = self.cell_elevation_um(cell);
        WorldPos(I64Vec3::new(x, y, z))
    }

    /// Returns `true` iff `cell` lies within the configured navigable domain.
    #[inline]
    pub fn in_bounds(&self, cell: NavCellCoord) -> bool {
        cell.x >= self.config.min_cell_x
            && cell.x <= self.config.max_cell_x
            && cell.z >= self.config.min_cell_z
            && cell.z <= self.config.max_cell_z
    }

    /// Returns the 2.5D walkable elevation of `cell` in micrometers.
    #[inline]
    pub fn cell_elevation_um(&self, cell: NavCellCoord) -> i64 {
        let (key, lx, lz) = cell.to_tile_and_local();
        self.tiles
            .get(&key)
            .map_or(self.config.floor_elevation_um, |t| {
                t.local_elevation_um(lx, lz)
            })
    }

    /// Returns `true` iff `cell` is in bounds and walkable for the cache's default agent radius.
    #[inline]
    pub fn is_walkable(&self, cell: NavCellCoord) -> bool {
        if !self.in_bounds(cell) {
            return false;
        }
        let (key, lx, lz) = cell.to_tile_and_local();
        self.tiles
            .get(&key)
            .is_none_or(|tile| !tile.is_local_blocked(lx, lz))
    }

    /// Returns `true` iff `cell` is walkable for an agent with radius `agent_radius_um`.
    ///
    /// When `agent_radius_um > config.agent_radius_um`, verifies additional surrounding clearance
    /// cells so larger units never clip narrow doorways.
    pub fn is_walkable_for_radius(&self, cell: NavCellCoord, agent_radius_um: i64) -> bool {
        if !self.is_walkable(cell) {
            return false;
        }
        let extra_um = agent_radius_um.saturating_sub(self.config.agent_radius_um);
        if extra_um <= 0 {
            return true;
        }
        let extra_cells =
            ((extra_um + self.config.cell_size_um - 1) / self.config.cell_size_um).min(8) as i32;
        for dz in -extra_cells..=extra_cells {
            for dx in -extra_cells..=extra_cells {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let neighbor = NavCellCoord::new(cell.x.saturating_add(dx), cell.z.saturating_add(dz));
                if !self.is_walkable(neighbor) {
                    return false;
                }
            }
        }
        true
    }

    /// Iterates over every active static and dynamic obstacle AABB in deterministic order.
    pub fn all_active_obstacles(&self) -> impl Iterator<Item = &NavObstacleAabb> {
        self.static_obstacles
            .iter()
            .chain(self.dynamic_obstacles.values().map(|entry| &entry.aabb))
    }

    /// Executes deterministic A* pathfinding over this dynamic tile cache.
    pub fn find_path(&self, query: &NavCorridorQuery) -> Option<Vec<WorldPos>> {
        astar::find_path(self, query)
    }

    /// Computes a bit-exact BLAKE3 digest of all materialized tile states and active obstacles.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_NAV_TILE_CACHE_V1");
        hasher.update(&self.config.cell_size_um.to_le_bytes());
        hasher.update(&self.config.agent_radius_um.to_le_bytes());
        hasher.update(&self.config.min_cell_x.to_le_bytes());
        hasher.update(&self.config.max_cell_x.to_le_bytes());
        hasher.update(&self.config.min_cell_z.to_le_bytes());
        hasher.update(&self.config.max_cell_z.to_le_bytes());
        hasher.update(&(self.tiles.len() as u64).to_le_bytes());
        for (key, tile) in &self.tiles {
            hasher.update(&key.tx.to_le_bytes());
            hasher.update(&key.tz.to_le_bytes());
            for row in tile.static_blocked {
                hasher.update(&row.to_le_bytes());
            }
            for rc in tile.dynamic_refcounts {
                hasher.update(&rc.to_le_bytes());
            }
            for elev in tile.elevations_um {
                hasher.update(&elev.to_le_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}
