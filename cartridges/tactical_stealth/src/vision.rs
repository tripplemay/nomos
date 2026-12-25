//! Tactical Vision-Interlock Graph, Deterministic Patrol Routes & Roof Cutaway Masks.
//!
//! Models Jin-dynasty sentries in *《清河驿夜袭》 (`m01_qinghe_relay`)* with:
//! - Authoritative `WorldPos` + `yaw_micro_rad` + [`SentryVisionInterlock`] cones.
//! - Deterministic integer-interpolated [`PatrolRoute`] cycles (`i128` + software `DetMath`).
//! - Exact 2D XZ rational `i128` segment-vs-AABB line-of-sight occlusion from scene architecture.
//! - Mutual sight coverage [`VisionInterlockGraph`] and zero-light-leak roof cutaway masks
//!   ([`GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK`]).

use std::collections::BTreeMap;

use glam::I64Vec3;
use nomos_core::{math::DetMath, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_rhi::GeometryVisibilityMask;
use nomos_world_ir::{
    normalize_yaw_micro_rad, rotate_xz_um_by_yaw, IrValue, PrefabColliderSpec,
    ResolvedEntityRecord, ResolvedSceneLockfile, SceneVirtualDirectory, PI_MICRO_RAD,
    TAU_MICRO_RAD,
};
use serde::{Deserialize, Serialize};

use crate::SentryVisionInterlock;

/// Fixed authoritative simulation tick rate for Mission 01 (`20 Hz` = `50 ms/tick`).
///
/// Chosen so `0.5 s` space-time search buckets equal exactly `10` ticks and crouch-walk speed
/// (`2.0 m/s` = `100,000 μm/tick`) traverses exactly `1 m` per `0.5 s` bucket with zero drift.
pub const MISSION_TICK_RATE_HZ: u32 = 20;

/// Standard actor standing eye clearance above floor (`1.8 m`) for overhead occluder filtering.
const EYE_CLEARANCE_UM: i64 = 1_800_000;

/// Rotates a local XZ offset around `+Y`, using exact integer quarter-turn swaps for the 4
/// canonical `nomos_world_ir::CardinalDirection` microradian yaws (preventing `±2 μm` trig
/// discretization bloat on axis-aligned walls and gatehouse doorways).
#[inline]
fn rotate_cardinal_or_yaw_xz(local_um: [i64; 3], yaw_micro_rad: i32) -> [i64; 3] {
    match yaw_micro_rad {
        0 => local_um,
        1_570_796 => [local_um[2], local_um[1], -local_um[0]], // +pi/2 (West -X)
        -1_570_796 => [-local_um[2], local_um[1], local_um[0]], // -pi/2 (East +X)
        3_141_593 | -3_141_593 => [-local_um[0], local_um[1], -local_um[2]], // ±pi (South +Z)
        _ => rotate_xz_um_by_yaw(local_um, yaw_micro_rad),
    }
}

/// Solid architectural or cover bounding box in authoritative world micrometers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OccluderAabb {
    pub entity_id: String,
    pub min_um: [i64; 3],
    pub max_um: [i64; 3],
    pub floor_layer: u16,
}

impl OccluderAabb {
    /// Constructs a world-space [`OccluderAabb`] from a resolved scene entity with a Box collider.
    ///
    /// Rotates all four XZ corners of `rec.bounds_um` using `nomos_world_ir::rotate_xz_um_by_yaw`
    /// so non-axis-aligned walls (e.g. `perimeter_wall_west` rotated ±90°) get exact world bounds.
    pub fn from_resolved_entity(rec: &ResolvedEntityRecord) -> Option<Self> {
        if !matches!(rec.collider, Some(PrefabColliderSpec::Box { .. })) {
            return None;
        }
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

        let mut min_x = i64::MAX;
        let mut max_x = i64::MIN;
        let mut min_z = i64::MAX;
        let mut max_z = i64::MIN;

        for corner in corners {
            let rot = rotate_cardinal_or_yaw_xz(corner, rec.yaw_micro_rad);
            let px = rec.world_pos.0.x.saturating_add(rot[0]);
            let pz = rec.world_pos.0.z.saturating_add(rot[2]);
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_z = min_z.min(pz);
            max_z = max_z.max(pz);
        }

        let floor_layer = match rec.merged_fields.get("cutaway_layer") {
            Some(IrValue::Int(v)) if *v >= 0 => u16::try_from(*v).unwrap_or(u16::MAX),
            _ => 0,
        };

        Some(Self {
            entity_id: rec.id.clone(),
            min_um: [min_x, rec.world_pos.0.y.saturating_add(min_y_l), min_z],
            max_um: [max_x, rec.world_pos.0.y.saturating_add(max_y_l), max_z],
            floor_layer,
        })
    }

    /// Inclusive XZ footprint containment check.
    #[inline]
    pub const fn contains_xz(&self, x_um: i64, z_um: i64) -> bool {
        x_um >= self.min_um[0]
            && x_um <= self.max_um[0]
            && z_um >= self.min_um[2]
            && z_um <= self.max_um[2]
    }

    /// Strict open-interior XZ containment check.
    #[inline]
    pub const fn contains_xz_strict(&self, x_um: i64, z_um: i64) -> bool {
        x_um > self.min_um[0]
            && x_um < self.max_um[0]
            && z_um > self.min_um[2]
            && z_um < self.max_um[2]
    }

    /// Strict open-interior XZ containment check expanded outward by `margin_um` (e.g. actor radius).
    #[inline]
    pub const fn contains_xz_expanded_strict(&self, x_um: i64, z_um: i64, margin_um: i64) -> bool {
        let min_x = self.min_um[0].saturating_sub(margin_um);
        let max_x = self.max_um[0].saturating_add(margin_um);
        let min_z = self.min_um[2].saturating_sub(margin_um);
        let max_z = self.max_um[2].saturating_add(margin_um);
        x_um > min_x && x_um < max_x && z_um > min_z && z_um < max_z
    }
}

/// Resolves the embedded `m01_qinghe_relay` scene directory deterministically on Native & WASM32.
pub fn load_m01_resolved_scene() -> ResolvedSceneLockfile {
    let mut prefab_files = BTreeMap::new();
    prefab_files.insert(
        "qinghe_prefabs.ron".to_owned(),
        include_str!("../scenes/m01_qinghe_relay/prefabs/qinghe_prefabs.ron").to_owned(),
    );
    let mut layer_files = BTreeMap::new();
    layer_files.insert(
        "01_architecture.ron".to_owned(),
        include_str!("../scenes/m01_qinghe_relay/layers/01_architecture.ron").to_owned(),
    );
    layer_files.insert(
        "02_actors_and_props.ron".to_owned(),
        include_str!("../scenes/m01_qinghe_relay/layers/02_actors_and_props.ron").to_owned(),
    );

    let vdir = SceneVirtualDirectory {
        scene_ron: include_str!("../scenes/m01_qinghe_relay/scene.ron").to_owned(),
        prefab_files,
        layer_files,
    };
    vdir.resolve()
        .expect("embedded m01_qinghe_relay scene must resolve deterministically")
}

/// Extracts all solid box occluders (`relay_gatehouse`, `watchtower_east`, `perimeter_wall_west`,
/// `supply_crate_01`, `ammo_chest_01`) from a resolved scene lockfile.
pub fn extract_scene_occluders(lockfile: &ResolvedSceneLockfile) -> Vec<OccluderAabb> {
    lockfile
        .entities
        .iter()
        .filter_map(OccluderAabb::from_resolved_entity)
        .collect()
}

/// Single deterministic waypoint along a Jin sentry's cyclic [`PatrolRoute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatrolWaypoint {
    pub position: WorldPos,
    /// Horizontal yaw held while dwelling at this waypoint (`0` = `-Z` Forward).
    pub dwell_yaw_micro_rad: i32,
    /// Number of authoritative ticks spent holding watch at this waypoint.
    pub dwell_ticks: u32,
    /// Number of ticks spent walking (or panning gaze if stationary) to the next waypoint.
    pub travel_ticks_to_next: u32,
}

/// Closed deterministic patrol / overwatch sweep route for a Jin sentry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatrolRoute {
    pub waypoints: Vec<PatrolWaypoint>,
}

impl PatrolRoute {
    /// Total duration of one full patrol loop in authoritative simulation ticks.
    pub fn cycle_ticks(&self) -> u64 {
        self.waypoints
            .iter()
            .map(|w| u64::from(w.dwell_ticks) + u64::from(w.travel_ticks_to_next))
            .sum()
    }

    /// Evaluates exact `(WorldPos, yaw_micro_rad)` at `tick` using overflow-free `i128` lerp
    /// and deterministic software `DetMath::atan2_f64`.
    pub fn sample_at_tick(&self, tick: Tick) -> (WorldPos, i32) {
        if self.waypoints.is_empty() {
            return (WorldPos::ZERO, 0);
        }
        let period = self.cycle_ticks();
        if self.waypoints.len() == 1 || period == 0 {
            let wp = self.waypoints[0];
            return (wp.position, normalize_yaw_micro_rad(i64::from(wp.dwell_yaw_micro_rad)));
        }

        let mut rem = tick.0 % period;
        let len = self.waypoints.len();

        for idx in 0..len {
            let cur = self.waypoints[idx];
            let next = self.waypoints[(idx + 1) % len];
            let dwell = u64::from(cur.dwell_ticks);
            if rem < dwell {
                return (
                    cur.position,
                    normalize_yaw_micro_rad(i64::from(cur.dwell_yaw_micro_rad)),
                );
            }
            rem -= dwell;

            let travel = u64::from(cur.travel_ticks_to_next);
            if rem < travel && travel > 0 {
                let [dx, dy, dz] = next.position.delta_um_i128(cur.position);
                let num = i128::from(rem);
                let den = i128::from(travel);

                let px = (i128::from(cur.position.0.x) + (dx * num) / den) as i64;
                let py = (i128::from(cur.position.0.y) + (dy * num) / den) as i64;
                let pz = (i128::from(cur.position.0.z) + (dz * num) / den) as i64;
                let pos = WorldPos(I64Vec3::new(px, py, pz));

                let yaw = if dx == 0 && dz == 0 {
                    // Stationary overwatch sweep: shortest-arc integer yaw interpolation.
                    let start_yaw = i64::from(normalize_yaw_micro_rad(i64::from(
                        cur.dwell_yaw_micro_rad,
                    )));
                    let end_yaw = i64::from(normalize_yaw_micro_rad(i64::from(
                        next.dwell_yaw_micro_rad,
                    )));
                    let mut delta = end_yaw - start_yaw;
                    if delta > PI_MICRO_RAD {
                        delta -= TAU_MICRO_RAD;
                    } else if delta <= -PI_MICRO_RAD {
                        delta += TAU_MICRO_RAD;
                    }
                    let interp = start_yaw + ((i128::from(delta) * num) / den) as i64;
                    normalize_yaw_micro_rad(interp)
                } else {
                    yaw_micro_rad_from_xz_delta(dx, dz)
                };

                return (pos, yaw);
            }
            rem -= travel;
        }

        let wp = self.waypoints[0];
        (wp.position, normalize_yaw_micro_rad(i64::from(wp.dwell_yaw_micro_rad)))
    }
}

/// Computes canonical Right-Handed `-Z` Forward yaw in microradians from an XZ delta `(dx, dz)`.
#[inline]
pub fn yaw_micro_rad_from_xz_delta(dx: i128, dz: i128) -> i32 {
    if dx == 0 && dz == 0 {
        return 0;
    }
    let rad = DetMath::atan2_f64(-(dx as f64), -(dz as f64));
    normalize_yaw_micro_rad(DetMath::round_f64(rad * 1_000_000.0) as i64)
}

/// Full tactical specification of a Jin garrison sentry in Mission 01.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JinSentrySpec {
    pub id: String,
    pub initial_pos: WorldPos,
    pub initial_yaw_micro_rad: i32,
    pub vision: SentryVisionInterlock,
    pub patrol: PatrolRoute,
}

impl JinSentrySpec {
    /// Deterministic sentry `(WorldPos, yaw_micro_rad)` at `tick`.
    pub fn pose_at_tick(&self, tick: Tick) -> (WorldPos, i32) {
        if self.patrol.waypoints.is_empty() {
            (self.initial_pos, self.initial_yaw_micro_rad)
        } else {
            self.patrol.sample_at_tick(tick)
        }
    }
}

/// Builds the canonical Mission 01 (*《清河驿夜袭》*) Jin garrison sentry roster anchored to the
/// resolved `m01_qinghe_relay` scene lockfile.
///
/// Roster features a 3-sentry tactical interlock web (`160`-tick / `8.0 s` synchronized patrol cycle):
/// 1. `jin_gate_sentry`: Ground gatehouse guard patrolling `(2m, -15m) <-> (-4m, -15m)`.
/// 2. `watchtower_archer`: Elevated roof overwatch on `watchtower_east` (`(10m, 6.5m, -12m)`),
///    sweeping between West (interlocking both ground guards) and South-West (courtyard approach).
/// 3. `jin_courtyard_patrol`: Ground courtyard sentry mutually interlocked with `jin_gate_sentry`
///    at `(-2m, -9m)`, patrolling East-West across the central yard to `(4m, -9m)`.
pub fn build_m01_qinghe_sentries(lockfile: &ResolvedSceneLockfile) -> Vec<JinSentrySpec> {
    let by_id: BTreeMap<&str, &ResolvedEntityRecord> = lockfile
        .entities
        .iter()
        .map(|rec| (rec.id.as_str(), rec))
        .collect();

    let gate_pos = by_id
        .get("jin_gate_sentry")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_meters_i64(2, 0, -15).expect("valid pos"));
    let gate_yaw = by_id
        .get("jin_gate_sentry")
        .map(|r| r.yaw_micro_rad)
        .unwrap_or(PI_MICRO_RAD as i32);

    let archer_pos = by_id
        .get("watchtower_archer")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_micrometers(10_000_000, 6_500_000, -12_000_000));
    let archer_yaw = by_id
        .get("watchtower_archer")
        .map(|r| r.yaw_micro_rad)
        .unwrap_or(1_570_796); // West (-X)

    let patrol_west = WorldPos::from_meters_i64(-2, 0, -9).expect("valid pos");
    let patrol_east = WorldPos::from_meters_i64(4, 0, -9).expect("valid pos");
    let [dx_g, _, dz_g] = gate_pos.delta_um_i128(patrol_west);
    let patrol_to_gate_yaw = yaw_micro_rad_from_xz_delta(dx_g, dz_g);

    vec![
        JinSentrySpec {
            id: "jin_gate_sentry".to_owned(),
            initial_pos: gate_pos,
            initial_yaw_micro_rad: gate_yaw,
            vision: SentryVisionInterlock {
                sight_range_um: 14 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 610_865, // ~35 deg
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: gate_pos,
                        dwell_yaw_micro_rad: gate_yaw, // South (+Z) watching central yard
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: WorldPos::from_meters_i64(-4, 0, -15).expect("valid pos"),
                        dwell_yaw_micro_rad: 2_356_194, // South-West (+135 deg)
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "watchtower_archer".to_owned(),
            initial_pos: archer_pos,
            initial_yaw_micro_rad: archer_yaw,
            vision: SentryVisionInterlock {
                sight_range_um: 18 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 523_599, // ~30 deg
                alertness_permille: 0,
                floor_cutaway_layer: 1,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: archer_pos,
                        dwell_yaw_micro_rad: archer_yaw, // West (-X): interlocks gate & courtyard sentries
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: archer_pos,
                        dwell_yaw_micro_rad: 2_356_194, // South-West: sweeps southern approach, opens northern gate flank
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "jin_courtyard_patrol".to_owned(),
            initial_pos: patrol_west,
            initial_yaw_micro_rad: patrol_to_gate_yaw,
            vision: SentryVisionInterlock {
                sight_range_um: 12 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 575_959, // ~33 deg
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: patrol_west,
                        dwell_yaw_micro_rad: patrol_to_gate_yaw, // Faces jin_gate_sentry -> mutual interlock!
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: patrol_east,
                        dwell_yaw_micro_rad: 2_600_000, // South-South-West watching spawn approach
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
    ]
}

/// Exact rational comparison `n1 / d1 < n2 / d2` for positive denominators `d1 > 0, d2 > 0`.
#[inline]
fn rational_lt(n1: i128, d1: i128, n2: i128, d2: i128) -> bool {
    debug_assert!(d1 > 0 && d2 > 0);
    if let (Some(lhs), Some(rhs)) = (n1.checked_mul(d2), n2.checked_mul(d1)) {
        lhs < rhs
    } else {
        // Overflow-safe fallback only triggered at astronomical (>10^12 m) scales.
        DetMath::canonicalize_f64((n1 as f64) / (d1 as f64))
            < DetMath::canonicalize_f64((n2 as f64) / (d2 as f64))
    }
}

/// Exact 2D XZ line-segment vs AABB interior intersection using pure `i128` rational slabs.
///
/// Returns `true` iff the open segment `(start -> end)` strictly penetrates the open interior
/// `(min_x, max_x) × (min_z, max_z)` of `aabb`. Touching only a boundary face or endpoint
/// (e.g. a scout standing flush at a doorway threshold) returns `false`.
pub fn segment_intersects_aabb_xz(start: WorldPos, end: WorldPos, aabb: &OccluderAabb) -> bool {
    let mut t_min_num: i128 = 0;
    let mut t_min_den: i128 = 1;
    let mut t_max_num: i128 = 1;
    let mut t_max_den: i128 = 1;

    let axes = [
        (
            i128::from(start.0.x),
            i128::from(end.0.x),
            i128::from(aabb.min_um[0]),
            i128::from(aabb.max_um[0]),
        ),
        (
            i128::from(start.0.z),
            i128::from(end.0.z),
            i128::from(aabb.min_um[2]),
            i128::from(aabb.max_um[2]),
        ),
    ];

    for (a, b, lo, hi) in axes {
        let d = b - a;
        if d == 0 {
            if a <= lo || a >= hi {
                return false;
            }
            continue;
        }

        let (enter_num, exit_num, den) = if d > 0 {
            (lo - a, hi - a, d)
        } else {
            (a - hi, a - lo, -d)
        };

        if rational_lt(t_min_num, t_min_den, enter_num, den) {
            t_min_num = enter_num;
            t_min_den = den;
        }
        if rational_lt(exit_num, den, t_max_num, t_max_den) {
            t_max_num = exit_num;
            t_max_den = den;
        }
        if !rational_lt(t_min_num, t_min_den, t_max_num, t_max_den) {
            return false;
        }
    }

    rational_lt(t_min_num, t_min_den, t_max_num, t_max_den)
}

/// Returns `true` if `occluder` can vertically obstruct a sightline between `a` and `b`.
#[inline]
fn occluder_blocks_elevation(a: WorldPos, b: WorldPos, occ: &OccluderAabb) -> bool {
    // Platform exclusion: an observer or target perched on top of a tower/crate is not blinded by
    // the platform directly underneath their boots.
    if a.0.y >= occ.max_um[1] && occ.contains_xz(a.0.x, a.0.z) {
        return false;
    }
    if b.0.y >= occ.max_um[1] && occ.contains_xz(b.0.x, b.0.z) {
        return false;
    }

    let min_y = a.0.y.min(b.0.y);
    let max_eye_y = a.0.y.max(b.0.y).saturating_add(EYE_CLEARANCE_UM);

    // Entirely below both endpoints or completely overhead.
    occ.max_um[1] > min_y && occ.min_um[1] < max_eye_y
}

/// Deterministic line-of-sight occlusion test across all scene [`OccluderAabb`]s.
pub fn is_line_of_sight_occluded(
    from: WorldPos,
    to: WorldPos,
    occluders: &[OccluderAabb],
) -> bool {
    occluders
        .iter()
        .any(|occ| occluder_blocks_elevation(from, to, occ) && segment_intersects_aabb_xz(from, to, occ))
}

/// Deterministic sentry vision test combining:
/// 1. Exact integer `i128` squared distance check against `cone.sight_range_um`.
/// 2. `DetMath::sin_cos_f64` horizontal dot-product vision cone test (supports 360° cones when
///    `half_fov_micro_rad >= PI_MICRO_RAD`).
/// 3. Exact 2D XZ `i128` rational segment-vs-AABB line-of-sight occlusion test.
pub fn is_point_in_sentry_vision(
    sentry_pos: WorldPos,
    sentry_yaw_micro_rad: i32,
    cone: SentryVisionInterlock,
    target_pos: WorldPos,
    occluders: &[OccluderAabb],
) -> bool {
    if cone.sight_range_um <= 0 || cone.half_fov_micro_rad <= 0 {
        return false;
    }

    let [dx, dy, dz] = target_pos.delta_um_i128(sentry_pos);
    let range = i128::from(cone.sight_range_um);
    let Some(range_sq) = range.checked_mul(range) else {
        return false;
    };

    let Some(dx2) = dx.checked_mul(dx) else {
        return false;
    };
    let Some(dy2) = dy.checked_mul(dy) else {
        return false;
    };
    let Some(dz2) = dz.checked_mul(dz) else {
        return false;
    };
    let Some(dist_sq_xz) = dx2.checked_add(dz2) else {
        return false;
    };
    let Some(dist_sq_3d) = dist_sq_xz.checked_add(dy2) else {
        return false;
    };

    if dist_sq_3d > range_sq {
        return false;
    }

    if dist_sq_xz == 0 {
        // Same XZ column: visible only if on the same elevation band (not through a solid tower floor).
        return dy.unsigned_abs() < (2_500_000_u128)
            && !is_line_of_sight_occluded(sentry_pos, target_pos, occluders);
    }

    // Horizontal FOV cone test using strictly software libm `DetMath::sin_cos_f64`.
    if i64::from(cone.half_fov_micro_rad) < PI_MICRO_RAD {
        let yaw_rad = (sentry_yaw_micro_rad as f64) * 1e-6_f64;
        let (sin_y, cos_y) = DetMath::sin_cos_f64(yaw_rad);
        // Right-handed +Y Up, -Z Forward: forward unit vector is (-sin(yaw), -cos(yaw)).
        let fwd_x = -sin_y;
        let fwd_z = -cos_y;

        let dist_xz = DetMath::sqrt_f64(dist_sq_xz as f64);
        let prod_x = (dx as f64) * fwd_x;
        let prod_z = (dz as f64) * fwd_z;
        let cos_angle = DetMath::canonicalize_f64((prod_x + prod_z) / dist_xz);
        let cos_half_fov = DetMath::cos_f64((cone.half_fov_micro_rad as f64) * 1e-6_f64);

        if cos_angle < cos_half_fov {
            return false;
        }
    }

    !is_line_of_sight_occluded(sentry_pos, target_pos, occluders)
}

/// Computes per-floor roof cutaway visibility masks using `nomos_rhi::GeometryVisibilityMask`.
///
/// Floors above `active_scout_floor` receive [`GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK`]
/// (hidden from primary camera rays so interiors remain legible, while staying solid to ReSTIR GI
/// and directional shadows for zero indoor light leaks).
pub fn compute_floor_cutaway_masks(
    active_scout_floor: u16,
    max_floor_layer: u16,
) -> BTreeMap<u16, GeometryVisibilityMask> {
    let mut masks = BTreeMap::new();
    for layer in 0..=max_floor_layer {
        let mask = if layer > active_scout_floor {
            GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK
        } else {
            GeometryVisibilityMask::STANDARD_OPAQUE
        };
        masks.insert(layer, mask);
    }
    masks
}

/// Courtyard sampling bounds for blind-spot coverage analysis (1-meter integer grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CourtyardGridSpec {
    pub min_x_m: i32,
    pub max_x_m: i32,
    pub min_z_m: i32,
    pub max_z_m: i32,
    pub elevation_um: i64,
}

impl CourtyardGridSpec {
    /// Default Mission 01 (`m01_qinghe_relay`) courtyard grid: `x ∈ [-12m, 12m], z ∈ [-20m, 2m]`.
    pub const fn m01_default() -> Self {
        Self {
            min_x_m: -12,
            max_x_m: 12,
            min_z_m: -20,
            max_z_m: 2,
            elevation_um: 0,
        }
    }
}

/// Directed sentry-to-sentry sight coverage edge in [`VisionInterlockGraph`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterlockEdge {
    pub observer_index: usize,
    pub observer_id: String,
    pub covered_index: usize,
    pub covered_id: String,
    /// `true` iff `covered` ALSO sees `observer` at the evaluated tick (mutual interlock!).
    pub mutual: bool,
}

/// Tactical vision-interlock graph, courtyard blind-spot metrics, and per-floor cutaway masks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionInterlockGraph {
    pub evaluated_tick: Tick,
    pub sentry_count: usize,
    /// Directed edges `observer -> covered` where `observer` has clear vision of `covered`.
    pub coverage_edges: Vec<InterlockEdge>,
    /// Sorted unique undirected pairs `(a, b)` (`a < b`) of mutually interlocked sentries.
    pub mutual_interlock_pairs: Vec<(usize, usize)>,
    /// Total walkable (non-occluded) courtyard grid points evaluated.
    pub walkable_grid_cells: u32,
    /// Walkable courtyard grid points unseen by any sentry at `evaluated_tick`.
    pub blind_spot_cells: u32,
    /// Blind-spot fraction in permille (`0..=1000`).
    pub blind_spot_ratio_permille: u32,
    /// Per-floor visibility masks (`ROOF_CUTAWAY_NO_LEAK` on floors above `active_scout_floor`).
    pub floor_visibility_masks: BTreeMap<u16, GeometryVisibilityMask>,
}

impl VisionInterlockGraph {
    /// Builds the tactical [`VisionInterlockGraph`] at `tick` for `sentries` and `occluders`.
    pub fn build(
        sentries: &[JinSentrySpec],
        occluders: &[OccluderAabb],
        tick: Tick,
        active_scout_floor: u16,
        grid: CourtyardGridSpec,
    ) -> Self {
        let poses: Vec<(WorldPos, i32)> = sentries.iter().map(|s| s.pose_at_tick(tick)).collect();
        let n = sentries.len();

        // Compute directed sentry-to-sentry visibility matrix.
        let mut sees = vec![vec![false; n]; n];
        for i in 0..n {
            for (j, &(target_pos, _)) in poses.iter().enumerate() {
                if i == j {
                    continue;
                }
                let (obs_pos, obs_yaw) = poses[i];
                if is_point_in_sentry_vision(
                    obs_pos,
                    obs_yaw,
                    sentries[i].vision,
                    target_pos,
                    occluders,
                ) {
                    sees[i][j] = true;
                }
            }
        }

        let mut coverage_edges = Vec::new();
        let mut mutual_interlock_pairs = Vec::new();
        for i in 0..n {
            for j in 0..n {
                if i != j && sees[i][j] {
                    let mutual = sees[j][i];
                    coverage_edges.push(InterlockEdge {
                        observer_index: i,
                        observer_id: sentries[i].id.clone(),
                        covered_index: j,
                        covered_id: sentries[j].id.clone(),
                        mutual,
                    });
                    if mutual && i < j {
                        mutual_interlock_pairs.push((i, j));
                    }
                }
            }
        }

        // Evaluate blind-spot ratio across walkable courtyard grid cells.
        let mut walkable_grid_cells = 0u32;
        let mut blind_spot_cells = 0u32;

        for gx in grid.min_x_m..=grid.max_x_m {
            let x_um = i64::from(gx) * MICROMETERS_PER_METER;
            for gz in grid.min_z_m..=grid.max_z_m {
                let z_um = i64::from(gz) * MICROMETERS_PER_METER;
                let blocked_by_solid = occluders.iter().any(|occ| {
                    occ.min_um[1] <= grid.elevation_um
                        && occ.max_um[1] > grid.elevation_um
                        && occ.contains_xz_strict(x_um, z_um)
                });
                if blocked_by_solid {
                    continue;
                }
                walkable_grid_cells += 1;
                let probe = WorldPos::from_micrometers(x_um, grid.elevation_um, z_um);
                let spotted = sentries.iter().enumerate().any(|(idx, s)| {
                    let (sp, sy) = poses[idx];
                    is_point_in_sentry_vision(sp, sy, s.vision, probe, occluders)
                });
                if !spotted {
                    blind_spot_cells += 1;
                }
            }
        }

        let blind_spot_ratio_permille = (blind_spot_cells * 1000)
            .checked_div(walkable_grid_cells)
            .unwrap_or(0);

        let max_sentry_floor = sentries
            .iter()
            .map(|s| s.vision.floor_cutaway_layer)
            .max()
            .unwrap_or(0);
        let max_occ_floor = occluders
            .iter()
            .map(|o| o.floor_layer)
            .max()
            .unwrap_or(0);
        let max_floor_layer = max_sentry_floor.max(max_occ_floor).max(active_scout_floor);
        let floor_visibility_masks =
            compute_floor_cutaway_masks(active_scout_floor, max_floor_layer);

        Self {
            evaluated_tick: tick,
            sentry_count: n,
            coverage_edges,
            mutual_interlock_pairs,
            walkable_grid_cells,
            blind_spot_cells,
            blind_spot_ratio_permille,
            floor_visibility_masks,
        }
    }

    /// Returns `true` iff sentries `a` and `b` mutually cover each other at `evaluated_tick`.
    pub fn is_mutually_interlocked(&self, a: usize, b: usize) -> bool {
        let pair = if a < b { (a, b) } else { (b, a) };
        self.mutual_interlock_pairs.contains(&pair)
    }

    /// Returns sorted indices of all sentries observing `target_index` at `evaluated_tick`.
    pub fn observers_covering(&self, target_index: usize) -> Vec<usize> {
        self.coverage_edges
            .iter()
            .filter(|e| e.covered_index == target_index)
            .map(|e| e.observer_index)
            .collect()
    }

    /// Looks up the cutaway [`GeometryVisibilityMask`] for `floor_layer`.
    pub fn mask_for_floor(&self, floor_layer: u16) -> GeometryVisibilityMask {
        self.floor_visibility_masks
            .get(&floor_layer)
            .copied()
            .unwrap_or(GeometryVisibilityMask::STANDARD_OPAQUE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_cone_wall_occlusion_and_interlock_graph_on_m01_qinghe_relay() {
        let lockfile = load_m01_resolved_scene();
        let occluders = extract_scene_occluders(&lockfile);
        let sentries = build_m01_qinghe_sentries(&lockfile);

        assert_eq!(occluders.len(), 5);
        assert_eq!(sentries.len(), 3);

        // 1. Direct vision cone check: jin_gate_sentry at (2, 0, -15) facing South (+Z) sees (0, 0, -5)
        let (gate_pos, gate_yaw) = sentries[0].pose_at_tick(Tick(0));
        assert!(is_point_in_sentry_vision(
            gate_pos,
            gate_yaw,
            sentries[0].vision,
            WorldPos::from_meters_i64(0, 0, -5).unwrap(),
            &occluders,
        ));
        // Point directly behind jin_gate_sentry at (2, 0, -17) is outside cone
        assert!(!is_point_in_sentry_vision(
            gate_pos,
            gate_yaw,
            sentries[0].vision,
            WorldPos::from_meters_i64(2, 0, -17).unwrap(),
            &occluders,
        ));
        // Point beyond 14m sight range at (2, 0, 0) is out of range (15m > 14m)
        assert!(!is_point_in_sentry_vision(
            gate_pos,
            gate_yaw,
            sentries[0].vision,
            WorldPos::from_meters_i64(2, 0, 0).unwrap(),
            &occluders,
        ));

        // 2. Wall occlusion check: watchtower_archer at (10, 6.5, -12) facing West (-X)
        //    sees (-4, 0, -12) in front of perimeter_wall_west,
        //    but is BLOCKED by perimeter_wall_west (x in [-8.5, -7.5]) from seeing (-10, 0, -12)
        //    even if sight range is extended to 25m!
        let (archer_pos, archer_yaw) = sentries[1].pose_at_tick(Tick(0));
        let extended_archer_cone = SentryVisionInterlock {
            sight_range_um: 25 * MICROMETERS_PER_METER,
            ..sentries[1].vision
        };
        assert!(is_point_in_sentry_vision(
            archer_pos,
            archer_yaw,
            extended_archer_cone,
            WorldPos::from_meters_i64(-4, 0, -12).unwrap(),
            &occluders,
        ));
        assert!(!is_point_in_sentry_vision(
            archer_pos,
            archer_yaw,
            extended_archer_cone,
            WorldPos::from_meters_i64(-10, 0, -12).unwrap(),
            &occluders,
        ));

        // 3. Vision-Interlock Graph & Roof Cutaway check at tick 0 (scouting ground floor 0):
        let graph = VisionInterlockGraph::build(
            &sentries,
            &occluders,
            Tick(0),
            0,
            CourtyardGridSpec::m01_default(),
        );
        // jin_gate_sentry (0) <-> jin_courtyard_patrol (2) mutually cover each other!
        assert!(graph.is_mutually_interlocked(0, 2));
        // watchtower_archer (1) covers both ground sentries (0 and 2)
        assert!(graph.observers_covering(0).contains(&1));
        assert!(graph.observers_covering(2).contains(&1));
        assert!(graph.coverage_edges.len() >= 4);

        // Blind-spot ratio should reflect real stealth pockets (neither 0% nor 100%)
        assert!(
            graph.blind_spot_ratio_permille > 200 && graph.blind_spot_ratio_permille < 950,
            "unexpected blind-spot ratio: {} permille",
            graph.blind_spot_ratio_permille
        );

        // Roof cutaway zero-light-leak masks: floor 0 opaque, floor 1 cutaway with GI/shadow preserved!
        assert_eq!(
            graph.mask_for_floor(0),
            GeometryVisibilityMask::STANDARD_OPAQUE
        );
        assert_eq!(
            graph.mask_for_floor(1),
            GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK
        );
    }
}
