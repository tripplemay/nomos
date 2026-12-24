//! Two-stage deterministic topological solver for relational `PlacementExpr` constraints.

use std::collections::{BTreeMap, BTreeSet};

use glam::I64Vec3;
use nomos_core::{math::DetMath, CellId, WorldPos, MICROMETERS_PER_METER};
use serde::{Deserialize, Serialize};

use crate::prefab::{BoundsUm, PrefabCatalog, PrefabColliderSpec};
use crate::{
    EntityIrNode, FacingTarget, IrValue, PlacementExpr, PrefabRef, ResolvedPlacement, WorldIrError,
};

/// `π` in microradians (`3,141,593`).
pub const PI_MICRO_RAD: i64 = 3_141_593;

/// `2π` in microradians (`6,283,185`).
pub const TAU_MICRO_RAD: i64 = 6_283_185;

/// Wraps an arbitrary microradian yaw angle cleanly into `(-PI_MICRO_RAD, PI_MICRO_RAD]`.
#[inline]
pub const fn normalize_yaw_micro_rad(yaw_micro_rad: i64) -> i32 {
    let mut y = yaw_micro_rad % TAU_MICRO_RAD;
    if y > PI_MICRO_RAD {
        y -= TAU_MICRO_RAD;
    } else if y <= -PI_MICRO_RAD {
        y += TAU_MICRO_RAD;
    }
    y as i32
}

/// Rotates a micrometer local offset around `+Y` by `yaw_micro_rad` using software `libm`.
///
/// Right-Handed `Y-Up, -Z Forward` convention: rotating Forward `(0, 0, -1)` by `+π/2`
/// yields West `(-1, 0, 0)`.
#[inline]
pub fn rotate_xz_um_by_yaw(local_um: [i64; 3], yaw_micro_rad: i32) -> [i64; 3] {
    let (s, c) = DetMath::sin_cos_f64((yaw_micro_rad as f64) * 1e-6_f64);
    let x = local_um[0] as f64;
    let z = local_um[2] as f64;
    let rx = DetMath::round_f64(x * c + z * s) as i64;
    let rz = DetMath::round_f64(-x * s + z * c) as i64;
    [rx, local_um[1], rz]
}

/// Fully resolved entity record written to `.resolved.ron` lockfiles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedEntityRecord {
    pub id: String,
    pub prefab: PrefabRef,
    pub world_pos: WorldPos,
    pub cell_id: CellId,
    pub yaw_micro_rad: i32,
    pub bounds_um: BoundsUm,
    pub merged_fields: BTreeMap<String, IrValue>,
    pub collider: Option<PrefabColliderSpec>,
}

fn collect_placement_deps<'a>(
    expr: &'a PlacementExpr,
    all_deps: &mut BTreeSet<&'a str>,
    structural_parents: &mut BTreeSet<&'a str>,
) {
    match expr {
        PlacementExpr::BevGrid { .. } | PlacementExpr::OnFloor { .. } => {}
        PlacementExpr::SnapToSocket { target_entity, .. } => {
            all_deps.insert(target_entity.as_str());
            structural_parents.insert(target_entity.as_str());
        }
        PlacementExpr::OnTopOf { support_entity, .. } => {
            all_deps.insert(support_entity.as_str());
            structural_parents.insert(support_entity.as_str());
        }
        PlacementExpr::FlushAgainst { wall_entity, .. } => {
            all_deps.insert(wall_entity.as_str());
            structural_parents.insert(wall_entity.as_str());
        }
        PlacementExpr::Facing { base, target } => {
            collect_placement_deps(base, all_deps, structural_parents);
            if let FacingTarget::LookAtEntity(other_id) = target {
                all_deps.insert(other_id.as_str());
            }
        }
        PlacementExpr::KeepClearWalkway { base, .. } => {
            collect_placement_deps(base, all_deps, structural_parents);
        }
    }
}

fn extract_walkway_clearance(expr: &PlacementExpr) -> Option<i64> {
    match expr {
        PlacementExpr::KeepClearWalkway {
            base,
            min_clearance_um,
        } => {
            let inner = extract_walkway_clearance(base);
            Some(inner.map_or(*min_clearance_um, |v| v.max(*min_clearance_um)))
        }
        PlacementExpr::Facing { base, .. } => extract_walkway_clearance(base),
        PlacementExpr::BevGrid { .. }
        | PlacementExpr::SnapToSocket { .. }
        | PlacementExpr::OnFloor { .. }
        | PlacementExpr::OnTopOf { .. }
        | PlacementExpr::FlushAgainst { .. } => None,
    }
}

struct TopoPlan<'a> {
    order: Vec<usize>,
    structural_ancestors: BTreeMap<&'a str, BTreeSet<&'a str>>,
}

fn build_topological_plan(entities: &[EntityIrNode]) -> Result<TopoPlan<'_>, WorldIrError> {
    let mut index_by_id: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, node) in entities.iter().enumerate() {
        if !node.prefab.is_valid_cas() {
            return Err(WorldIrError::InvalidPrefabUri(node.prefab.0.clone()));
        }
        if index_by_id.insert(node.id.as_str(), idx).is_some() {
            return Err(WorldIrError::DuplicateEntityId(node.id.clone()));
        }
    }

    let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut direct_parents: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();

    for node in entities {
        let mut deps = BTreeSet::new();
        let mut parents = BTreeSet::new();
        collect_placement_deps(&node.placement, &mut deps, &mut parents);
        for &dep in &deps {
            if !index_by_id.contains_key(dep) {
                return Err(WorldIrError::UnknownTargetEntity(dep.to_owned()));
            }
            dependents
                .entry(dep)
                .or_default()
                .push(node.id.as_str());
        }
        in_degree.insert(node.id.as_str(), deps.len());
        direct_parents.insert(node.id.as_str(), parents);
    }

    let mut ready: BTreeSet<&str> = in_degree
        .iter()
        .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
        .collect();
    let mut order = Vec::with_capacity(entities.len());

    while let Some(id) = ready.pop_first() {
        order.push(index_by_id[id]);
        if let Some(children) = dependents.get(id) {
            for &child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(child);
                    }
                }
            }
        }
    }

    if order.len() != entities.len() {
        let remaining: Vec<String> = in_degree
            .into_iter()
            .filter_map(|(id, deg)| (deg > 0).then_some(id.to_owned()))
            .collect();
        return Err(WorldIrError::CyclicPlacementDependency(remaining));
    }

    // Build transitive structural ancestors in topological order (excludes LookAtEntity).
    let mut structural_ancestors: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for &idx in &order {
        let id = entities[idx].id.as_str();
        let mut ancestors = BTreeSet::new();
        if let Some(parents) = direct_parents.get(id) {
            for &parent in parents {
                ancestors.insert(parent);
                if let Some(parent_anc) = structural_ancestors.get(parent) {
                    ancestors.extend(parent_anc.iter().copied());
                }
            }
        }
        structural_ancestors.insert(id, ancestors);
    }

    Ok(TopoPlan {
        order,
        structural_ancestors,
    })
}

fn checked_add_um(entity_id: &str, a: WorldPos, b: [i64; 3]) -> Result<WorldPos, WorldIrError> {
    a.checked_translate(I64Vec3::new(b[0], b[1], b[2]))
        .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))
}

fn checked_sub_um(entity_id: &str, a: WorldPos, b: [i64; 3]) -> Result<WorldPos, WorldIrError> {
    let neg_x = b[0]
        .checked_neg()
        .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
    let neg_y = b[1]
        .checked_neg()
        .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
    let neg_z = b[2]
        .checked_neg()
        .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
    a.checked_translate(I64Vec3::new(neg_x, neg_y, neg_z))
        .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))
}

fn resolve_facing_yaw(
    entity_id: &str,
    base_pos: WorldPos,
    target: &FacingTarget,
    resolved: &BTreeMap<String, ResolvedEntityRecord>,
) -> Result<i32, WorldIrError> {
    match target {
        FacingTarget::Cardinal(dir) => Ok(dir.to_yaw_micro_rad()),
        FacingTarget::YawMillidegrees(mdeg) => {
            // 1 degree = 17,453.2925199... μrad -> deterministic integer approximation
            let raw = (i64::from(*mdeg) * 17_453_293) / 1_000_000;
            Ok(normalize_yaw_micro_rad(raw))
        }
        FacingTarget::LookAtEntity(other_id) => {
            let other = resolved
                .get(other_id)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(other_id.clone()))?;
            let [dx, _, dz] = other.world_pos.delta_um_i128(base_pos);
            // Right-Handed Y-Up -Z Forward: forward is (dx=0, dz=-1) -> atan2(-dx, -dz)
            let rad = DetMath::atan2_f64(-(dx as f64), -(dz as f64));
            Ok(normalize_yaw_micro_rad(
                DetMath::round_f64(rad * 1_000_000.0) as i64,
            ))
        }
    }
    .map_err(|e| match e {
        WorldIrError::UnknownTargetEntity(_) => e,
        _ => WorldIrError::CoordinateOverflow(entity_id.to_owned()),
    })
}

fn resolve_expr_with_optional_catalog(
    node: &EntityIrNode,
    expr: &PlacementExpr,
    self_bounds: BoundsUm,
    catalog: Option<&PrefabCatalog>,
    resolved: &BTreeMap<String, ResolvedEntityRecord>,
) -> Result<(WorldPos, i32), WorldIrError> {
    let entity_id = node.id.as_str();
    match expr {
        PlacementExpr::BevGrid {
            cell_x,
            cell_z,
            grid_step_um,
            elevation_um,
        } => {
            if *grid_step_um <= 0 {
                return Err(WorldIrError::InvalidGridStep(*grid_step_um));
            }
            let x = i64::from(*cell_x)
                .checked_mul(*grid_step_um)
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            let z = i64::from(*cell_z)
                .checked_mul(*grid_step_um)
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            let y = elevation_um
                .checked_sub(self_bounds.min_um[1])
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            Ok((WorldPos::from_micrometers(x, y, z), 0))
        }
        PlacementExpr::OnFloor {
            x_um,
            z_um,
            floor_elevation_um,
        } => {
            let y = floor_elevation_um
                .checked_sub(self_bounds.min_um[1])
                .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
            Ok((WorldPos::from_micrometers(*x_um, y, *z_um), 0))
        }
        PlacementExpr::SnapToSocket {
            target_entity,
            target_socket,
            self_socket,
        } => {
            let target = resolved
                .get(target_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(target_entity.clone()))?;
            if let Some(cat) = catalog {
                let target_def = cat
                    .get(&target.prefab)
                    .ok_or_else(|| WorldIrError::UnknownPrefab(target.prefab.0.clone()))?;
                let self_def = cat
                    .get(&node.prefab)
                    .ok_or_else(|| WorldIrError::UnknownPrefab(node.prefab.0.clone()))?;
                let t_sock = target_def.sockets.get(target_socket).ok_or_else(|| {
                    WorldIrError::UnknownSocket {
                        entity_id: target.id.clone(),
                        prefab: target.prefab.0.clone(),
                        socket: target_socket.clone(),
                    }
                })?;
                let s_sock = self_def.sockets.get(self_socket).ok_or_else(|| {
                    WorldIrError::UnknownSocket {
                        entity_id: node.id.clone(),
                        prefab: node.prefab.0.clone(),
                        socket: self_socket.clone(),
                    }
                })?;

                let t_rot = rotate_xz_um_by_yaw(t_sock.local_offset_um, target.yaw_micro_rad);
                let socket_world = checked_add_um(entity_id, target.world_pos, t_rot)?;
                let self_yaw = normalize_yaw_micro_rad(
                    i64::from(target.yaw_micro_rad) + i64::from(t_sock.local_yaw_micro_rad)
                        - i64::from(s_sock.local_yaw_micro_rad),
                );
                let s_rot = rotate_xz_um_by_yaw(s_sock.local_offset_um, self_yaw);
                let self_pos = checked_sub_um(entity_id, socket_world, s_rot)?;
                Ok((self_pos, self_yaw))
            } else {
                Ok((target.world_pos, target.yaw_micro_rad))
            }
        }
        PlacementExpr::OnTopOf {
            support_entity,
            offset_x_um,
            offset_z_um,
        } => {
            let support = resolved
                .get(support_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(support_entity.clone()))?;
            if catalog.is_some() {
                let support_top_y = support
                    .world_pos
                    .0
                    .y
                    .checked_add(support.bounds_um.max_um[1])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let y = support_top_y
                    .checked_sub(self_bounds.min_um[1])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let rot_xz = rotate_xz_um_by_yaw(
                    [*offset_x_um, 0, *offset_z_um],
                    support.yaw_micro_rad,
                );
                let x = support
                    .world_pos
                    .0
                    .x
                    .checked_add(rot_xz[0])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let z = support
                    .world_pos
                    .0
                    .z
                    .checked_add(rot_xz[2])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                Ok((WorldPos::from_micrometers(x, y, z), support.yaw_micro_rad))
            } else {
                let pos = checked_add_um(
                    entity_id,
                    support.world_pos,
                    [*offset_x_um, MICROMETERS_PER_METER, *offset_z_um],
                )?;
                Ok((pos, support.yaw_micro_rad))
            }
        }
        PlacementExpr::FlushAgainst {
            wall_entity,
            lateral_offset_um,
            clearance_um,
        } => {
            let wall = resolved
                .get(wall_entity)
                .ok_or_else(|| WorldIrError::UnknownTargetEntity(wall_entity.clone()))?;
            if catalog.is_some() {
                let self_neg_z = self_bounds
                    .min_um[2]
                    .checked_neg()
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?
                    .max(0);
                let outward_z = wall
                    .bounds_um
                    .max_um[2]
                    .checked_add(self_neg_z)
                    .and_then(|v| v.checked_add(*clearance_um))
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let rot = rotate_xz_um_by_yaw(
                    [*lateral_offset_um, 0, outward_z],
                    wall.yaw_micro_rad,
                );
                let x = wall
                    .world_pos
                    .0
                    .x
                    .checked_add(rot[0])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let y = wall
                    .world_pos
                    .0
                    .y
                    .checked_add(wall.bounds_um.min_um[1])
                    .and_then(|v| v.checked_sub(self_bounds.min_um[1]))
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                let z = wall
                    .world_pos
                    .0
                    .z
                    .checked_add(rot[2])
                    .ok_or_else(|| WorldIrError::CoordinateOverflow(entity_id.to_owned()))?;
                Ok((WorldPos::from_micrometers(x, y, z), wall.yaw_micro_rad))
            } else {
                let pos =
                    checked_add_um(entity_id, wall.world_pos, [*lateral_offset_um, 0, *clearance_um])?;
                Ok((pos, wall.yaw_micro_rad))
            }
        }
        PlacementExpr::Facing { base, target } => {
            let (base_pos, _) = resolve_expr_with_optional_catalog(
                node,
                base,
                self_bounds,
                catalog,
                resolved,
            )?;
            let yaw = resolve_facing_yaw(entity_id, base_pos, target, resolved)?;
            Ok((base_pos, yaw))
        }
        PlacementExpr::KeepClearWalkway { base, .. } => {
            resolve_expr_with_optional_catalog(node, base, self_bounds, catalog, resolved)
        }
    }
}

#[derive(Clone, Copy)]
struct WorldAabbI128 {
    min_x: i128,
    max_x: i128,
    min_y: i128,
    max_y: i128,
    min_z: i128,
    max_z: i128,
}

impl WorldAabbI128 {
    fn from_record(rec: &ResolvedEntityRecord) -> Self {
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

        Self {
            min_x,
            max_x,
            min_y: wy + i128::from(min_y_l),
            max_y: wy + i128::from(max_y_l),
            min_z,
            max_z,
        }
    }

    fn expand_xz(self, margin_um: i128) -> Self {
        Self {
            min_x: self.min_x - margin_um,
            max_x: self.max_x + margin_um,
            min_y: self.min_y,
            max_y: self.max_y,
            min_z: self.min_z - margin_um,
            max_z: self.max_z + margin_um,
        }
    }

    fn overlaps_strict(self, other: Self) -> bool {
        self.min_x < other.max_x
            && self.max_x > other.min_x
            && self.min_y < other.max_y
            && self.max_y > other.min_y
            && self.min_z < other.max_z
            && self.max_z > other.min_z
    }
}

/// Resolves entities topologically WITHOUT a [`PrefabCatalog`] (legacy lightweight mode).
pub fn resolve_entities_without_catalog(
    entities: &[EntityIrNode],
) -> Result<Vec<ResolvedPlacement>, WorldIrError> {
    let plan = build_topological_plan(entities)?;
    let mut resolved_map: BTreeMap<String, ResolvedEntityRecord> = BTreeMap::new();

    for idx in plan.order {
        let node = &entities[idx];
        let (world_pos, yaw_micro_rad) = resolve_expr_with_optional_catalog(
            node,
            &node.placement,
            BoundsUm::default(),
            None,
            &resolved_map,
        )?;
        let record = ResolvedEntityRecord {
            id: node.id.clone(),
            prefab: node.prefab.clone(),
            world_pos,
            cell_id: world_pos.cell_id(),
            yaw_micro_rad,
            bounds_um: BoundsUm::default(),
            merged_fields: node.overrides.clone(),
            collider: None,
        };
        resolved_map.insert(node.id.clone(), record);
    }

    Ok(entities
        .iter()
        .map(|node| {
            let rec = &resolved_map[&node.id];
            ResolvedPlacement {
                id: rec.id.clone(),
                world_pos: rec.world_pos,
                yaw_micro_rad: rec.yaw_micro_rad,
            }
        })
        .collect())
}

/// Two-stage deterministic topological solver backed by a [`PrefabCatalog`]:
/// 1. Stage 1 resolves all `PlacementExpr` constraints in deterministic Kahn topological order.
/// 2. Stage 2 validates every `KeepClearWalkway` corridor against yaw-rotated entity AABBs.
pub fn resolve_entities_with_catalog(
    entities: &[EntityIrNode],
    catalog: &PrefabCatalog,
) -> Result<Vec<ResolvedEntityRecord>, WorldIrError> {
    let plan = build_topological_plan(entities)?;
    let mut resolved_map: BTreeMap<String, ResolvedEntityRecord> = BTreeMap::new();
    let mut walkway_checks: Vec<(&str, i64)> = Vec::new();

    // Stage 1: Topological constraint resolution + differential override merging.
    for idx in plan.order {
        let node = &entities[idx];
        let prefab = catalog
            .get(&node.prefab)
            .ok_or_else(|| WorldIrError::UnknownPrefab(node.prefab.0.clone()))?;
        let merged_fields = catalog.resolve_overrides(&node.prefab, &node.overrides)?;
        let (world_pos, yaw_micro_rad) = resolve_expr_with_optional_catalog(
            node,
            &node.placement,
            prefab.bounds_um,
            Some(catalog),
            &resolved_map,
        )?;
        if let Some(clearance) = extract_walkway_clearance(&node.placement) {
            if clearance > 0 {
                walkway_checks.push((node.id.as_str(), clearance));
            }
        }
        let record = ResolvedEntityRecord {
            id: node.id.clone(),
            prefab: node.prefab.clone(),
            world_pos,
            cell_id: world_pos.cell_id(),
            yaw_micro_rad,
            bounds_um: prefab.bounds_um,
            merged_fields,
            collider: prefab.collider,
        };
        resolved_map.insert(node.id.clone(), record);
    }

    // Stage 2: Deterministic KeepClearWalkway clearance validation.
    let mut aabbs: BTreeMap<&str, WorldAabbI128> = BTreeMap::new();
    for (id, rec) in &resolved_map {
        if !rec.bounds_um.is_zero_volume() {
            aabbs.insert(id.as_str(), WorldAabbI128::from_record(rec));
        }
    }

    for (walkway_id, min_clearance_um) in walkway_checks {
        let Some(&base_aabb) = aabbs.get(walkway_id) else {
            continue;
        };
        let expanded = base_aabb.expand_xz(i128::from(min_clearance_um));
        let self_ancestors = &plan.structural_ancestors[walkway_id];

        for (&other_id, &other_aabb) in &aabbs {
            if other_id == walkway_id {
                continue;
            }
            if self_ancestors.contains(other_id)
                || plan.structural_ancestors[other_id].contains(walkway_id)
            {
                continue;
            }
            if expanded.overlaps_strict(other_aabb) {
                return Err(WorldIrError::WalkwayClearanceViolation {
                    entity_id: walkway_id.to_owned(),
                    obstructing_entity_id: other_id.to_owned(),
                    min_clearance_um,
                });
            }
        }
    }

    Ok(entities
        .iter()
        .map(|node| resolved_map[&node.id].clone())
        .collect())
}
