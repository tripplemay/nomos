//! Spacebar-Pause Mouse Raycast Selection Bridge.
//!
//! Unprojects viewport pixel coordinates `(pixel_x, pixel_y)` into a deterministic camera-relative
//! ray (using [`DetMath::tan_f32`] and [`DetMath::sqrt_f32`] — zero platform intrinsics), performs
//! slab AABB intersection against every entity in a [`ResolvedSceneLockfile`], selects the closest
//! positive hit deterministically by `(t_near, som_badge_id)`, and reconstructs the authoritative
//! micrometer [`WorldPos`] via [`WorldPos::from_region_relative_meters_f64`].

use glam::{DVec3, Vec3, Vec4};
use nomos_core::{math::DetMath, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::EntityId;
use nomos_rhi::{look_at_rh_deterministic, perspective_rh_zero_to_one};
use nomos_world_ir::ResolvedSceneLockfile;

use crate::anomaly::WorldAabbUm;
use crate::DirectorSpatialAnchor;

/// Default perspective near plane in meters (matches `nomos_rhi::SceneRenderSnapshot`).
pub const DEFAULT_PERSPECTIVE_Z_NEAR: f32 = 0.2;

/// Default perspective far plane in meters (matches `nomos_rhi::SceneRenderSnapshot`).
pub const DEFAULT_PERSPECTIVE_Z_FAR: f32 = 200.0;

#[inline]
pub(crate) fn normalize_det_vec3(v: Vec3) -> Vec3 {
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    let inv = 1.0_f32 / DetMath::sqrt_f32(len_sq.max(1e-12));
    Vec3::new(
        DetMath::canonicalize_f32(v.x * inv),
        DetMath::canonicalize_f32(v.y * inv),
        DetMath::canonicalize_f32(v.z * inv),
    )
}

/// Deterministic camera-relative orthonormal basis `(right, up, forward)` matching
/// [`nomos_rhi::look_at_rh_deterministic`].
pub(crate) fn camera_basis_deterministic(
    camera_origin: WorldPos,
    camera_target: WorldPos,
) -> (Vec3, Vec3, Vec3) {
    let target_rel = camera_target.camera_relative_meters_f32(camera_origin);
    let f = normalize_det_vec3(target_rel);
    let cross_y = f.cross(Vec3::Y);
    let up_ref = if cross_y.length_squared() > 1e-8 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let s = normalize_det_vec3(f.cross(up_ref));
    let u = s.cross(f);
    (s, u, f)
}

/// Projects an authoritative [`WorldPos`] into framebuffer pixel coordinates `(px, py, ndc_z)`
/// using the exact camera-relative `view_proj` pipeline shared with `nomos_rhi`.
///
/// Returns `None` if the point lies behind the camera or outside `[0.0, 1.0]` clip depth.
pub fn project_world_pos_to_pixel(
    world_pos: WorldPos,
    camera_origin: WorldPos,
    camera_target: WorldPos,
    fov_y_rad: f32,
    width: u32,
    height: u32,
) -> Option<(f32, f32, f32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let target_rel = camera_target.camera_relative_meters_f32(camera_origin);
    let view = look_at_rh_deterministic(Vec3::ZERO, target_rel, Vec3::Y);
    let aspect = (width as f32) / (height as f32);
    let proj = perspective_rh_zero_to_one(
        fov_y_rad,
        aspect,
        DEFAULT_PERSPECTIVE_Z_NEAR,
        DEFAULT_PERSPECTIVE_Z_FAR,
    );
    let view_proj = proj * view;

    let p_rel = world_pos.camera_relative_meters_f32(camera_origin);
    let clip = view_proj * Vec4::new(p_rel.x, p_rel.y, p_rel.z, 1.0);
    if clip.w <= 1e-6 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    let ndc_z = clip.z / clip.w;
    if !(0.0..=1.0).contains(&ndc_z) {
        return None;
    }
    let px = (ndc_x * 0.5 + 0.5) * (width as f32);
    let py = (0.5 - ndc_y * 0.5) * (height as f32);
    Some((
        DetMath::canonicalize_f32(px),
        DetMath::canonicalize_f32(py),
        DetMath::canonicalize_f32(ndc_z),
    ))
}

/// Unprojects viewport pixel `(pixel_x, pixel_y)` into a unit camera-relative ray direction using
/// strictly deterministic software math (`DetMath::tan_f32`, `DetMath::sqrt_f32`).
pub fn unproject_pixel_ray_dir(
    camera_origin: WorldPos,
    camera_target: WorldPos,
    fov_y_rad: f32,
    width: u32,
    height: u32,
    pixel_x: f32,
    pixel_y: f32,
) -> Option<Vec3> {
    if width == 0 || height == 0 || !pixel_x.is_finite() || !pixel_y.is_finite() {
        return None;
    }
    let aspect = (width as f32) / (height as f32);
    let half_tan = DetMath::tan_f32(fov_y_rad * 0.5_f32);
    if !half_tan.is_finite() || half_tan <= 1e-6 {
        return None;
    }
    let ndc_x = (pixel_x / (width as f32)) * 2.0_f32 - 1.0_f32;
    let ndc_y = 1.0_f32 - (pixel_y / (height as f32)) * 2.0_f32;

    let (right, up, forward) = camera_basis_deterministic(camera_origin, camera_target);
    let view_x = ndc_x * aspect * half_tan;
    let view_y = ndc_y * half_tan;
    let raw_dir = right * view_x + up * view_y + forward;
    Some(normalize_det_vec3(raw_dir))
}

#[inline]
fn i128_um_to_meters_f32(delta_um: i128) -> f32 {
    const M_UM: i128 = MICROMETERS_PER_METER as i128;
    let whole_m = (delta_um / M_UM) as f64;
    let sub_um = (delta_um % M_UM) as f64;
    DetMath::canonicalize_f32((whole_m + sub_um / 1_000_000.0) as f32)
}

/// Camera-origin ray (`O = 0`, unit direction `ray_dir`) vs camera-relative AABB slab test.
/// Returns the closest non-negative hit distance `t_near` in meters.
fn intersect_ray_aabb_slab(ray_dir: Vec3, aabb_min: Vec3, aabb_max: Vec3) -> Option<f32> {
    let mut t_near = 0.0_f32;
    let mut t_far = f32::INFINITY;

    let dirs = [ray_dir.x, ray_dir.y, ray_dir.z];
    let mins = [aabb_min.x, aabb_min.y, aabb_min.z];
    let maxs = [aabb_max.x, aabb_max.y, aabb_max.z];

    for axis in 0..3 {
        let d = dirs[axis];
        if d.abs() < 1e-9_f32 {
            if 0.0 < mins[axis] || 0.0 > maxs[axis] {
                return None;
            }
        } else {
            let inv_d = 1.0_f32 / d;
            let t0 = mins[axis] * inv_d;
            let t1 = maxs[axis] * inv_d;
            let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            t_near = t_near.max(lo);
            t_far = t_far.min(hi);
            if t_far < t_near {
                return None;
            }
        }
    }

    if t_far >= 0.0 && t_near.is_finite() {
        Some(DetMath::canonicalize_f32(t_near))
    } else {
        None
    }
}

/// Performs deterministic Spacebar-pause mouse raycast entity selection against `lockfile`.
///
/// Selects the closest positive AABB intersection ordered by `(t_near, som_badge_id)` and
/// reconstructs the exact micrometer [`WorldPos`] via [`WorldPos::from_region_relative_meters_f64`].
#[allow(clippy::too_many_arguments)]
pub fn raycast_select_entity(
    lockfile: &ResolvedSceneLockfile,
    camera_origin: WorldPos,
    camera_target: WorldPos,
    fov_y_rad: f32,
    width: u32,
    height: u32,
    pixel_x: f32,
    pixel_y: f32,
    paused_at_tick: Tick,
    director_note: impl Into<String>,
) -> Option<DirectorSpatialAnchor> {
    let ray_dir = unproject_pixel_ray_dir(
        camera_origin,
        camera_target,
        fov_y_rad,
        width,
        height,
        pixel_x,
        pixel_y,
    )?;

    let cam_um = [
        i128::from(camera_origin.0.x),
        i128::from(camera_origin.0.y),
        i128::from(camera_origin.0.z),
    ];

    let mut best: Option<(f32, u32, EntityId, WorldAabbUm)> = None;

    for (idx, rec) in lockfile.entities.iter().enumerate() {
        if rec.bounds_um.is_zero_volume() {
            continue;
        }
        let world_aabb = WorldAabbUm::from_record(rec);
        if world_aabb.is_zero_volume() {
            continue;
        }

        let min_rel = Vec3::new(
            i128_um_to_meters_f32(world_aabb.min_um[0] - cam_um[0]),
            i128_um_to_meters_f32(world_aabb.min_um[1] - cam_um[1]),
            i128_um_to_meters_f32(world_aabb.min_um[2] - cam_um[2]),
        );
        let max_rel = Vec3::new(
            i128_um_to_meters_f32(world_aabb.max_um[0] - cam_um[0]),
            i128_um_to_meters_f32(world_aabb.max_um[1] - cam_um[1]),
            i128_um_to_meters_f32(world_aabb.max_um[2] - cam_um[2]),
        );

        let Some(t_near) = intersect_ray_aabb_slab(ray_dir, min_rel, max_rel) else {
            continue;
        };

        let badge_id = (idx as u32) + 1;
        let entity_id = EntityId::new(idx as u32, 1);
        let is_better = match best {
            None => true,
            Some((best_t, best_badge, _, _)) => t_near
                .total_cmp(&best_t)
                .then_with(|| badge_id.cmp(&best_badge))
                .is_lt(),
        };
        if is_better {
            best = Some((t_near, badge_id, entity_id, world_aabb));
        }
    }

    let (t_hit, selected_som_badge_id, selected_entity, hit_aabb) = best?;
    let local_hit_m = DVec3::new(
        f64::from(ray_dir.x) * f64::from(t_hit),
        f64::from(ray_dir.y) * f64::from(t_hit),
        f64::from(ray_dir.z) * f64::from(t_hit),
    );
    let raw_hit = WorldPos::from_region_relative_meters_f64(camera_origin, local_hit_m)?;

    // Clamp sub-millimeter f32 slab boundary rounding strictly onto the exact integer AABB face.
    let clamp_axis = |v: i64, lo: i128, hi: i128| -> i64 {
        let clamped = i128::from(v).clamp(lo, hi);
        clamped.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    };
    let hit_world_pos = WorldPos::from_micrometers(
        clamp_axis(raw_hit.0.x, hit_aabb.min_um[0], hit_aabb.max_um[0]),
        clamp_axis(raw_hit.0.y, hit_aabb.min_um[1], hit_aabb.max_um[1]),
        clamp_axis(raw_hit.0.z, hit_aabb.min_um[2], hit_aabb.max_um[2]),
    );

    Some(DirectorSpatialAnchor {
        paused_at_tick,
        selected_som_badge_id,
        selected_entity,
        hit_world_pos,
        director_note: director_note.into(),
    })
}
