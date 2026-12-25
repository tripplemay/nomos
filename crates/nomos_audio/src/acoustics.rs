//! Physical acoustic occlusion and doorway/window diffraction solver backed by Jolt BVH.
//!
//! Casts strictly deterministic rays via [`nomos_physics::JoltPhysicsWorld::cast_ray_deterministic`]
//! using `i128` relative displacements (`WorldPos::camera_relative_meters_f32`) and software
//! [`nomos_core::math::DetMath`] attenuation so Native and `wasm32-unknown-unknown` match bit-for-bit.

use std::collections::BTreeSet;

use glam::{DVec3, Vec3};
use nomos_core::math::DetMath;
use nomos_core::WorldPos;
use nomos_physics::{BodyId, JoltPhysicsWorld};
use serde::{Deserialize, Serialize};

use crate::{AcousticOcclusionSample, AudioError};

/// Acoustic doorway or window portal linking spaces for two-leg diffraction propagation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcousticPortal {
    pub portal_id: String,
    /// Authoritative micrometer world position at the center of the doorway/window opening.
    pub position: WorldPos,
    /// Aperture openness factor in permille (`0` = shut tight, `1000` = fully open doorway).
    pub openness_permille: u16,
    /// Physical aperture width in micrometers (e.g. `1_200_000` = `1.2 m` doorway).
    pub aperture_width_um: i64,
}

/// Tuning parameters for [`AcousticPropagationEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticConfig {
    /// Occlusion added per distinct solid collider intersected along a ray (`0..=1000`).
    /// Default `650`: 1 solid wall produces heavy occlusion (`650`), 2+ walls fully block (`1000`).
    pub occlusion_per_obstacle_permille: u16,
    /// Exponential path-detour attenuation coefficient per extra meter (`exp(-k * detour_m)`).
    pub detour_attenuation_per_m: f64,
    /// Reference doorway width in meters achieving `1.0` aperture coupling (default `1.0 m`).
    pub reference_aperture_m: f64,
}

impl Default for AcousticConfig {
    fn default() -> Self {
        Self {
            occlusion_per_obstacle_permille: 650,
            detour_attenuation_per_m: 0.12,
            reference_aperture_m: 1.0,
        }
    }
}

/// Stateless deterministic Jolt BVH acoustic occlusion & doorway diffraction solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcousticPropagationEngine;

impl AcousticPropagationEngine {
    /// Evaluates physical direct-path occlusion and two-leg doorway/window diffraction using
    /// default [`AcousticConfig`] parameters.
    pub fn evaluate_sample(
        physics: &JoltPhysicsWorld,
        listener: WorldPos,
        emitter: WorldPos,
        portals: &[AcousticPortal],
    ) -> Result<AcousticOcclusionSample, AudioError> {
        Self::evaluate_sample_with_config(
            physics,
            listener,
            emitter,
            portals,
            &AcousticConfig::default(),
        )
    }

    /// Evaluates physical direct-path occlusion and two-leg doorway/window diffraction with
    /// explicit [`AcousticConfig`] tuning.
    pub fn evaluate_sample_with_config(
        physics: &JoltPhysicsWorld,
        listener: WorldPos,
        emitter: WorldPos,
        portals: &[AcousticPortal],
        config: &AcousticConfig,
    ) -> Result<AcousticOcclusionSample, AudioError> {
        if config.occlusion_per_obstacle_permille == 0 || config.occlusion_per_obstacle_permille > 1000 {
            return Err(AudioError::InvalidAcousticConfig(
                "occlusion_per_obstacle_permille must be in 1..=1000".to_owned(),
            ));
        }
        if !config.detour_attenuation_per_m.is_finite() || config.detour_attenuation_per_m < 0.0 {
            return Err(AudioError::InvalidAcousticConfig(
                "detour_attenuation_per_m must be finite and >= 0".to_owned(),
            ));
        }
        if !config.reference_aperture_m.is_finite() || config.reference_aperture_m <= 0.0 {
            return Err(AudioError::InvalidAcousticConfig(
                "reference_aperture_m must be finite and > 0".to_owned(),
            ));
        }

        let direct_dist_m = deterministic_distance_m(listener, emitter);
        let direct_hits = count_segment_obstacles(physics, listener, emitter)?;
        let direct_occlusion_permille =
            scale_hits_to_occlusion(direct_hits, config.occlusion_per_obstacle_permille);

        let mut best_diffraction_permille = 0_u16;
        for portal in portals {
            if portal.openness_permille == 0 || portal.aperture_width_um <= 0 {
                continue;
            }
            let leg1_hits = count_segment_obstacles(physics, listener, portal.position)?;
            let leg2_hits = count_segment_obstacles(physics, portal.position, emitter)?;
            let leg_occlusion = scale_hits_to_occlusion(
                leg1_hits.saturating_add(leg2_hits),
                config.occlusion_per_obstacle_permille,
            );
            let leg_transmission = f64::from(1000_u16.saturating_sub(leg_occlusion)) / 1000.0;
            if leg_transmission <= 0.0 {
                continue;
            }

            let leg1_dist_m = deterministic_distance_m(listener, portal.position);
            let leg2_dist_m = deterministic_distance_m(portal.position, emitter);
            let detour_m = ((leg1_dist_m + leg2_dist_m) - direct_dist_m).max(0.0);
            let detour_decay = DetMath::exp_f64(-config.detour_attenuation_per_m * detour_m);

            let openness = f64::from(portal.openness_permille.min(1000)) / 1000.0;
            let aperture_m = (portal.aperture_width_um as f64) / 1_000_000.0;
            let aperture_coupling = (aperture_m / config.reference_aperture_m).clamp(0.25, 1.0);

            let combined = leg_transmission * openness * aperture_coupling * detour_decay;
            let permille =
                DetMath::round_f64((combined * 1000.0).clamp(0.0, 1000.0)) as u16;
            if permille > best_diffraction_permille {
                best_diffraction_permille = permille;
            }
        }

        Ok(AcousticOcclusionSample {
            emitter_pos: emitter,
            direct_occlusion_permille,
            diffraction_gain_permille: best_diffraction_permille,
        })
    }
}

/// Computes deterministic Euclidean distance in meters between two [`WorldPos`] coordinates
/// via `i128` relative subtraction and software [`DetMath::sqrt_f64`].
#[inline]
fn deterministic_distance_m(a: WorldPos, b: WorldPos) -> f64 {
    let d: DVec3 = b.region_relative_meters_f64(a);
    DetMath::sqrt_f64(d.x * d.x + d.y * d.y + d.z * d.z)
}

#[inline]
fn scale_hits_to_occlusion(hit_count: usize, per_obstacle_permille: u16) -> u16 {
    let scaled = (hit_count as u64).saturating_mul(u64::from(per_obstacle_permille));
    scaled.min(1000) as u16
}

/// Casts a deterministic ray between `from` and `to` through `JoltPhysicsWorld` and counts the
/// number of distinct solid obstacle bodies strictly intersecting the interior of the segment.
fn count_segment_obstacles(
    physics: &JoltPhysicsWorld,
    from: WorldPos,
    to: WorldPos,
) -> Result<usize, AudioError> {
    let dir_m: Vec3 = to.camera_relative_meters_f32(from);
    let len_sq = dir_m.x * dir_m.x + dir_m.y * dir_m.y + dir_m.z * dir_m.z;
    if len_sq < 1e-8_f32 {
        return Ok(0);
    }

    let hits = physics
        .cast_ray_deterministic(from, dir_m)
        .map_err(|e| AudioError::Physics(e.to_string()))?;

    let mut distinct_bodies: BTreeSet<BodyId> = BTreeSet::new();
    for hit in hits {
        if hit.hit_fraction > 0.001_f32 && hit.hit_fraction < 0.999_f32 {
            distinct_bodies.insert(hit.body_id);
        }
    }
    Ok(distinct_bodies.len())
}

#[cfg(test)]
mod tests {
    use glam::I64Vec3;
    use nomos_physics::{BodyCreateDesc, BodyMotionKind, ColliderShape, PhysicsStepConfig};

    use super::*;

    fn add_static_wall(
        phys: &mut JoltPhysicsWorld,
        center: WorldPos,
        half_extents_um: I64Vec3,
    ) {
        phys.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape: ColliderShape::Box { half_extents_um },
            position: center,
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.5,
            restitution: 0.0,
            allow_sleeping: true,
        })
        .unwrap();
    }

    #[test]
    fn live_jolt_clear_los_wall_occlusion_and_open_doorway_diffraction() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();

        let listener = WorldPos::from_meters_i64(0, 2, 4).unwrap();
        let emitter = WorldPos::from_meters_i64(0, 2, -4).unwrap();

        // 1. Open courtyard (no walls) -> 0 direct occlusion!
        phys.optimize_broad_phase();
        let clear = AcousticPropagationEngine::evaluate_sample(&phys, listener, emitter, &[])
            .unwrap();
        assert_eq!(clear.emitter_pos, emitter);
        assert_eq!(clear.direct_occlusion_permille, 0);
        assert_eq!(clear.diffraction_gain_permille, 0);
        assert_eq!(clear.effective_transmission_permille(), 1000);

        // 2. Place a solid wall spanning X in [-4m, +4m], Y in [0m, 4m], Z in [-0.25m, +0.25m]
        // leaving an open doorway gap on the east side at X = +5.0m!
        add_static_wall(
            &mut phys,
            WorldPos::from_meters_i64(0, 2, 0).unwrap(),
            I64Vec3::new(4_000_000, 2_000_000, 250_000),
        );
        // Add an east outer wall beyond the doorway (X in [+6m, +10m]) so the doorway is a real
        // 2m opening centered at X = +5m.
        add_static_wall(
            &mut phys,
            WorldPos::from_meters_i64(8, 2, 0).unwrap(),
            I64Vec3::new(2_000_000, 2_000_000, 250_000),
        );
        phys.optimize_broad_phase();

        // Without portals: solid wall produces high direct occlusion (650 permille) & 0 diffraction.
        let occluded = AcousticPropagationEngine::evaluate_sample(&phys, listener, emitter, &[])
            .unwrap();
        assert_eq!(occluded.direct_occlusion_permille, 650);
        assert_eq!(occluded.diffraction_gain_permille, 0);
        assert_eq!(occluded.effective_transmission_permille(), 350);

        // 3. Open doorway portal at (5m, 2m, 0m) provides a clear two-leg acoustic path around wall!
        // Direct distance = 8.0m; portal path = 2 * sqrt(5^2 + 4^2) = 2 * sqrt(41) ≈ 12.806m;
        // detour ≈ 4.806m -> exp(-0.12 * 4.806) ≈ 0.562 -> ~562 permille diffraction gain!
        let open_doorway = AcousticPortal {
            portal_id: "east_courtyard_doorway".to_owned(),
            position: WorldPos::from_meters_i64(5, 2, 0).unwrap(),
            openness_permille: 1000,
            aperture_width_um: 1_500_000,
        };
        let diffracted = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            core::slice::from_ref(&open_doorway),
        )
        .unwrap();
        assert_eq!(diffracted.direct_occlusion_permille, 650);
        assert!(
            diffracted.diffraction_gain_permille > 500,
            "open doorway should restore strong diffraction gain (>500), got {}",
            diffracted.diffraction_gain_permille
        );
        assert!(
            diffracted.effective_transmission_permille() > occluded.effective_transmission_permille(),
            "open doorway must improve effective sound transmission"
        );

        // 4. Closing the doorway reduces diffraction back to 0!
        let closed_doorway = AcousticPortal {
            openness_permille: 0,
            ..open_doorway.clone()
        };
        let closed = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            &[closed_doorway],
        )
        .unwrap();
        assert_eq!(closed.diffraction_gain_permille, 0);

        // 5. Adding a second narrower parallel baffle (X in [-1.5m, +1.5m] at Z = -2m) saturates
        // direct occlusion (X = 0) to 1000 permille while leaving the doorway leg (X = 2.5m at Z = -2m) clear!
        add_static_wall(
            &mut phys,
            WorldPos::from_meters_i64(0, 2, -2).unwrap(),
            I64Vec3::new(1_500_000, 2_000_000, 200_000),
        );
        phys.optimize_broad_phase();
        let double_wall = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            &[open_doorway],
        )
        .unwrap();
        assert_eq!(double_wall.direct_occlusion_permille, 1000);
        assert!(double_wall.diffraction_gain_permille > 500);
    }

    #[test]
    fn obstructed_portal_yields_lower_diffraction_than_clear_portal() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        let listener = WorldPos::from_meters_i64(0, 2, 4).unwrap();
        let emitter = WorldPos::from_meters_i64(0, 2, -4).unwrap();

        // Main dividing wall blocking direct path AND blocking a western portal at X = -3m.
        add_static_wall(
            &mut phys,
            WorldPos::from_meters_i64(-1, 2, 0).unwrap(),
            I64Vec3::new(5_000_000, 2_000_000, 250_000),
        );
        // Extra transverse baffle blocking listener -> west portal leg.
        add_static_wall(
            &mut phys,
            WorldPos::from_meters_i64(-2, 2, 2).unwrap(),
            I64Vec3::new(2_000_000, 2_000_000, 250_000),
        );
        phys.optimize_broad_phase();

        let blocked_west = AcousticPortal {
            portal_id: "blocked_west".to_owned(),
            position: WorldPos::from_meters_i64(-3, 2, 0).unwrap(),
            openness_permille: 1000,
            aperture_width_um: 1_200_000,
        };
        let clear_east = AcousticPortal {
            portal_id: "clear_east".to_owned(),
            position: WorldPos::from_meters_i64(5, 2, 0).unwrap(),
            openness_permille: 1000,
            aperture_width_um: 1_200_000,
        };

        let sample_blocked = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            core::slice::from_ref(&blocked_west),
        )
        .unwrap();
        let sample_clear = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            &[blocked_west, clear_east],
        )
        .unwrap();
        assert!(
            sample_clear.diffraction_gain_permille > sample_blocked.diffraction_gain_permille,
            "clear east portal ({}) must beat obstructed west portal ({})",
            sample_clear.diffraction_gain_permille,
            sample_blocked.diffraction_gain_permille
        );
    }

    #[test]
    fn large_world_anchored_cell_and_coincident_emitter_are_deterministic() {
        use nomos_core::CellId;

        let anchor = CellId::new(10_000, 0, -10_000);
        let origin = anchor.origin_world_pos();
        let cfg = PhysicsStepConfig {
            anchor_cell: anchor,
            ..PhysicsStepConfig::default()
        };
        let mut phys = JoltPhysicsWorld::new(cfg).unwrap();

        let listener = origin.checked_translate(I64Vec3::new(0, 2_000_000, 4_000_000)).unwrap();
        let emitter = origin.checked_translate(I64Vec3::new(0, 2_000_000, -4_000_000)).unwrap();
        let wall_pos = origin.checked_translate(I64Vec3::new(0, 2_000_000, 0)).unwrap();

        add_static_wall(&mut phys, wall_pos, I64Vec3::new(4_000_000, 2_000_000, 250_000));
        phys.optimize_broad_phase();

        // Coincident listener & emitter -> zero occlusion, no division by zero
        let self_sample =
            AcousticPropagationEngine::evaluate_sample(&phys, listener, listener, &[]).unwrap();
        assert_eq!(self_sample.direct_occlusion_permille, 0);
        assert_eq!(self_sample.diffraction_gain_permille, 0);

        // Far-world (640km from origin) wall occlusion + doorway diffraction stays bit-exact!
        let doorway = AcousticPortal {
            portal_id: "far_doorway".to_owned(),
            position: origin.checked_translate(I64Vec3::new(5_000_000, 2_000_000, 0)).unwrap(),
            openness_permille: 1000,
            aperture_width_um: 1_200_000,
        };
        let s1 = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            core::slice::from_ref(&doorway),
        )
        .unwrap();
        let s2 = AcousticPropagationEngine::evaluate_sample(
            &phys,
            listener,
            emitter,
            core::slice::from_ref(&doorway),
        )
        .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.direct_occlusion_permille, 650);
        assert!(s1.diffraction_gain_permille > 500);
    }
}
