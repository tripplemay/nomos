#![forbid(unsafe_code)]
//! `nomos_physics` — Deterministic Double-Precision Physics (`oxijolt` / Jolt 5.7).
//!
//! Architectural Laws Enforced:
//! 1. **Zero Unsafe**: `#![forbid(unsafe_code)]` via the safe `oxijolt` wrapper.
//! 2. **Cross-Platform Deterministic & Double-Precision**: Uses `oxijolt` built with
//!    `cross-platform-deterministic` + `double-precision` and `WorldSettings::single_threaded()`
//!    so ARM64 Native and `wasm32-unknown-unknown` execute the identical job graph.
//! 3. **Region-Origin `RVec3(f64)` Feeding**: Converts authoritative [`WorldPos`] (`I64Vec3` μm)
//!    via `i128` deltas before entering Jolt, and converts back via [`WorldPos::from_region_relative_meters_f64`].
//! 4. **Deterministic Query Sorting**: Concurrent hits always sort by `(HitFraction, BodyID)`.

pub mod parity;

use core::cmp::Ordering;
use std::collections::BTreeMap;

use glam::{DVec3, I64Vec3, Vec3 as GlamVec3};
use nomos_core::{math::DetMath, CellId, Tick, WorldPos};
use nomos_ecs::{EntityId, SimTransform, SimWorld};
use nomos_world_ir::PrefabColliderSpec;
use oxijolt::{
    BodySettings, PhysicsWorld as OxijoltWorld, Quat as JoltQuat, QueryFilter, RVec3, RayCast,
    Shape, Vec3 as JoltVec3, WorldSettings, WorldState,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Deterministic physics body identifier.
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct BodyId(pub u32);

/// Fixed-timestep deterministic physics configuration (`JPH_CROSS_PLATFORM_DETERMINISTIC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicsStepConfig {
    pub tick_rate_hz: u32,
    pub cross_platform_deterministic: bool,
    pub double_precision_rvec3: bool,
    pub anchor_cell: CellId,
}

impl Default for PhysicsStepConfig {
    fn default() -> Self {
        Self {
            tick_rate_hz: 60,
            cross_platform_deterministic: true,
            double_precision_rvec3: true,
            anchor_cell: CellId::ZERO,
        }
    }
}

impl PhysicsStepConfig {
    /// Converts an authoritative [`WorldPos`] to region-relative double-precision meters (`RVec3`).
    #[inline]
    pub fn to_jolt_rvec3(&self, pos: WorldPos) -> DVec3 {
        pos.region_relative_meters_f64(self.anchor_cell.origin_world_pos())
    }
}

/// Raycast / shape-cast intersection record subject to deterministic ordering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsQueryHit {
    pub hit_fraction: f32,
    pub body_id: BodyId,
    pub hit_pos: WorldPos,
}

impl PhysicsQueryHit {
    /// Canonical total comparison ordering by `(canonicalized_hit_fraction, BodyId)`.
    #[inline]
    pub fn deterministic_cmp(&self, other: &Self) -> Ordering {
        let a = DetMath::canonicalize_f32(self.hit_fraction);
        let b = DetMath::canonicalize_f32(other.hit_fraction);
        a.total_cmp(&b)
            .then_with(|| self.body_id.cmp(&other.body_id))
    }
}

/// Sorts concurrent physics query hits deterministically by `(HitFraction, BodyId)`.
pub fn sort_query_hits_deterministic(hits: &mut [PhysicsQueryHit]) {
    hits.sort_by(PhysicsQueryHit::deterministic_cmp);
}

/// Trait implemented by deterministic physics backends (`oxijolt` runtime & `parry3d` offline).
pub trait DeterministicPhysicsBackend {
    fn step_deterministic(&mut self, tick: Tick, config: &PhysicsStepConfig);
    fn state_recorder_digest(&self) -> [u8; 32];
}

/// Errors produced by [`JoltPhysicsWorld`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PhysicsError {
    #[error("unknown physics body id: {0:?}")]
    UnknownBody(BodyId),
    #[error("Jolt step incomplete (a fixed-size manifold/pair/constraint buffer filled)")]
    IncompleteStep,
    #[error("coordinate outside authoritative WorldPos i64 micrometer range")]
    CoordinateOutOfRange,
    #[error("invalid tick_rate_hz: must be non-zero")]
    InvalidTickRate,
    #[error("oxijolt error: {0}")]
    Jolt(String),
    #[error("World IR error: {0}")]
    WorldIr(String),
}

/// Nomos micrometer-exact collision shape descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColliderShape {
    Box {
        half_extents_um: I64Vec3,
    },
    Capsule {
        half_cylinder_height_um: i64,
        radius_um: i64,
    },
    Sphere {
        radius_um: i64,
    },
}

impl From<&PrefabColliderSpec> for ColliderShape {
    fn from(spec: &PrefabColliderSpec) -> Self {
        match *spec {
            PrefabColliderSpec::Box { half_extents_um } => Self::Box {
                half_extents_um: I64Vec3::new(
                    half_extents_um[0],
                    half_extents_um[1],
                    half_extents_um[2],
                ),
            },
            PrefabColliderSpec::Capsule {
                half_cylinder_height_um,
                radius_um,
            } => Self::Capsule {
                half_cylinder_height_um,
                radius_um,
            },
            PrefabColliderSpec::Sphere { radius_um } => Self::Sphere { radius_um },
        }
    }
}

/// Rigid body motion classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyMotionKind {
    Static,
    Kinematic,
    Dynamic,
}

impl BodyMotionKind {
    fn tag(self) -> u8 {
        match self {
            Self::Static => 0,
            Self::Kinematic => 1,
            Self::Dynamic => 2,
        }
    }
}

/// Body creation specification using authoritative [`WorldPos`] and micrometer shapes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyCreateDesc {
    pub motion: BodyMotionKind,
    pub shape: ColliderShape,
    pub position: WorldPos,
    pub yaw_micro_rad: i32,
    pub linear_velocity_mps: [f32; 3],
    pub friction: f32,
    pub restitution: f32,
    pub allow_sleeping: bool,
}

/// Deterministic readback snapshot of a body's pose and velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPoseSnapshot {
    pub body_id: BodyId,
    pub world_pos: WorldPos,
    pub region_pos_m: DVec3,
    pub rotation_xyzw: [f32; 4],
    pub linear_velocity_mps: [f32; 3],
    pub angular_velocity_radps: [f32; 3],
    pub is_active: bool,
}

/// Rollback snapshot holding a Jolt `WorldState` and matching simulation [`Tick`].
pub struct PhysicsRollbackSnapshot {
    pub tick: Tick,
    world_state: WorldState,
}

impl core::fmt::Debug for PhysicsRollbackSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PhysicsRollbackSnapshot")
            .field("tick", &self.tick)
            .field("jolt_bytes", &self.world_state.data_size())
            .finish()
    }
}

/// Single-threaded deterministic `oxijolt` physics world anchored at `config.anchor_cell`.
pub struct JoltPhysicsWorld {
    tick: Tick,
    config: PhysicsStepConfig,
    world: OxijoltWorld,
    bodies: BTreeMap<BodyId, (oxijolt::BodyId, BodyMotionKind)>,
    entity_bindings: BTreeMap<BodyId, EntityId>,
}

impl core::fmt::Debug for JoltPhysicsWorld {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JoltPhysicsWorld")
            .field("tick", &self.tick)
            .field("anchor_cell", &self.config.anchor_cell)
            .field("body_count", &self.bodies.len())
            .finish()
    }
}

impl JoltPhysicsWorld {
    /// Creates a new deterministic, double-precision, single-threaded Jolt physics world.
    pub fn new(config: PhysicsStepConfig) -> Result<Self, PhysicsError> {
        if config.tick_rate_hz == 0 {
            return Err(PhysicsError::InvalidTickRate);
        }
        let settings = WorldSettings::default()
            .single_threaded()
            .gravity(JoltVec3::new(0.0, -9.81, 0.0));
        let world = OxijoltWorld::new(settings).map_err(|e| PhysicsError::Jolt(e.to_string()))?;
        Ok(Self {
            tick: Tick::GENESIS,
            config,
            world,
            bodies: BTreeMap::new(),
            entity_bindings: BTreeMap::new(),
        })
    }

    /// Current physics [`Tick`].
    #[inline]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Adds a rigid body defined in micrometer coordinates and returns its [`BodyId`].
    pub fn add_body(&mut self, desc: &BodyCreateDesc) -> Result<BodyId, PhysicsError> {
        let shape = build_jolt_shape(desc.shape)?;
        let pos_d = self.config.to_jolt_rvec3(desc.position);
        let half_yaw = ((desc.yaw_micro_rad as f32) * 1e-6_f32) * 0.5_f32;
        let (sy, cy) = DetMath::sin_cos_f32(half_yaw);
        let rot = JoltQuat::from_xyzw(0.0, sy, 0.0, cy);

        let mut settings = match desc.motion {
            BodyMotionKind::Static => BodySettings::new_static(),
            BodyMotionKind::Kinematic => BodySettings::new_kinematic(),
            BodyMotionKind::Dynamic => BodySettings::new_dynamic(),
        };
        settings = settings
            .position(RVec3::new(pos_d.x, pos_d.y, pos_d.z))
            .rotation(rot)
            .friction(desc.friction)
            .restitution(desc.restitution)
            .allow_sleeping(desc.allow_sleeping);

        if !matches!(desc.motion, BodyMotionKind::Static) {
            let [vx, vy, vz] = desc.linear_velocity_mps;
            settings = settings.linear_velocity(JoltVec3::new(vx, vy, vz));
        }

        let jolt_id = self
            .world
            .create_body(&shape, &settings)
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;
        let body_id = BodyId(jolt_id.to_raw());
        self.bodies.insert(body_id, (jolt_id, desc.motion));
        Ok(body_id)
    }

    /// Binds a physics body to an authoritative [`EntityId`] for [`Self::sync_to_sim_world`].
    pub fn bind_entity(&mut self, body_id: BodyId, entity: EntityId) -> Result<(), PhysicsError> {
        if !self.bodies.contains_key(&body_id) {
            return Err(PhysicsError::UnknownBody(body_id));
        }
        self.entity_bindings.insert(body_id, entity);
        Ok(())
    }

    /// Rebuilds Jolt's broad-phase trees deterministically after batch creation.
    pub fn optimize_broad_phase(&mut self) {
        self.world.optimize_broad_phase();
    }

    /// Steps the world forward by `1 / tick_rate_hz` seconds and advances [`Tick`].
    pub fn step_fixed(&mut self) -> Result<Tick, PhysicsError> {
        let dt = 1.0_f32 / (self.config.tick_rate_hz as f32);
        let report = self
            .world
            .step(dt)
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;
        if !report.is_complete() {
            return Err(PhysicsError::IncompleteStep);
        }
        self.tick = self
            .tick
            .next()
            .ok_or_else(|| PhysicsError::Jolt("tick counter overflow".to_owned()))?;
        Ok(self.tick)
    }

    /// Reads back a canonicalized pose and velocity snapshot for `body_id`.
    pub fn body_pose(&self, body_id: BodyId) -> Result<BodyPoseSnapshot, PhysicsError> {
        let &(jolt_id, _) = self
            .bodies
            .get(&body_id)
            .ok_or(PhysicsError::UnknownBody(body_id))?;
        let body = self
            .world
            .body(jolt_id)
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;

        let rpos = body.position();
        let region_pos_m = DVec3::new(
            DetMath::canonicalize_f64(rpos.x),
            DetMath::canonicalize_f64(rpos.y),
            DetMath::canonicalize_f64(rpos.z),
        );
        let world_pos = WorldPos::from_region_relative_meters_f64(
            self.config.anchor_cell.origin_world_pos(),
            region_pos_m,
        )
        .ok_or(PhysicsError::CoordinateOutOfRange)?;

        let q = body.rotation();
        let lv = body.linear_velocity();
        let av = body.angular_velocity();
        Ok(BodyPoseSnapshot {
            body_id,
            world_pos,
            region_pos_m,
            rotation_xyzw: [
                DetMath::canonicalize_f32(q.x),
                DetMath::canonicalize_f32(q.y),
                DetMath::canonicalize_f32(q.z),
                DetMath::canonicalize_f32(q.w),
            ],
            linear_velocity_mps: [
                DetMath::canonicalize_f32(lv.x),
                DetMath::canonicalize_f32(lv.y),
                DetMath::canonicalize_f32(lv.z),
            ],
            angular_velocity_radps: [
                DetMath::canonicalize_f32(av.x),
                DetMath::canonicalize_f32(av.y),
                DetMath::canonicalize_f32(av.z),
            ],
            is_active: body.is_active(),
        })
    }

    /// Writes updated poses of bound entities into [`SimWorld`] in deterministic [`BodyId`] order.
    pub fn sync_to_sim_world(&self, sim: &mut SimWorld) -> Result<usize, PhysicsError> {
        let mut updated = 0usize;
        for (&body_id, &entity) in &self.entity_bindings {
            if !sim.is_alive(entity) {
                continue;
            }
            let pose = self.body_pose(body_id)?;
            let [qx, qy, qz, qw] = pose.rotation_xyzw;
            // Right-Handed Y-Up -Z Forward: entry R(0,2) = 2*(w*y + x*z), R(2,2) = 1 - 2*(x^2 + y^2).
            let siny_cosp = 2.0_f32 * (qw * qy + qx * qz);
            let cosy_cosp = 1.0_f32 - 2.0_f32 * (qx * qx + qy * qy);
            let yaw_rad = DetMath::atan2_f32(siny_cosp, cosy_cosp);
            let yaw_micro_rad = DetMath::round_f32(yaw_rad * 1_000_000.0_f32) as i32;
            sim.insert_component(
                entity,
                SimTransform {
                    position: pose.world_pos,
                    yaw_micro_rad,
                    pitch_micro_rad: 0,
                },
            )
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;
            updated += 1;
        }
        Ok(updated)
    }

    /// Casts a ray and returns all intersections sorted deterministically by `(HitFraction, BodyID)`.
    pub fn cast_ray_deterministic(
        &self,
        origin: WorldPos,
        direction_m: GlamVec3,
    ) -> Result<Vec<PhysicsQueryHit>, PhysicsError> {
        let o = self.config.to_jolt_rvec3(origin);
        let ray = RayCast::new(
            RVec3::new(o.x, o.y, o.z),
            JoltVec3::new(direction_m.x, direction_m.y, direction_m.z),
        );
        let raw_hits = self
            .world
            .cast_ray_all(&ray, &QueryFilter::new())
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;

        let mut hits = Vec::with_capacity(raw_hits.len());
        let anchor_origin = self.config.anchor_cell.origin_world_pos();
        for hit in raw_hits {
            let frac = DetMath::canonicalize_f32(hit.fraction);
            let pt = ray.point_at(frac);
            let hit_pos = WorldPos::from_region_relative_meters_f64(
                anchor_origin,
                DVec3::new(
                    DetMath::canonicalize_f64(pt.x),
                    DetMath::canonicalize_f64(pt.y),
                    DetMath::canonicalize_f64(pt.z),
                ),
            )
            .ok_or(PhysicsError::CoordinateOutOfRange)?;
            hits.push(PhysicsQueryHit {
                hit_fraction: frac,
                body_id: BodyId(hit.body.to_raw()),
                hit_pos,
            });
        }
        sort_query_hits_deterministic(&mut hits);
        Ok(hits)
    }

    /// Saves a rollback snapshot of Jolt's entire simulation state at the current [`Tick`].
    pub fn save_rollback_state(&self) -> Result<PhysicsRollbackSnapshot, PhysicsError> {
        Ok(PhysicsRollbackSnapshot {
            tick: self.tick,
            world_state: self.world.save_state(),
        })
    }

    /// Restores a previously saved rollback snapshot and rewinds [`Tick`].
    pub fn restore_rollback_state(
        &mut self,
        snap: &PhysicsRollbackSnapshot,
    ) -> Result<(), PhysicsError> {
        self.world
            .restore_state(&snap.world_state)
            .map_err(|e| PhysicsError::Jolt(e.to_string()))?;
        self.tick = snap.tick;
        Ok(())
    }
}

impl DeterministicPhysicsBackend for JoltPhysicsWorld {
    fn step_deterministic(&mut self, _tick: Tick, config: &PhysicsStepConfig) {
        self.config = *config;
        self.step_fixed()
            .expect("deterministic physics step must complete cleanly");
    }

    fn state_recorder_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_OXIJOLT_V2");
        hasher.update(&self.tick.0.to_le_bytes());
        hasher.update(&self.config.anchor_cell.0.x.to_le_bytes());
        hasher.update(&self.config.anchor_cell.0.y.to_le_bytes());
        hasher.update(&self.config.anchor_cell.0.z.to_le_bytes());
        hasher.update(&(self.bodies.len() as u64).to_le_bytes());

        for (&body_id, &(_, motion)) in &self.bodies {
            let pose = self
                .body_pose(body_id)
                .expect("registered body remains readable for digest");
            hasher.update(&body_id.0.to_le_bytes());
            hasher.update(&[motion.tag(), u8::from(pose.is_active)]);
            hasher.update(&pose.region_pos_m.x.to_le_bytes());
            hasher.update(&pose.region_pos_m.y.to_le_bytes());
            hasher.update(&pose.region_pos_m.z.to_le_bytes());
            hasher.update(&pose.world_pos.0.x.to_le_bytes());
            hasher.update(&pose.world_pos.0.y.to_le_bytes());
            hasher.update(&pose.world_pos.0.z.to_le_bytes());
            for f in pose.rotation_xyzw {
                hasher.update(&f.to_le_bytes());
            }
            for f in pose.linear_velocity_mps {
                hasher.update(&f.to_le_bytes());
            }
            for f in pose.angular_velocity_radps {
                hasher.update(&f.to_le_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}

fn build_jolt_shape(shape: ColliderShape) -> Result<Shape, PhysicsError> {
    match shape {
        ColliderShape::Box { half_extents_um } => Shape::new_box(JoltVec3::new(
            (half_extents_um.x as f64 / 1_000_000.0) as f32,
            (half_extents_um.y as f64 / 1_000_000.0) as f32,
            (half_extents_um.z as f64 / 1_000_000.0) as f32,
        )),
        ColliderShape::Capsule {
            half_cylinder_height_um,
            radius_um,
        } => Shape::new_capsule(
            (half_cylinder_height_um as f64 / 1_000_000.0) as f32,
            (radius_um as f64 / 1_000_000.0) as f32,
        ),
        ColliderShape::Sphere { radius_um } => {
            Shape::new_sphere((radius_um as f64 / 1_000_000.0) as f32)
        }
    }
    .map_err(|e| PhysicsError::Jolt(e.to_string()))
}

#[cfg(test)]
mod tests {
    use nomos_core::MICROMETERS_PER_METER;

    use super::*;

    #[test]
    fn concurrent_hits_sort_deterministically_by_fraction_then_body_id() {
        let mut hits = [
            PhysicsQueryHit {
                hit_fraction: 0.5,
                body_id: BodyId(42),
                hit_pos: WorldPos::ZERO,
            },
            PhysicsQueryHit {
                hit_fraction: 0.25,
                body_id: BodyId(99),
                hit_pos: WorldPos::ZERO,
            },
            PhysicsQueryHit {
                hit_fraction: 0.5,
                body_id: BodyId(7),
                hit_pos: WorldPos::ZERO,
            },
        ];
        sort_query_hits_deterministic(&mut hits);
        assert_eq!(hits[0].body_id, BodyId(99));
        assert_eq!(hits[1].body_id, BodyId(7));
        assert_eq!(hits[2].body_id, BodyId(42));
    }

    #[test]
    fn rigid_box_and_capsule_land_cleanly_on_static_floor() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        // Floor top at y = 0.0m
        phys.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape: ColliderShape::Box {
                half_extents_um: I64Vec3::new(50_000_000, 500_000, 50_000_000),
            },
            position: WorldPos::from_micrometers(0, -500_000, 0),
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.6,
            restitution: 0.0,
            allow_sleeping: true,
        })
        .unwrap();

        let capsule = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Capsule {
                    half_cylinder_height_um: 550_000,
                    radius_um: 350_000,
                },
                position: WorldPos::from_micrometers(-2_000_000, 5_000_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();

        let crate_body = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Dynamic,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::splat(500_000),
                },
                position: WorldPos::from_micrometers(2_000_000, 4_000_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();

        phys.optimize_broad_phase();
        for _ in 0..240 {
            phys.step_fixed().unwrap();
        }

        let cap_y_m = phys.body_pose(capsule).unwrap().region_pos_m.y;
        let crate_y_m = phys.body_pose(crate_body).unwrap().region_pos_m.y;
        assert!(
            (cap_y_m - 0.90).abs() <= 0.03,
            "capsule center expected ~0.90m, got {cap_y_m}"
        );
        assert!(
            (crate_y_m - 0.50).abs() <= 0.03,
            "crate center expected ~0.50m, got {crate_y_m}"
        );
    }

    #[test]
    fn rollback_state_replays_bit_identically() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        phys.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape: ColliderShape::Box {
                half_extents_um: I64Vec3::new(20_000_000, 500_000, 20_000_000),
            },
            position: WorldPos::from_micrometers(0, -500_000, 0),
            yaw_micro_rad: 0,
            linear_velocity_mps: [0.0; 3],
            friction: 0.5,
            restitution: 0.3,
            allow_sleeping: true,
        })
        .unwrap();
        phys.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Dynamic,
            shape: ColliderShape::Sphere { radius_um: 400_000 },
            position: WorldPos::from_micrometers(0, 6_000_000, 0),
            yaw_micro_rad: 0,
            linear_velocity_mps: [1.2, 0.5, -0.7],
            friction: 0.4,
            restitution: 0.4,
            allow_sleeping: true,
        })
        .unwrap();
        phys.optimize_broad_phase();

        for _ in 0..60 {
            phys.step_fixed().unwrap();
        }
        let snap = phys.save_rollback_state().unwrap();
        assert_eq!(snap.tick, Tick(60));

        for _ in 0..120 {
            phys.step_fixed().unwrap();
        }
        let digest_a = phys.state_recorder_digest();

        phys.restore_rollback_state(&snap).unwrap();
        assert_eq!(phys.tick(), Tick(60));
        for _ in 0..120 {
            phys.step_fixed().unwrap();
        }
        let digest_b = phys.state_recorder_digest();
        assert_eq!(digest_a, digest_b);
    }

    #[test]
    fn jolt_raycast_returns_sorted_deterministic_hits() {
        let mut phys = JoltPhysicsWorld::new(PhysicsStepConfig::default()).unwrap();
        let floor = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::new(10_000_000, 500_000, 10_000_000),
                },
                position: WorldPos::from_micrometers(0, -500_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();
        let crate_body = phys
            .add_body(&BodyCreateDesc {
                motion: BodyMotionKind::Static,
                shape: ColliderShape::Box {
                    half_extents_um: I64Vec3::splat(500_000),
                },
                position: WorldPos::from_micrometers(0, 2_000_000, 0),
                yaw_micro_rad: 0,
                linear_velocity_mps: [0.0; 3],
                friction: 0.5,
                restitution: 0.0,
                allow_sleeping: true,
            })
            .unwrap();
        phys.optimize_broad_phase();

        let hits = phys
            .cast_ray_deterministic(
                WorldPos::from_meters_i64(0, 10, 0).unwrap(),
                GlamVec3::new(0.0, -20.0, 0.0),
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].body_id, crate_body);
        assert_eq!(hits[1].body_id, floor);
        assert!(hits[0].hit_fraction < hits[1].hit_fraction);
        // Crate top is at y = 2.5m; ray from 10m down 20m -> fraction = 7.5/20 = 0.375
        assert!((hits[0].hit_pos.0.y - 2_500_000).abs() <= 1_000);
        // Floor top is at y = 0.0m -> fraction = 10/20 = 0.5
        assert!(hits[1].hit_pos.0.y.abs() <= 1_000);
        assert_eq!(MICROMETERS_PER_METER, 1_000_000);
    }

    #[test]
    fn native_1000_tick_parity_scenario_is_repeatable_and_grounded() {
        let r1 = parity::run_1000_tick_parity_scenario(0).unwrap();
        let r2 = parity::run_1000_tick_parity_scenario(0).unwrap();
        assert_eq!(r1.ticks_simulated, parity::PARITY_TICKS);
        assert_eq!(r1, r2);
        assert!(r1.raycast_hits_total > 0);
        assert!(
            (r1.capsule_final_pos.0.y - 350_000).abs() <= 35_000,
            "tipped capsule expected resting on side near radius=0.35m, got {} um",
            r1.capsule_final_pos.0.y
        );
        assert!(
            (r1.crate_final_pos.0.y - 500_000).abs() <= 35_000,
            "crate expected near 0.50m, got {} um",
            r1.crate_final_pos.0.y
        );
    }
}
