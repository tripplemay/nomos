//! Cross-platform 1,000-tick deterministic parity benchmark (`Native ARM64` vs `wasm32`).

use glam::{I64Vec3, Vec3};
use nomos_core::{CellId, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::{SimTransform, SimWorld};
use nomos_world_ir::{
    BoundsUm, EntityIrNode, PlacementExpr, PrefabCatalog, PrefabColliderSpec, PrefabDefinition,
    PrefabRef, SceneIrDocument,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{
    BodyCreateDesc, BodyMotionKind, ColliderShape, DeterministicPhysicsBackend, JoltPhysicsWorld,
    PhysicsError, PhysicsStepConfig,
};

/// Number of fixed 60 Hz ticks executed in the cross-platform parity verification scenario.
pub const PARITY_TICKS: u64 = 1_000;

/// Deterministic digest and final pose summary produced by [`run_1000_tick_parity_scenario`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityReport {
    pub ticks_simulated: u64,
    pub sim_world_blake3: [u8; 32],
    pub physics_world_blake3: [u8; 32],
    pub combined_trajectory_blake3: [u8; 32],
    pub capsule_final_pos: WorldPos,
    pub crate_final_pos: WorldPos,
    pub raycast_hits_total: u32,
}

fn build_parity_catalog() -> PrefabCatalog {
    let mut cat = PrefabCatalog::new();
    cat.register(PrefabDefinition {
        uri: PrefabRef("cas://nomos_parity/floor_slab".to_owned()),
        bounds_um: BoundsUm {
            min_um: [-50_000_000, -500_000, -50_000_000],
            max_um: [50_000_000, 500_000, 50_000_000],
        },
        sockets: BTreeMap::new(),
        default_fields: BTreeMap::new(),
        collider: Some(PrefabColliderSpec::Box {
            half_extents_um: [50_000_000, 500_000, 50_000_000],
        }),
    })
    .expect("register parity floor");

    cat.register(PrefabDefinition {
        uri: PrefabRef("cas://nomos_parity/cover_block".to_owned()),
        bounds_um: BoundsUm {
            min_um: [-1_000_000, -500_000, -1_000_000],
            max_um: [1_000_000, 500_000, 1_000_000],
        },
        sockets: BTreeMap::new(),
        default_fields: BTreeMap::new(),
        collider: Some(PrefabColliderSpec::Box {
            half_extents_um: [1_000_000, 500_000, 1_000_000],
        }),
    })
    .expect("register parity cover block");
    cat
}

/// Executes a 1,000-tick deterministic rigid-body + capsule + sphere + raycast scenario
/// identical on ARM64 Native and `wasm32-unknown-unknown`.
pub fn run_1000_tick_parity_scenario(seed_offset_m: i32) -> Result<ParityReport, PhysicsError> {
    let seed_x_um = i64::from(seed_offset_m) * MICROMETERS_PER_METER;
    let config = PhysicsStepConfig {
        tick_rate_hz: 60,
        cross_platform_deterministic: true,
        double_precision_rvec3: true,
        anchor_cell: CellId::ZERO,
    };

    let catalog = build_parity_catalog();
    let static_scene = SceneIrDocument {
        scene_id: "parity_static_stage".to_owned(),
        entities: vec![
            EntityIrNode {
                id: "static_floor".to_owned(),
                prefab: PrefabRef("cas://nomos_parity/floor_slab".to_owned()),
                placement: PlacementExpr::OnFloor {
                    x_um: seed_x_um,
                    z_um: 0,
                    floor_elevation_um: -MICROMETERS_PER_METER,
                },
                overrides: BTreeMap::new(),
            },
            EntityIrNode {
                id: "static_cover".to_owned(),
                prefab: PrefabRef("cas://nomos_parity/cover_block".to_owned()),
                placement: PlacementExpr::OnFloor {
                    x_um: seed_x_um + 4 * MICROMETERS_PER_METER,
                    z_um: -2 * MICROMETERS_PER_METER,
                    floor_elevation_um: 0,
                },
                overrides: BTreeMap::new(),
            },
        ],
    };

    let resolved = static_scene
        .resolve_with_catalog(&catalog)
        .map_err(|e| PhysicsError::WorldIr(e.to_string()))?;

    let mut sim = SimWorld::new();
    let mut physics = JoltPhysicsWorld::new(config)?;

    for rec in &resolved {
        let entity = sim.spawn();
        sim.insert_component(
            entity,
            SimTransform {
                position: rec.world_pos,
                yaw_micro_rad: rec.yaw_micro_rad,
                pitch_micro_rad: 0,
            },
        )
        .expect("fresh entity accepts SimTransform");

        let shape = ColliderShape::from(
            rec.collider
                .as_ref()
                .expect("parity static prefab has collider"),
        );
        let body_id = physics.add_body(&BodyCreateDesc {
            motion: BodyMotionKind::Static,
            shape,
            position: rec.world_pos,
            yaw_micro_rad: rec.yaw_micro_rad,
            linear_velocity_mps: [0.0, 0.0, 0.0],
            friction: 0.6,
            restitution: 0.2,
            allow_sleeping: true,
        })?;
        physics.bind_entity(body_id, entity)?;
    }

    // Dynamic humanoid capsule dropped with horizontal drift and initial yaw.
    let capsule_pos = WorldPos(I64Vec3::new(
        seed_x_um - 3 * MICROMETERS_PER_METER,
        6 * MICROMETERS_PER_METER,
        500_000,
    ));
    let capsule_entity = sim.spawn();
    sim.insert_component(
        capsule_entity,
        SimTransform {
            position: capsule_pos,
            yaw_micro_rad: 500_000,
            pitch_micro_rad: 0,
        },
    )
    .expect("insert capsule transform");
    let capsule_body = physics.add_body(&BodyCreateDesc {
        motion: BodyMotionKind::Dynamic,
        shape: ColliderShape::Capsule {
            half_cylinder_height_um: 550_000,
            radius_um: 350_000,
        },
        position: capsule_pos,
        yaw_micro_rad: 500_000,
        linear_velocity_mps: [0.65, 0.0, -0.45],
        friction: 0.5,
        restitution: 0.1,
        allow_sleeping: true,
    })?;
    physics.bind_entity(capsule_body, capsule_entity)?;

    // Lower dynamic supply crate dropped vertically over origin.
    let crate_pos = WorldPos(I64Vec3::new(seed_x_um, 3_500_000, 0));
    let crate_entity = sim.spawn();
    sim.insert_component(
        crate_entity,
        SimTransform {
            position: crate_pos,
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
        },
    )
    .expect("insert lower crate transform");
    let crate_body = physics.add_body(&BodyCreateDesc {
        motion: BodyMotionKind::Dynamic,
        shape: ColliderShape::Box {
            half_extents_um: I64Vec3::splat(500_000),
        },
        position: crate_pos,
        yaw_micro_rad: 0,
        linear_velocity_mps: [0.0, 0.0, 0.0],
        friction: 0.55,
        restitution: 0.15,
        allow_sleeping: true,
    })?;
    physics.bind_entity(crate_body, crate_entity)?;

    // Upper crate slightly offset in X/Z so it strikes and topples off the lower crate.
    let upper_crate_pos = WorldPos(I64Vec3::new(seed_x_um + 150_000, 5_200_000, 50_000));
    let upper_crate_entity = sim.spawn();
    sim.insert_component(
        upper_crate_entity,
        SimTransform {
            position: upper_crate_pos,
            yaw_micro_rad: 120_000,
            pitch_micro_rad: 0,
        },
    )
    .expect("insert upper crate transform");
    let upper_crate_body = physics.add_body(&BodyCreateDesc {
        motion: BodyMotionKind::Dynamic,
        shape: ColliderShape::Box {
            half_extents_um: I64Vec3::splat(500_000),
        },
        position: upper_crate_pos,
        yaw_micro_rad: 120_000,
        linear_velocity_mps: [0.0, 0.0, 0.0],
        friction: 0.55,
        restitution: 0.15,
        allow_sleeping: true,
    })?;
    physics.bind_entity(upper_crate_body, upper_crate_entity)?;

    // Iron sphere dropped onto the western edge of static_cover so it bounces and rolls.
    let sphere_pos = WorldPos(I64Vec3::new(seed_x_um + 3_100_000, 4_500_000, -2_000_000));
    let sphere_entity = sim.spawn();
    sim.insert_component(
        sphere_entity,
        SimTransform {
            position: sphere_pos,
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
        },
    )
    .expect("insert sphere transform");
    let sphere_body = physics.add_body(&BodyCreateDesc {
        motion: BodyMotionKind::Dynamic,
        shape: ColliderShape::Sphere { radius_um: 350_000 },
        position: sphere_pos,
        yaw_micro_rad: 0,
        linear_velocity_mps: [0.0, 0.0, 0.0],
        friction: 0.4,
        restitution: 0.35,
        allow_sleeping: true,
    })?;
    physics.bind_entity(sphere_body, sphere_entity)?;

    physics.optimize_broad_phase();

    let mut trajectory_hasher = blake3::Hasher::new();
    trajectory_hasher.update(b"NOMOS_PARITY_TRAJECTORY_V1");
    trajectory_hasher.update(&seed_offset_m.to_le_bytes());

    let mut raycast_hits_total = 0_u32;
    let ray_origin = WorldPos(I64Vec3::new(seed_x_um, 10 * MICROMETERS_PER_METER, 0));
    let ray_dir = Vec3::new(0.0, -20.0, 0.0);

    for step_idx in 1..=PARITY_TICKS {
        let tick = physics.step_fixed()?;
        physics.sync_to_sim_world(&mut sim)?;
        sim.advance_tick()
            .expect("tick cannot overflow in 1000 ticks");

        let sim_hash = sim.state_hash_blake3();
        let phys_hash = physics.state_recorder_digest();
        trajectory_hasher.update(&tick.0.to_le_bytes());
        trajectory_hasher.update(&sim_hash);
        trajectory_hasher.update(&phys_hash);

        if step_idx % 100 == 0 {
            let hits = physics.cast_ray_deterministic(ray_origin, ray_dir)?;
            raycast_hits_total = raycast_hits_total.saturating_add(hits.len() as u32);
            trajectory_hasher.update(&(hits.len() as u32).to_le_bytes());
            for hit in hits {
                trajectory_hasher.update(&hit.body_id.0.to_le_bytes());
                trajectory_hasher.update(&hit.hit_fraction.to_bits().to_le_bytes());
                trajectory_hasher.update(&hit.hit_pos.0.x.to_le_bytes());
                trajectory_hasher.update(&hit.hit_pos.0.y.to_le_bytes());
                trajectory_hasher.update(&hit.hit_pos.0.z.to_le_bytes());
            }
        }
        sim.clear_dirty_tracking();
    }

    let final_tick = physics.tick();
    debug_assert_eq!(final_tick, Tick(PARITY_TICKS));

    let capsule_final_pos = physics.body_pose(capsule_body)?.world_pos;
    let crate_final_pos = physics.body_pose(crate_body)?.world_pos;

    Ok(ParityReport {
        ticks_simulated: final_tick.0,
        sim_world_blake3: sim.state_hash_blake3(),
        physics_world_blake3: physics.state_recorder_digest(),
        combined_trajectory_blake3: *trajectory_hasher.finalize().as_bytes(),
        capsule_final_pos,
        crate_final_pos,
        raycast_hits_total,
    })
}
