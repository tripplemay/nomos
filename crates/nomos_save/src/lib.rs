#![forbid(unsafe_code)]
//! `nomos_save` — Streaming `PhysicsReadinessGate`, Chained Save Schema Migrator, and
//! Deterministic Time-Travel Debugger.
//!
//! Architectural Laws Enforced:
//! 1. **Anti-Fallthrough Streaming Gate** ([`streaming`]): Manages 64m [`nomos_core::CellId`]
//!    chunk lifecycles (`Unloaded -> StreamingCollisionPayload -> ColliderArmedReady ->
//!    ActiveSimulation -> Unloaded`) and holds entities in kinematic stasis until target cell
//!    collision geometry is active.
//! 2. **Integrity-First Chained Save Migrations** ([`migration`]): Verifies BLAKE3 digests prior
//!    to deserialization, executes deterministic single-hop (`v -> v + 1`) upgrades over
//!    `BTreeMap`-ordered RON payloads, and re-stamps upgraded [`SaveSnapshotHeader`] digests.
//! 3. **Bit-Exact Time-Travel Scrubbing** ([`timetravel`]): Records bounded periodic
//!    [`nomos_ecs::SimWorld`] keyframes and per-tick input logs, re-simulates from the nearest
//!    prior keyframe, and verifies reconstructed BLAKE3 digests bit-for-bit.

pub mod migration;
pub mod streaming;
pub mod timetravel;

pub use migration::{
    convert_legacy_meters_xyz_to_world_pos, inject_default_field, rename_field,
    AppliedMigrationStep, MigrationOutcome, MigrationStep, SaveEnvelope, SaveFieldValue,
    SaveGamePayload, SaveMigrationError, SaveMigrationRegistry, SaveSnapshotHeader,
};
pub use streaming::{
    CellPhysicsReadinessState, CellStreamingRecord, EntityGravityGateDecision,
    StreamingChunkManager, StreamingFocusUpdate, StreamingGateError,
};
pub use timetravel::{
    extract_entity_positions, ScrubbedFrame, TimeTravelConfig, TimeTravelError,
    TimeTravelKeyframe, TimeTravelRecorder,
};

#[cfg(test)]
mod tests {
    use super::*;
    use nomos_core::{CellId, Tick};
    use nomos_ecs::{SimTransform, SimWorld};

    #[test]
    fn physics_readiness_gate_blocks_premature_gravity_activation() {
        let cell = CellId::new(0, 0, -1);
        assert!(CellPhysicsReadinessState::StreamingCollisionPayload
            .arm_active_simulation(cell)
            .is_err());
        let armed = CellPhysicsReadinessState::ColliderArmedReady
            .arm_active_simulation(cell)
            .expect("collider ready transitions to active");
        assert!(armed.allows_gravity_step());
    }

    #[test]
    fn end_to_end_streaming_save_migration_and_timetravel_integration() {
        // 1. Migrate a v1 save to v2 (legacy meter coords -> micrometer WorldPos).
        let mut reg = SaveMigrationRegistry::new();
        reg.register_fn(1, "v1->v2 micrometer WorldPos", |p| {
            convert_legacy_meters_xyz_to_world_pos(p, "x_m", "y_m", "z_m", "spawn_pos")?;
            Ok(())
        })
        .unwrap();

        let mut v1_payload = SaveGamePayload::new();
        v1_payload.insert("x_m", SaveFieldValue::I64(63));
        v1_payload.insert("y_m", SaveFieldValue::I64(2));
        v1_payload.insert("z_m", SaveFieldValue::I64(0));
        let v1_env = SaveEnvelope::seal(1, Tick(0), "nomos_integration", &v1_payload).unwrap();
        let migrated = reg.migrate(&v1_env, 2).unwrap();
        let Some(&SaveFieldValue::WorldPos(spawn_pos)) = migrated.payload.get("spawn_pos")
        else {
            panic!("expected migrated WorldPos");
        };

        // 2. Spawn entity at migrated WorldPos and stream only its starting cell (0,0,0).
        let mut world = SimWorld::new();
        let player = world.spawn();
        world
            .insert_component(
                player,
                SimTransform {
                    position: spawn_pos,
                    yaw_micro_rad: 0,
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();

        let mut chunks = StreamingChunkManager::new();
        chunks.begin_streaming_collision(CellId::ZERO, Tick(0)).unwrap();
        chunks
            .mark_collider_armed(CellId::ZERO, b"origin_floor", 1, Tick(0))
            .unwrap();
        chunks
            .activate_cell_simulation(CellId::ZERO, Tick(0))
            .unwrap();

        // 3. Record movement across the 64m boundary under the anti-fallthrough gate.
        let mut recorder = TimeTravelRecorder::with_initial_state(
            TimeTravelConfig {
                keyframe_interval: 4,
                max_keyframes: 8,
                max_input_entries: 32,
            },
            &world,
        )
        .unwrap();

        let step_with_gate = |w: &mut SimWorld, move_x_um: &i64| {
            let mut tf = w.get_component::<SimTransform>(player).unwrap();
            tf.position.0.x += *move_x_um;
            if chunks
                .evaluate_entity_gravity_gate(player, tf.position)
                .allows_gravity_step()
            {
                tf.position.0.y = (tf.position.0.y - 100_000).max(0);
            }
            w.insert_component(player, tf).unwrap();
            w.advance_tick().unwrap();
        };

        // Tick 1: x = 63.5m (cell 0, active -> gravity steps, y drops 0.1m).
        recorder
            .step_and_record(&mut world, 500_000, step_with_gate)
            .unwrap();
        // Tick 2..5: crosses 64m into unloaded cell (1,0,0) -> kinematic stasis preserves y!
        for _ in 2..=5 {
            recorder
                .step_and_record(&mut world, 500_000, step_with_gate)
                .unwrap();
        }
        let final_tf = world.get_component::<SimTransform>(player).unwrap();
        assert_eq!(final_tf.position.cell_id(), CellId::new(1, 0, 0));
        assert_eq!(final_tf.position.0.y, 1_900_000);

        // 4. Scrub back to tick 1 & tick 3 and verify bit-exact BLAKE3 parity.
        let t1 = recorder.scrub_to_tick(Tick(1), step_with_gate).unwrap();
        assert_eq!(t1.entity_positions[&player].cell_id(), CellId::ZERO);
        let t3 = recorder.scrub_to_tick(Tick(3), step_with_gate).unwrap();
        assert_eq!(t3.entity_positions[&player].cell_id(), CellId::new(1, 0, 0));
        assert_eq!(t3.entity_positions[&player].0.y, 1_900_000);
    }
}
