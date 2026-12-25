//! Deterministic Time-Travel Debugger & Bit-Exact Replay Scrubber.
//!
//! Records periodic [`SimWorld`] keyframes (entity positions, authoritative [`Tick`], full
//! `SimWorld` state, and 32-byte BLAKE3 digest) alongside a bounded deterministic per-tick
//! input ring buffer. [`TimeTravelRecorder::scrub_to_tick`] restores the nearest keyframe
//! `<= target_tick`, replays recorded inputs deterministically forward, and verifies
//! `reconstructed.state_hash_blake3() == recorded_tick_hash` bit-for-bit.

use std::collections::{BTreeMap, VecDeque};

use nomos_core::{Tick, WorldPos};
use nomos_ecs::{EntityId, SimTransform, SimWorld};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Configuration bounds for [`TimeTravelRecorder`]'s deterministic ring buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeTravelConfig {
    /// Capture a full [`SimWorld`] keyframe every `keyframe_interval` ticks (`>= 1`).
    pub keyframe_interval: u64,
    /// Maximum number of retained [`TimeTravelKeyframe`] entries in the keyframe ring buffer (`>= 1`).
    pub max_keyframes: usize,
    /// Maximum number of retained `(Tick, I)` entries in the input ring buffer (`>= keyframe_interval`).
    pub max_input_entries: usize,
}

impl Default for TimeTravelConfig {
    fn default() -> Self {
        Self {
            keyframe_interval: 16,
            max_keyframes: 64,
            max_input_entries: 1024,
        }
    }
}

impl TimeTravelConfig {
    /// Validates ring-buffer invariants ensuring a contiguous, gap-free scrubbable window.
    pub fn validate(self) -> Result<Self, TimeTravelError> {
        if self.keyframe_interval == 0 {
            return Err(TimeTravelError::InvalidConfig(
                "keyframe_interval must be >= 1",
            ));
        }
        if self.max_keyframes == 0 {
            return Err(TimeTravelError::InvalidConfig(
                "max_keyframes must be >= 1",
            ));
        }
        if (self.max_input_entries as u64) < self.keyframe_interval {
            return Err(TimeTravelError::InvalidConfig(
                "max_input_entries must be >= keyframe_interval",
            ));
        }
        Ok(self)
    }
}

/// Errors produced by [`TimeTravelRecorder`] recording or scrubbing operations.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TimeTravelError {
    #[error("invalid TimeTravelConfig: {0}")]
    InvalidConfig(&'static str),
    #[error("non-monotonic tick recorded: expected {expected:?}, got {actual:?}")]
    NonMonotonicTick { expected: Tick, actual: Tick },
    #[error("time-travel recorder contains no recorded ticks")]
    RecorderEmpty,
    #[error("requested scrub tick {target:?} is outside retained window [{earliest:?}..={latest:?}]")]
    TickOutOfRange {
        target: Tick,
        earliest: Tick,
        latest: Tick,
    },
    #[error("no keyframe available at or before {target:?} (earliest={earliest_keyframe:?})")]
    NoKeyframeAvailable {
        target: Tick,
        earliest_keyframe: Option<Tick>,
    },
    #[error("missing recorded input for tick {tick:?}")]
    MissingRecordedInput { tick: Tick },
    #[error("missing recorded BLAKE3 digest for tick {tick:?}")]
    MissingRecordedHash { tick: Tick },
    #[error("step function produced unexpected tick during scrub: expected {expected:?}, got {actual:?}")]
    StepTickMismatch { expected: Tick, actual: Tick },
    #[error("stored keyframe BLAKE3 integrity mismatch at tick {tick:?}")]
    KeyframeIntegrityFailure {
        tick: Tick,
        expected_blake3: [u8; 32],
        actual_blake3: [u8; 32],
    },
    #[error("determinism divergence detected while scrubbing at tick {tick:?}")]
    DeterminismDivergence {
        tick: Tick,
        expected_blake3: [u8; 32],
        actual_blake3: [u8; 32],
    },
}

/// Periodic deterministic snapshot captured inside [`TimeTravelRecorder`].
#[derive(Clone, Debug)]
pub struct TimeTravelKeyframe {
    pub tick: Tick,
    pub state_blake3: [u8; 32],
    pub entity_positions: BTreeMap<EntityId, WorldPos>,
    pub world_snapshot: SimWorld,
}

/// Bit-exact reconstructed frame returned by [`TimeTravelRecorder::scrub_to_tick`].
#[derive(Clone, Debug)]
pub struct ScrubbedFrame {
    /// Target simulation tick reconstructed.
    pub target_tick: Tick,
    /// Nearest keyframe tick (`<= target_tick`) restored before forward re-simulation.
    pub keyframe_tick: Tick,
    /// Number of deterministic input steps re-simulated from `keyframe_tick` to `target_tick`.
    pub replayed_ticks: u64,
    /// Reconstructed authoritative [`SimWorld`] verified bit-for-bit against recorded BLAKE3 digest.
    pub world: SimWorld,
    /// Verified 32-byte BLAKE3 digest (`world.state_hash_blake3() == recorded_tick_hash`).
    pub verified_blake3: [u8; 32],
    /// Extracted alive entity positions at `target_tick` in canonical [`EntityId`] order.
    pub entity_positions: BTreeMap<EntityId, WorldPos>,
}

/// Bounded deterministic time-travel recorder and scrubber over [`SimWorld`] and input type `I`.
#[derive(Clone, Debug)]
pub struct TimeTravelRecorder<I> {
    config: TimeTravelConfig,
    keyframes: VecDeque<TimeTravelKeyframe>,
    input_log: VecDeque<(Tick, I)>,
    tick_hashes: BTreeMap<Tick, [u8; 32]>,
    latest_tick: Option<Tick>,
}

impl<I> TimeTravelRecorder<I> {
    /// Creates an empty [`TimeTravelRecorder`] validated against `config`.
    pub fn new(config: TimeTravelConfig) -> Result<Self, TimeTravelError> {
        let config = config.validate()?;
        Ok(Self {
            config,
            keyframes: VecDeque::with_capacity(config.max_keyframes.min(256)),
            input_log: VecDeque::with_capacity(config.max_input_entries.min(4096)),
            tick_hashes: BTreeMap::new(),
            latest_tick: None,
        })
    }

    /// Creates a [`TimeTravelRecorder`] pre-seeded with an initial baseline keyframe from `initial_world`.
    pub fn with_initial_state(
        config: TimeTravelConfig,
        initial_world: &SimWorld,
    ) -> Result<Self, TimeTravelError> {
        let mut recorder = Self::new(config)?;
        recorder.record_initial_keyframe(initial_world)?;
        Ok(recorder)
    }

    /// Returns the active [`TimeTravelConfig`].
    #[inline]
    pub const fn config(&self) -> TimeTravelConfig {
        self.config
    }

    /// Returns all currently retained [`TimeTravelKeyframe`] snapshots in ascending tick order.
    #[inline]
    pub fn keyframes(&self) -> &VecDeque<TimeTravelKeyframe> {
        &self.keyframes
    }

    /// Returns the ticks of all retained keyframes in ascending order.
    pub fn keyframe_ticks(&self) -> Vec<Tick> {
        self.keyframes.iter().map(|kf| kf.tick).collect()
    }

    /// Number of per-tick inputs currently retained in the bounded ring buffer.
    #[inline]
    pub fn input_log_len(&self) -> usize {
        self.input_log.len()
    }

    /// Returns a cloned snapshot of the deterministic per-tick input log `Vec<(Tick, I)>`.
    pub fn input_log(&self) -> Vec<(Tick, I)>
    where
        I: Clone,
    {
        self.input_log.iter().cloned().collect()
    }

    /// Returns the inclusive contiguous scrubbable tick window `(earliest_tick, latest_tick)`.
    pub fn scrubbable_range(&self) -> Option<(Tick, Tick)> {
        let earliest = self.keyframes.front()?.tick;
        let latest = self.latest_tick?;
        Some((earliest, latest))
    }

    /// Returns the recorded authoritative BLAKE3 state digest at `tick`, if still within the window.
    #[inline]
    pub fn recorded_hash_at(&self, tick: Tick) -> Option<[u8; 32]> {
        self.tick_hashes.get(&tick).copied()
    }

    /// Captures the initial baseline keyframe before recording subsequent tick steps.
    pub fn record_initial_keyframe(&mut self, initial_world: &SimWorld) -> Result<(), TimeTravelError> {
        if let Some(prev) = self.latest_tick {
            return Err(TimeTravelError::NonMonotonicTick {
                expected: prev.next().unwrap_or(prev),
                actual: initial_world.tick(),
            });
        }
        let tick = initial_world.tick();
        let digest = initial_world.state_hash_blake3();
        self.push_keyframe(TimeTravelKeyframe {
            tick,
            state_blake3: digest,
            entity_positions: extract_entity_positions(initial_world),
            world_snapshot: initial_world.clone(),
        });
        self.tick_hashes.insert(tick, digest);
        self.latest_tick = Some(tick);
        Ok(())
    }

    /// Records the input `input` that produced `post_step_world` at `post_step_world.tick()`,
    /// storing its authoritative BLAKE3 digest and capturing periodic keyframes inside the
    /// bounded deterministic ring buffer.
    pub fn record_tick(
        &mut self,
        input: I,
        post_step_world: &SimWorld,
    ) -> Result<(), TimeTravelError> {
        let tick = post_step_world.tick();
        if let Some(prev) = self.latest_tick {
            let expected = prev.next().ok_or(TimeTravelError::NonMonotonicTick {
                expected: prev,
                actual: tick,
            })?;
            if tick != expected {
                return Err(TimeTravelError::NonMonotonicTick {
                    expected,
                    actual: tick,
                });
            }
        }

        let digest = post_step_world.state_hash_blake3();

        // Append input to bounded ring buffer.
        if self.input_log.len() >= self.config.max_input_entries {
            self.input_log.pop_front();
        }
        self.input_log.push_back((tick, input));
        self.tick_hashes.insert(tick, digest);
        self.latest_tick = Some(tick);

        // Capture a periodic keyframe when empty or interval elapsed.
        let need_keyframe = match self.keyframes.back() {
            None => true,
            Some(last_kf) => {
                tick.ticks_since(last_kf.tick).unwrap_or(0) >= self.config.keyframe_interval
            }
        };
        if need_keyframe {
            self.push_keyframe(TimeTravelKeyframe {
                tick,
                state_blake3: digest,
                entity_positions: extract_entity_positions(post_step_world),
                world_snapshot: post_step_world.clone(),
            });
        }

        self.enforce_contiguous_window();
        Ok(())
    }

    /// Convenience driver that ensures a baseline keyframe exists, invokes `step_fn(world, &input)`,
    /// and records the resulting deterministic tick and input.
    pub fn step_and_record<F>(
        &mut self,
        world: &mut SimWorld,
        input: I,
        mut step_fn: F,
    ) -> Result<Tick, TimeTravelError>
    where
        F: FnMut(&mut SimWorld, &I),
    {
        if self.latest_tick.is_none() {
            self.record_initial_keyframe(world)?;
        }
        step_fn(world, &input);
        let tick = world.tick();
        self.record_tick(input, world)?;
        Ok(tick)
    }

    /// Scrubs backward or forward to any `target_tick` inside [`Self::scrubbable_range`].
    ///
    /// Finds the nearest keyframe `<= target_tick`, restores its authoritative [`SimWorld`]
    /// snapshot, deterministically re-simulates forward using recorded inputs up to `target_tick`,
    /// and verifies `reconstructed.state_hash_blake3() == recorded_tick_hash` bit-for-bit on
    /// every replayed tick.
    pub fn scrub_to_tick<F>(
        &self,
        target_tick: Tick,
        mut step_fn: F,
    ) -> Result<ScrubbedFrame, TimeTravelError>
    where
        F: FnMut(&mut SimWorld, &I),
    {
        let (earliest, latest) = self
            .scrubbable_range()
            .ok_or(TimeTravelError::RecorderEmpty)?;
        if target_tick < earliest || target_tick > latest {
            return Err(TimeTravelError::TickOutOfRange {
                target: target_tick,
                earliest,
                latest,
            });
        }

        // Binary search for the nearest keyframe with kf.tick <= target_tick.
        let kf_idx = self.keyframes.partition_point(|kf| kf.tick <= target_tick);
        if kf_idx == 0 {
            return Err(TimeTravelError::NoKeyframeAvailable {
                target: target_tick,
                earliest_keyframe: self.keyframes.front().map(|kf| kf.tick),
            });
        }
        let keyframe = &self.keyframes[kf_idx - 1];

        // Restore SimWorld from keyframe and verify stored keyframe digest.
        let mut reconstructed = keyframe.world_snapshot.clone();
        let restored_hash = reconstructed.state_hash_blake3();
        if restored_hash != keyframe.state_blake3 {
            return Err(TimeTravelError::KeyframeIntegrityFailure {
                tick: keyframe.tick,
                expected_blake3: keyframe.state_blake3,
                actual_blake3: restored_hash,
            });
        }

        let mut replayed_ticks = 0u64;
        if target_tick > keyframe.tick {
            let first_replay_tick =
                keyframe
                    .tick
                    .next()
                    .ok_or(TimeTravelError::MissingRecordedInput {
                        tick: keyframe.tick,
                    })?;
            let start_idx = self
                .input_log
                .binary_search_by_key(&first_replay_tick, |(t, _)| *t)
                .map_err(|_| TimeTravelError::MissingRecordedInput {
                    tick: first_replay_tick,
                })?;

            let steps_needed = target_tick
                .ticks_since(keyframe.tick)
                .ok_or(TimeTravelError::TickOutOfRange {
                    target: target_tick,
                    earliest,
                    latest,
                })?;

            for offset in 0..steps_needed {
                let expected_tick = first_replay_tick.advance(offset).ok_or(
                    TimeTravelError::MissingRecordedInput {
                        tick: first_replay_tick,
                    },
                )?;
                let (logged_tick, input) = self
                    .input_log
                    .get(start_idx + offset as usize)
                    .ok_or(TimeTravelError::MissingRecordedInput {
                        tick: expected_tick,
                    })?;
                if *logged_tick != expected_tick {
                    return Err(TimeTravelError::MissingRecordedInput {
                        tick: expected_tick,
                    });
                }

                step_fn(&mut reconstructed, input);
                if reconstructed.tick() != expected_tick {
                    return Err(TimeTravelError::StepTickMismatch {
                        expected: expected_tick,
                        actual: reconstructed.tick(),
                    });
                }

                let recorded_hash = self
                    .tick_hashes
                    .get(&expected_tick)
                    .copied()
                    .ok_or(TimeTravelError::MissingRecordedHash {
                        tick: expected_tick,
                    })?;
                let actual_hash = reconstructed.state_hash_blake3();
                if actual_hash != recorded_hash {
                    return Err(TimeTravelError::DeterminismDivergence {
                        tick: expected_tick,
                        expected_blake3: recorded_hash,
                        actual_blake3: actual_hash,
                    });
                }

                replayed_ticks += 1;
            }
        }

        let target_recorded_hash = self
            .tick_hashes
            .get(&target_tick)
            .copied()
            .ok_or(TimeTravelError::MissingRecordedHash { tick: target_tick })?;
        let final_hash = reconstructed.state_hash_blake3();
        if final_hash != target_recorded_hash {
            return Err(TimeTravelError::DeterminismDivergence {
                tick: target_tick,
                expected_blake3: target_recorded_hash,
                actual_blake3: final_hash,
            });
        }

        let entity_positions = extract_entity_positions(&reconstructed);
        Ok(ScrubbedFrame {
            target_tick,
            keyframe_tick: keyframe.tick,
            replayed_ticks,
            world: reconstructed,
            verified_blake3: final_hash,
            entity_positions,
        })
    }

    /// Discards all recorded keyframes, inputs, and tick digests strictly after `target_tick`,
    /// resetting the recorder tip to `target_tick` so simulation can branch forward cleanly.
    pub fn truncate_after(&mut self, target_tick: Tick) -> Result<(), TimeTravelError> {
        let (earliest, latest) = self
            .scrubbable_range()
            .ok_or(TimeTravelError::RecorderEmpty)?;
        if target_tick < earliest || target_tick > latest {
            return Err(TimeTravelError::TickOutOfRange {
                target: target_tick,
                earliest,
                latest,
            });
        }
        while self.keyframes.back().is_some_and(|kf| kf.tick > target_tick) {
            self.keyframes.pop_back();
        }
        while self
            .input_log
            .back()
            .is_some_and(|(t, _)| *t > target_tick)
        {
            self.input_log.pop_back();
        }
        self.tick_hashes.retain(|&t, _| t <= target_tick);
        self.latest_tick = Some(target_tick);
        Ok(())
    }

    fn push_keyframe(&mut self, kf: TimeTravelKeyframe) {
        if self.keyframes.len() >= self.config.max_keyframes {
            self.keyframes.pop_front();
        }
        self.keyframes.push_back(kf);
    }

    /// Evicts any unreachable keyframes/inputs/hashes so the retained scrubbable range
    /// `[earliest_keyframe..=latest_tick]` is always contiguous and bounded.
    fn enforce_contiguous_window(&mut self) {
        while self.keyframes.len() > 1 {
            let Some(oldest_kf) = self.keyframes.front() else {
                break;
            };
            let Some((first_input_tick, _)) = self.input_log.front() else {
                break;
            };
            if oldest_kf
                .tick
                .next()
                .is_some_and(|next_needed| next_needed < *first_input_tick)
            {
                self.keyframes.pop_front();
            } else {
                break;
            }
        }

        if let Some(earliest_kf) = self.keyframes.front() {
            let min_tick = earliest_kf.tick;
            while self
                .input_log
                .front()
                .is_some_and(|(t, _)| *t <= min_tick)
            {
                self.input_log.pop_front();
            }
            self.tick_hashes.retain(|&t, _| t >= min_tick);
        }
    }
}

/// Deterministically extracts every alive entity's authoritative [`WorldPos`] from `sim`
/// via the read-only [`nomos_ecs::SimWorldView`] firewall.
pub fn extract_entity_positions(sim: &SimWorld) -> BTreeMap<EntityId, WorldPos> {
    let view = sim.view();
    let target = view.alive_count();
    let mut positions = BTreeMap::new();
    let mut found_alive = 0usize;
    let mut slot = 0u32;
    while found_alive < target {
        if let Some(entity) = view.entity_at_slot(slot) {
            found_alive += 1;
            if let Some(tf) = view.get_component::<SimTransform>(entity) {
                positions.insert(entity, tf.position);
            }
        }
        slot = match slot.checked_add(1) {
            Some(next) => next,
            None => break,
        };
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::I64Vec3;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MultiEntityInput {
        /// Per-entity deterministic displacement impulses in micrometers (`BTreeMap` ordered).
        deltas_um: BTreeMap<EntityId, I64Vec3>,
        /// Optional yaw delta in microradians applied to all alive actors.
        yaw_delta_micro_rad: i32,
        /// Optional entity to despawn on this tick (exercises generational slot recycling).
        despawn_entity: Option<EntityId>,
        /// Whether to spawn a reinforcement entity at a deterministic coordinate.
        spawn_reinforcement_pos: Option<WorldPos>,
    }

    fn step_multi_entity_sim(world: &mut SimWorld, input: &MultiEntityInput) {
        if let Some(dead) = input.despawn_entity {
            world.despawn(dead);
        }
        if let Some(spawn_pos) = input.spawn_reinforcement_pos {
            let newcomer = world.spawn();
            world
                .insert_component(
                    newcomer,
                    SimTransform {
                        position: spawn_pos,
                        yaw_micro_rad: 0,
                        pitch_micro_rad: 0,
                    },
                )
                .expect("insert reinforcement transform");
        }
        for (&entity, &delta) in &input.deltas_um {
            if let Some(mut tf) = world.get_component::<SimTransform>(entity) {
                tf.position = tf.position.saturating_translate(delta);
                tf.yaw_micro_rad = tf.yaw_micro_rad.wrapping_add(input.yaw_delta_micro_rad);
                world
                    .insert_component(entity, tf)
                    .expect("update alive entity transform");
            }
        }
        world.advance_tick().expect("advance simulation tick");
    }

    #[test]
    fn record_120_ticks_multi_entity_and_scrub_arbitrary_ticks_bit_exact() {
        let mut world = SimWorld::new();
        let scout = world.spawn();
        let sentry_a = world.spawn();
        let sentry_b = world.spawn();
        let decoy = world.spawn();

        let initial_positions = [
            (scout, WorldPos::from_meters_i64(0, 0, 0).unwrap()),
            (sentry_a, WorldPos::from_meters_i64(20, 0, -15).unwrap()),
            (sentry_b, WorldPos::from_meters_i64(-12, 3, -40).unwrap()),
            (decoy, WorldPos::from_meters_i64(5, 0, -8).unwrap()),
        ];
        for (entity, position) in initial_positions {
            world
                .insert_component(
                    entity,
                    SimTransform {
                        position,
                        yaw_micro_rad: 0,
                        pitch_micro_rad: 0,
                    },
                )
                .unwrap();
        }

        let config = TimeTravelConfig {
            keyframe_interval: 15,
            max_keyframes: 16,
            max_input_entries: 256,
        };
        let mut recorder = TimeTravelRecorder::with_initial_state(config, &world)
            .expect("create recorder with initial baseline");

        // Keep ground-truth hashes and positions for every single tick 0..=120.
        let mut ground_truth_hashes = BTreeMap::new();
        let mut ground_truth_positions = BTreeMap::new();
        ground_truth_hashes.insert(Tick(0), world.state_hash_blake3());
        ground_truth_positions.insert(Tick(0), extract_entity_positions(&world));

        for t in 1_u64..=120 {
            let mut deltas_um = BTreeMap::new();
            let dir = if t % 30 < 15 { 1_i64 } else { -1_i64 };
            deltas_um.insert(scout, I64Vec3::new(250_000 * dir, 0, -400_000));
            deltas_um.insert(sentry_a, I64Vec3::new(-125_000, 10_000 * dir, 180_000));
            deltas_um.insert(sentry_b, I64Vec3::new(80_000, 0, -90_000 * dir));
            deltas_um.insert(decoy, I64Vec3::new(0, 5_000, -10_000));

            let input = MultiEntityInput {
                deltas_um,
                yaw_delta_micro_rad: ((t as i32) * 1_234) % 50_000,
                despawn_entity: (t == 42).then_some(decoy),
                spawn_reinforcement_pos: (t == 75)
                    .then(|| WorldPos::from_meters_i64(64, 1, -64).unwrap()),
            };

            let recorded_tick = recorder
                .step_and_record(&mut world, input, step_multi_entity_sim)
                .expect("step and record tick");
            assert_eq!(recorded_tick, Tick(t));

            ground_truth_hashes.insert(Tick(t), world.state_hash_blake3());
            ground_truth_positions.insert(Tick(t), extract_entity_positions(&world));
        }

        assert_eq!(recorder.scrubbable_range(), Some((Tick(0), Tick(120))));
        assert_eq!(recorder.input_log().len(), 120);
        assert_eq!(
            recorder.keyframe_ticks(),
            vec![
                Tick(0),
                Tick(15),
                Tick(30),
                Tick(45),
                Tick(60),
                Tick(75),
                Tick(90),
                Tick(105),
                Tick(120)
            ]
        );

        // Scrub backward and forward in arbitrary non-monotonic order, including tick 17, 63, 119!
        let probe_ticks = [119, 17, 63, 0, 42, 43, 74, 75, 76, 90, 120, 1, 63, 17];
        for t in probe_ticks {
            let target = Tick(t);
            let scrubbed = recorder
                .scrub_to_tick(target, step_multi_entity_sim)
                .expect("bit-exact scrub succeeds");

            assert_eq!(scrubbed.target_tick, target);
            assert_eq!(scrubbed.world.tick(), target);
            assert_eq!(scrubbed.verified_blake3, ground_truth_hashes[&target]);
            assert_eq!(
                scrubbed.world.state_hash_blake3(),
                ground_truth_hashes[&target]
            );
            assert_eq!(scrubbed.entity_positions, ground_truth_positions[&target]);
            assert_eq!(scrubbed.keyframe_tick, Tick((t / 15) * 15));
            assert_eq!(scrubbed.replayed_ticks, t % 15);
        }

        // Verify ALL 121 ticks (0..=120) match bit-for-bit across full timeline sweep.
        for t in 0_u64..=120 {
            let scrubbed = recorder
                .scrub_to_tick(Tick(t), step_multi_entity_sim)
                .expect("every tick 0..=120 scrubs cleanly");
            assert_eq!(scrubbed.verified_blake3, ground_truth_hashes[&Tick(t)]);
        }
    }

    #[test]
    fn bounded_ring_buffer_evicts_cleanly_and_detects_nondeterministic_step_divergence() {
        let mut world = SimWorld::new();
        let actor = world.spawn();
        world
            .insert_component(
                actor,
                SimTransform {
                    position: WorldPos::ZERO,
                    yaw_micro_rad: 0,
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();

        // Small bounded ring buffer: max 3 keyframes, interval 10, max 25 inputs.
        let config = TimeTravelConfig {
            keyframe_interval: 10,
            max_keyframes: 3,
            max_input_entries: 25,
        };
        let mut recorder = TimeTravelRecorder::with_initial_state(config, &world).unwrap();

        let mut expected_hashes = BTreeMap::new();
        expected_hashes.insert(Tick(0), world.state_hash_blake3());

        let step_actor = |w: &mut SimWorld, dx_um: &i64| {
            let mut tf = w.get_component::<SimTransform>(actor).unwrap();
            tf.position = tf.position.saturating_translate(I64Vec3::new(*dx_um, 0, 0));
            w.insert_component(actor, tf).unwrap();
            w.advance_tick().unwrap();
        };

        for t in 1_u64..=55 {
            recorder
                .step_and_record(&mut world, (t as i64) * 1_000, step_actor)
                .unwrap();
            expected_hashes.insert(Tick(t), world.state_hash_blake3());
        }

        // Ring buffers stay strictly within configured capacity bounds.
        assert!(recorder.keyframes().len() <= config.max_keyframes);
        assert!(recorder.input_log_len() <= config.max_input_entries);

        let (earliest, latest) = recorder.scrubbable_range().expect("non-empty range");
        assert_eq!(latest, Tick(55));
        assert!(earliest > Tick(0), "oldest keyframes should have been evicted");

        // Scrubbing evicted tick fails cleanly with TickOutOfRange.
        assert_eq!(
            recorder.scrub_to_tick(Tick(0), step_actor).unwrap_err(),
            TimeTravelError::TickOutOfRange {
                target: Tick(0),
                earliest,
                latest,
            }
        );

        // Every single tick inside [earliest..=latest] scrubs with 100% BLAKE3 bit-exactness!
        for t in earliest.0..=latest.0 {
            let frame = recorder.scrub_to_tick(Tick(t), step_actor).unwrap();
            assert_eq!(frame.verified_blake3, expected_hashes[&Tick(t)]);
        }

        // Inject a 1-micrometer non-deterministic drift on tick 53 -> MUST detect exact divergence tick!
        let buggy_step = |w: &mut SimWorld, dx_um: &i64| {
            let drift = if w.tick() == Tick(52) { 1_i64 } else { 0_i64 };
            let mut tf = w.get_component::<SimTransform>(actor).unwrap();
            tf.position = tf
                .position
                .saturating_translate(I64Vec3::new(*dx_um + drift, 0, 0));
            w.insert_component(actor, tf).unwrap();
            w.advance_tick().unwrap();
        };

        let err = recorder
            .scrub_to_tick(Tick(55), buggy_step)
            .expect_err("1um divergence MUST be caught");
        match err {
            TimeTravelError::DeterminismDivergence {
                tick,
                expected_blake3,
                actual_blake3,
            } => {
                assert_eq!(tick, Tick(53));
                assert_eq!(expected_blake3, expected_hashes[&Tick(53)]);
                assert_ne!(expected_blake3, actual_blake3);
            }
            other => panic!("expected DeterminismDivergence at tick 53, got {other:?}"),
        }
    }

    #[test]
    fn truncate_after_supports_branched_recording_and_double_rewind_bit_exact() {
        let mut world = SimWorld::new();
        let actor = world.spawn();
        world
            .insert_component(
                actor,
                SimTransform {
                    position: WorldPos::ZERO,
                    yaw_micro_rad: 0,
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();

        let config = TimeTravelConfig {
            keyframe_interval: 5,
            max_keyframes: 16,
            max_input_entries: 128,
        };
        let mut recorder = TimeTravelRecorder::with_initial_state(config, &world).unwrap();
        let step_actor = |w: &mut SimWorld, dx_um: &i64| {
            let mut tf = w.get_component::<SimTransform>(actor).unwrap();
            tf.position = tf.position.saturating_translate(I64Vec3::new(*dx_um, 0, 0));
            w.insert_component(actor, tf).unwrap();
            w.advance_tick().unwrap();
        };

        let mut initial_hashes = BTreeMap::new();
        initial_hashes.insert(Tick(0), world.state_hash_blake3());
        for t in 1_u64..=20 {
            recorder
                .step_and_record(&mut world, 10_000, step_actor)
                .unwrap();
            initial_hashes.insert(Tick(t), world.state_hash_blake3());
        }

        // First rewind: 20 -> 12 and truncate.
        let scrub_12 = recorder.scrub_to_tick(Tick(12), step_actor).unwrap();
        assert_eq!(scrub_12.verified_blake3, initial_hashes[&Tick(12)]);
        world = scrub_12.world;
        recorder.truncate_after(Tick(12)).unwrap();
        assert_eq!(recorder.scrubbable_range(), Some((Tick(0), Tick(12))));

        // Branch forward with different inputs (25_000 um/tick) for 10 ticks -> Tick(22).
        let mut branch_hashes = BTreeMap::new();
        branch_hashes.insert(Tick(12), world.state_hash_blake3());
        for t in 13_u64..=22 {
            recorder
                .step_and_record(&mut world, 25_000, step_actor)
                .unwrap();
            branch_hashes.insert(Tick(t), world.state_hash_blake3());
        }
        assert_ne!(branch_hashes[&Tick(20)], initial_hashes[&Tick(20)]);

        // Second rewind across branch boundary: 22 -> 17 and 22 -> 7 must both be bit-exact!
        let scrub_17 = recorder.scrub_to_tick(Tick(17), step_actor).unwrap();
        assert_eq!(scrub_17.verified_blake3, branch_hashes[&Tick(17)]);
        let scrub_7 = recorder.scrub_to_tick(Tick(7), step_actor).unwrap();
        assert_eq!(scrub_7.verified_blake3, initial_hashes[&Tick(7)]);

        // Out-of-range truncate fails cleanly.
        assert!(matches!(
            recorder.truncate_after(Tick(99)),
            Err(TimeTravelError::TickOutOfRange { .. })
        ));
    }
}
