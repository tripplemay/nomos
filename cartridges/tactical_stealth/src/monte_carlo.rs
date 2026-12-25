//! L2 64x Human-Error Monte Carlo Difficulty Grader.
//!
//! Uses pure-integer deterministic `SplitMix64` + `XorShift64Star` PRNGs (ZERO `rand` crate,
//! ZERO OS entropy, ZERO floating-point divergence across macOS ARM64, x86_64, and `wasm32`).
//!
//! Simulates 64 human-imperfect playthroughs of Mission 01 (*《清河驿夜袭》*) perturbing the
//! 4D Space-Time A* stealth plan with realistic human start jitter, cover-peek hesitation,
//! reaction latency, and rifle aim scatter while strictly enforcing L2 [`ModernAmmoStock`]
//! conservation on every single round fired.

use nomos_core::{Tick, WorldPos, MICROMETERS_PER_METER};
use serde::{Deserialize, Serialize};

use crate::mission::M01_INITIAL_MODERN_ROUNDS;
use crate::verifier_4d::{verify_m01_qinghe_stealth, DEFAULT_TICKS_PER_BUCKET};
use crate::vision::{
    build_m01_qinghe_sentries, extract_scene_occluders, is_point_in_sentry_vision,
    load_m01_resolved_scene, CourtyardGridSpec, VisionInterlockGraph,
};
use crate::ModernAmmoStock;

/// Default canonical Monte Carlo sample count (`64` runs).
pub const MONTE_CARLO_RUNS: u32 = 64;

/// Default fixed deterministic seed for Mission 01 difficulty grading (`"QINGHE_1122"`).
pub const M01_MONTE_CARLO_DEFAULT_SEED: u64 = 0x5149_4E47_4845_1122;

/// Pure deterministic `SplitMix64` state mixer (zero OS entropy, identical on Native & WASM32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Pure deterministic `XorShift64Star` PRNG seeded via [`SplitMix64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    /// Seeds `XorShift64Star` deterministically from `seed` via [`SplitMix64`].
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mixed = sm.next_u64();
        Self {
            state: if mixed == 0 {
                0x2545_f491_4f6c_dd1d
            } else {
                mixed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Deterministic integer in `[0, upper_exclusive)`.
    #[inline]
    pub fn next_bounded_u32(&mut self, upper_exclusive: u32) -> u32 {
        if upper_exclusive <= 1 {
            return 0;
        }
        // Lemire-style high-64 fixed-point scaling (100% platform identical integer ops).
        (((u128::from(self.next_u64() >> 32)) * u128::from(upper_exclusive)) >> 32) as u32
    }

    /// Deterministic signed integer in `[-max_abs, +max_abs]`.
    #[inline]
    pub fn next_signed_i32(&mut self, max_abs: i32) -> i32 {
        if max_abs <= 0 {
            return 0;
        }
        let span = (max_abs as u32) * 2 + 1;
        (self.next_bounded_u32(span) as i32) - max_abs
    }
}

/// Objective difficulty band derived from the 64x human-error Monte Carlo distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DifficultyGrade {
    /// Clear rate > `920‰` — overly forgiving / exploitable.
    Trivial,
    /// Clear rate in `550‰..=920‰` — target tactical stealth balance band.
    BalancedTactical,
    /// Clear rate in `250‰..550‰` — punishing veteran challenge.
    Hardcore,
    /// Clear rate < `250‰` — overtuned or broken timing window.
    Unfair,
}

impl DifficultyGrade {
    #[inline]
    pub const fn from_clear_rate_permille(clear_rate_permille: u32) -> Self {
        if clear_rate_permille > 920 {
            Self::Trivial
        } else if clear_rate_permille >= 550 {
            Self::BalancedTactical
        } else if clear_rate_permille >= 250 {
            Self::Hardcore
        } else {
            Self::Unfair
        }
    }
}

/// Tunable human-error perturbation parameters for Monte Carlo difficulty grading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonteCarloConfig {
    pub runs: u32,
    pub base_seed: u64,
    pub initial_ammo: u32,
    /// Maximum random start delay in time buckets (`0..=max_start_delay_buckets`).
    pub max_start_delay_buckets: u32,
    /// Probability per waypoint step (permille) of human hesitation (+1 bucket delay).
    pub hesitation_prob_permille: u32,
    /// Probability per exposed corner step (permille) of lateral path wobble (±1 m).
    pub lateral_wobble_prob_permille: u32,
    /// Human reaction latency when spotted (`1..=max_reaction_latency_ticks`).
    pub max_reaction_latency_ticks: u32,
    /// Maximum rifle aim scatter magnitude in microradians (`±max_aim_scatter_micro_rad`).
    pub max_aim_scatter_micro_rad: i32,
}

impl MonteCarloConfig {
    /// Canonical Mission 01 (`64` runs) human-error profile.
    pub const fn m01_default(base_seed: u64) -> Self {
        Self {
            runs: MONTE_CARLO_RUNS,
            base_seed,
            initial_ammo: M01_INITIAL_MODERN_ROUNDS,
            max_start_delay_buckets: 2,
            hesitation_prob_permille: 16,
            lateral_wobble_prob_permille: 18,
            max_reaction_latency_ticks: 6,
            max_aim_scatter_micro_rad: 85_000, // ~4.9 deg human stress aim scatter
        }
    }
}

/// Detailed telemetry of one deterministic Monte Carlo playthrough.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonteCarloRunSummary {
    pub run_index: u32,
    pub cleared: bool,
    pub stealth_ghost: bool,
    pub ammo_expended: u32,
    pub remaining_ammo: u32,
    pub alerts_triggered: u32,
    pub final_tick: Tick,
    pub ammo_conservation_valid: bool,
}

/// Aggregate L2 64x Human-Error Monte Carlo Difficulty Report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonteCarloDifficultyReport {
    pub runs: u32,
    pub clear_rate_permille: u32,
    pub stealth_ghost_rate_permille: u32,
    pub median_ammo_expended: u32,
    pub avg_alerts_triggered_permille: u32,
    pub grade: DifficultyGrade,
    pub report_blake3: [u8; 32],
}

/// Executes the L2 64x Human-Error Monte Carlo difficulty grader on Mission 01 (`m01_qinghe_relay`),
/// returning both the aggregate [`MonteCarloDifficultyReport`] and every per-run summary.
pub fn grade_m01_monte_carlo_with_config(
    config: MonteCarloConfig,
) -> (MonteCarloDifficultyReport, Vec<MonteCarloRunSummary>) {
    let lockfile = load_m01_resolved_scene();
    let sentries = build_m01_qinghe_sentries(&lockfile);
    let baseline = verify_m01_qinghe_stealth();
    grade_scene_monte_carlo(&lockfile, &sentries, &baseline, config)
}

/// Shared deterministic 64x Human-Error Monte Carlo difficulty grader for any campaign scene.
pub fn grade_scene_monte_carlo(
    lockfile: &nomos_world_ir::ResolvedSceneLockfile,
    sentries: &[crate::vision::JinSentrySpec],
    baseline: &crate::verifier_4d::SpaceTimeVerificationReport,
    config: MonteCarloConfig,
) -> (MonteCarloDifficultyReport, Vec<MonteCarloRunSummary>) {
    let occluders = extract_scene_occluders(lockfile);
    let tpb = DEFAULT_TICKS_PER_BUCKET;

    let mut run_summaries = Vec::with_capacity(config.runs as usize);
    let mut ammo_expended_samples = Vec::with_capacity(config.runs as usize);
    let mut cleared_count = 0u32;
    let mut ghost_count = 0u32;
    let mut total_alerts = 0u64;

    let mut seed_gen = SplitMix64::new(config.base_seed);

    for run_idx in 0..config.runs {
        let run_seed = seed_gen.next_u64() ^ (u64::from(run_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut rng = XorShift64Star::from_seed(run_seed);

        let mut ammo = ModernAmmoStock::new_expedition_loadout(config.initial_ammo);
        let mut sentry_alive = vec![true; sentries.len()];
        let mut sentry_alertness = vec![0u32; sentries.len()];
        let mut alerts_triggered = 0u32;
        let mut scout_hp: i32 = 100;
        let mut cleared = false;

        // Per-run human start timing jitter: most players watch the opening patrol rhythm
        // (~55% start on beat, ~30% drift by 1 bucket, ~15% drift by 2+ buckets).
        let start_roll = rng.next_bounded_u32(1000);
        let mut time_offset_buckets = if config.max_start_delay_buckets == 0 || start_roll < 550 {
            0
        } else if start_roll < 850 || config.max_start_delay_buckets == 1 {
            1
        } else {
            2.min(config.max_start_delay_buckets)
        };
        let reaction_latency_ticks = 1 + rng.next_bounded_u32(config.max_reaction_latency_ticks.max(1));
        let mut last_tick = Tick::GENESIS;

        if baseline.solvable {
            for (step_idx, &(base_gx, base_gz, base_bucket)) in
                baseline.path_waypoints.iter().enumerate()
            {
                // Occasional human hesitation pause before stepping forward.
                if step_idx > 0
                    && rng.next_bounded_u32(1000) < config.hesitation_prob_permille
                {
                    time_offset_buckets += 1;
                }

                // Occasional slight lateral wobble away from tight wall cover when moving in open.
                let mut gx = base_gx;
                let gz = base_gz;
                if step_idx > 2
                    && step_idx + 2 < baseline.path_waypoints.len()
                    && rng.next_bounded_u32(1000) < config.lateral_wobble_prob_permille
                {
                    let nudge = if gx < 0 { 1 } else { -1 };
                    let cand_x = gx + nudge;
                    let x_um = i64::from(cand_x) * MICROMETERS_PER_METER;
                    let z_um = i64::from(gz) * MICROMETERS_PER_METER;
                    let hits_wall = occluders.iter().any(|occ| {
                        occ.min_um[1] <= 0
                            && occ.max_um[1] > 0
                            && occ.contains_xz_expanded_strict(x_um, z_um, 350_000)
                    });
                    if !hits_wall {
                        gx = cand_x;
                    }
                }

                let cur_bucket = base_bucket + time_offset_buckets;
                let cur_tick = Tick(u64::from(cur_bucket) * u64::from(tpb));
                last_tick = cur_tick;
                let scout_pos = WorldPos::from_meters_i64(i64::from(gx), 0, i64::from(gz))
                    .expect("valid scout pos");

                // Check every living sentry's vision cone at this perturbed space-time coordinate.
                let mut spotters = Vec::new();
                for (s_idx, sentry) in sentries.iter().enumerate() {
                    if !sentry_alive[s_idx] {
                        continue;
                    }
                    let (s_pos, s_yaw) = sentry.pose_at_tick(cur_tick);
                    if is_point_in_sentry_vision(s_pos, s_yaw, sentry.vision, scout_pos, &occluders)
                    {
                        spotters.push((s_idx, s_pos));
                    } else {
                        sentry_alertness[s_idx] = sentry_alertness[s_idx].saturating_sub(60);
                    }
                }

                // Handle human panic / suppressed rifle engagement when spotted!
                for (s_idx, s_pos) in spotters {
                    if !sentry_alive[s_idx] {
                        continue;
                    }
                    // Alert builds proportionally to human reaction latency before scout shoots back.
                    let build = 420 + reaction_latency_ticks * 105;
                    let was_alarmed = sentry_alertness[s_idx] >= 1000;
                    sentry_alertness[s_idx] =
                        sentry_alertness[s_idx].saturating_add(build).min(1000);

                    if !was_alarmed && sentry_alertness[s_idx] >= 1000 {
                        alerts_triggered += 1;
                    }

                    // Human operator attempts up to 2 conserved suppressed shots to silence the spotter.
                    let [dx, _, dz] = s_pos.delta_um_i128(scout_pos);
                    let dist_um = ((dx * dx + dz * dz) as u128).isqrt();
                    let dist_m = ((dist_um / 1_000_000).max(1)) as u32;
                    // Angular half-width of torso target shrinks with distance (`~45,000 μrad` at 8 m).
                    let hit_window_micro_rad =
                        (360_000_u32 / dist_m.max(4)).clamp(22_000, 95_000) as i32;

                    for attempt in 0..2 {
                        if !sentry_alive[s_idx] || ammo.current_rounds == 0 {
                            break;
                        }
                        // Strict L2 conservation on every single shot!
                        ammo = ammo
                            .try_consume_rounds(1)
                            .expect("ammo checked > 0 before firing");
                        let scatter = rng.next_signed_i32(config.max_aim_scatter_micro_rad);
                        if scatter.abs() <= hit_window_micro_rad {
                            sentry_alive[s_idx] = false;
                            // Check if any living sentry witnessed this open takedown via VisionInterlockGraph!
                            let graph = VisionInterlockGraph::build(
                                sentries,
                                &occluders,
                                cur_tick,
                                0,
                                CourtyardGridSpec::m01_default(),
                            );
                            for obs_idx in graph.observers_covering(s_idx) {
                                if sentry_alive[obs_idx] {
                                    let prev_obs_alarm = sentry_alertness[obs_idx] >= 1000;
                                    sentry_alertness[obs_idx] =
                                        sentry_alertness[obs_idx].saturating_add(750).min(1000);
                                    if !prev_obs_alarm && sentry_alertness[obs_idx] >= 1000 {
                                        alerts_triggered += 1;
                                    }
                                    // Interlocked witness immediately looses suppressing bolt at the shooter!
                                    let witness_dmg = 25 + (rng.next_bounded_u32(15) as i32);
                                    scout_hp -= witness_dmg;
                                }
                            }
                        } else if attempt == 0 {
                            // Missed first shot exposes the scout to return fire and escalates alertness!
                            let prev_a = sentry_alertness[s_idx] >= 1000;
                            sentry_alertness[s_idx] =
                                sentry_alertness[s_idx].saturating_add(450).min(1000);
                            if !prev_a && sentry_alertness[s_idx] >= 1000 {
                                alerts_triggered += 1;
                            }
                            let snap_dmg = 20 + (rng.next_bounded_u32(15) as i32);
                            scout_hp -= snap_dmg;
                        }
                    }

                    // If sentry survived and reached full alarm, Jin crossbow counter-fire severely wounds the scout.
                    if sentry_alive[s_idx] && sentry_alertness[s_idx] >= 1000 {
                        let elevation_bonus = if sentries[s_idx].vision.floor_cutaway_layer > 0 {
                            15
                        } else {
                            0
                        };
                        let dmg = 40 + elevation_bonus + (rng.next_bounded_u32(20) as i32);
                        scout_hp -= dmg;
                    }
                }

                // Garrison-wide crossfire pressure when multiple sentries are on full alarm.
                let active_alarmed = sentry_alive
                    .iter()
                    .zip(sentry_alertness.iter())
                    .filter(|(&alive, &a)| alive && a >= 1000)
                    .count() as i32;
                if active_alarmed >= 2 {
                    scout_hp -= 30 * active_alarmed;
                }

                if scout_hp <= 0 {
                    cleared = false;
                    break;
                }

                if step_idx + 1 == baseline.path_waypoints.len() {
                    cleared = true;
                }
            }
        }

        let ammo_conservation_valid = ammo.verify_conservation_invariant().is_ok();
        let stealth_ghost = cleared && alerts_triggered == 0 && ammo.expended_rounds == 0;

        if cleared {
            cleared_count += 1;
        }
        if stealth_ghost {
            ghost_count += 1;
        }
        total_alerts += u64::from(alerts_triggered);
        ammo_expended_samples.push(ammo.expended_rounds);

        run_summaries.push(MonteCarloRunSummary {
            run_index: run_idx,
            cleared,
            stealth_ghost,
            ammo_expended: ammo.expended_rounds,
            remaining_ammo: ammo.current_rounds,
            alerts_triggered,
            final_tick: last_tick,
            ammo_conservation_valid,
        });
    }

    let runs = config.runs.max(1);
    let clear_rate_permille = (cleared_count * 1000) / runs;
    let stealth_ghost_rate_permille = (ghost_count * 1000) / runs;
    let avg_alerts_triggered_permille = ((total_alerts * 1000) / u64::from(runs)) as u32;

    ammo_expended_samples.sort_unstable();
    let median_ammo_expended = if ammo_expended_samples.is_empty() {
        0
    } else {
        let mid = ammo_expended_samples.len() / 2;
        if ammo_expended_samples.len() % 2 == 1 {
            ammo_expended_samples[mid]
        } else {
            (ammo_expended_samples[mid - 1] + ammo_expended_samples[mid]) / 2
        }
    };

    let grade = DifficultyGrade::from_clear_rate_permille(clear_rate_permille);

    // Deterministic BLAKE3 digest over all 64 run outcomes + aggregate metrics.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_QINGHE_M01_MONTE_CARLO_V1");
    hasher.update(&config.runs.to_le_bytes());
    hasher.update(&config.base_seed.to_le_bytes());
    hasher.update(&config.initial_ammo.to_le_bytes());
    hasher.update(&clear_rate_permille.to_le_bytes());
    hasher.update(&stealth_ghost_rate_permille.to_le_bytes());
    hasher.update(&median_ammo_expended.to_le_bytes());
    hasher.update(&avg_alerts_triggered_permille.to_le_bytes());
    hasher.update(&[grade as u8]);
    for s in &run_summaries {
        hasher.update(&s.run_index.to_le_bytes());
        hasher.update(&[
            u8::from(s.cleared),
            u8::from(s.stealth_ghost),
            u8::from(s.ammo_conservation_valid),
        ]);
        hasher.update(&s.ammo_expended.to_le_bytes());
        hasher.update(&s.remaining_ammo.to_le_bytes());
        hasher.update(&s.alerts_triggered.to_le_bytes());
        hasher.update(&s.final_tick.0.to_le_bytes());
    }
    let report_blake3 = *hasher.finalize().as_bytes();

    let report = MonteCarloDifficultyReport {
        runs: config.runs,
        clear_rate_permille,
        stealth_ghost_rate_permille,
        median_ammo_expended,
        avg_alerts_triggered_permille,
        grade,
        report_blake3,
    };

    (report, run_summaries)
}

/// Runs the canonical 64x human-error Monte Carlo difficulty grader on Mission 01.
pub fn grade_m01_monte_carlo(base_seed: u64) -> MonteCarloDifficultyReport {
    grade_m01_monte_carlo_with_config(MonteCarloConfig::m01_default(base_seed)).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monte_carlo_64x_grader_is_bit_exact_and_conserves_modern_ammo() {
        let cfg = MonteCarloConfig::m01_default(M01_MONTE_CARLO_DEFAULT_SEED);
        let (report_a, runs_a) = grade_m01_monte_carlo_with_config(cfg);
        let (report_b, runs_b) = grade_m01_monte_carlo_with_config(cfg);

        // 100% deterministic repeatability across invocations (identical BLAKE3 digest)
        assert_eq!(report_a, report_b);
        assert_eq!(report_a.report_blake3, report_b.report_blake3);
        assert_eq!(runs_a, runs_b);
        assert_eq!(report_a.runs, 64);
        assert_eq!(runs_a.len(), 64);

        // Strict L2 ModernAmmoStock conservation across every single one of the 64 runs
        for run in &runs_a {
            assert!(
                run.ammo_conservation_valid,
                "run {} violated L2 ammo conservation!",
                run.run_index
            );
            assert_eq!(
                run.ammo_expended + run.remaining_ammo,
                cfg.initial_ammo,
                "run {} supply sum drifted!",
                run.run_index
            );
        }

        // Verify non-degenerate balanced tactical distribution (real ghost runs, real alert risk,
        // neither trivial >920‰ nor unfair <250‰)
        assert_eq!(
            report_a.grade,
            DifficultyGrade::BalancedTactical,
            "expected BalancedTactical Mission 01 difficulty, got {:?} (clear={}‰, ghost={}‰, median_ammo={}, avg_alerts={}‰)",
            report_a.grade,
            report_a.clear_rate_permille,
            report_a.stealth_ghost_rate_permille,
            report_a.median_ammo_expended,
            report_a.avg_alerts_triggered_permille
        );
        assert!(
            report_a.stealth_ghost_rate_permille > 0
                && report_a.stealth_ghost_rate_permille < report_a.clear_rate_permille,
            "expected mixed ghost + tactical clears, got ghost={}‰ clear={}‰",
            report_a.stealth_ghost_rate_permille,
            report_a.clear_rate_permille
        );
        assert!(
            report_a.avg_alerts_triggered_permille > 0,
            "expected non-zero alert pressure under human error"
        );

        // Different seed produces distinct digest
        let report_other = grade_m01_monte_carlo(M01_MONTE_CARLO_DEFAULT_SEED ^ 0xDEAD_BEEF);
        assert_ne!(report_a.report_blake3, report_other.report_blake3);
    }
}
