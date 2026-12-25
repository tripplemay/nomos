//! Deterministic pure-integer CPU Motion Matching database & trajectory query solver.

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};

use crate::graph::{wrap_delta_yaw_micro_rad, AnimGraphDocument};
use crate::TrajectoryQueryPoint;

/// Single indexed locomotion pose feature inside a [`MotionMatchingDatabase`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionPoseFeature {
    pub clip_id: String,
    pub frame_index: u32,
    /// Character root linear velocity `[vx, vy, vz]` in micrometers per second.
    pub velocity_um_per_s: [i64; 3],
    /// Future root trajectory samples relative to this pose's origin.
    pub future_trajectory: Vec<TrajectoryQueryPoint>,
}

/// Integer cost-function weights for deterministic Motion Matching selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionMatchWeights {
    /// Weight per millimeter of future trajectory position error.
    pub trajectory_pos_weight: u64,
    /// Weight per milliradian of future facing yaw error.
    pub trajectory_yaw_weight: u64,
    /// Weight per millimeter/second of current velocity error.
    pub velocity_weight: u64,
}

impl Default for MotionMatchWeights {
    fn default() -> Self {
        Self {
            trajectory_pos_weight: 10,
            trajectory_yaw_weight: 4,
            velocity_weight: 6,
        }
    }
}

/// Optimal clip & frame selected by [`MotionMatchingDatabase::query_best_frame`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionMatchResult {
    pub clip_id: String,
    pub frame_index: u32,
    pub cost: u128,
}

/// Deterministic CPU Motion Matching feature database.
///
/// Evaluates pure-integer `u128` feature distance across all indexed frames and breaks ties
/// strictly lexicographically on `(cost, clip_id, frame_index)` for cross-platform bit parity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionMatchingDatabase {
    pub weights: MotionMatchWeights,
    entries: Vec<MotionPoseFeature>,
}

impl MotionMatchingDatabase {
    /// Creates an empty [`MotionMatchingDatabase`] with the given cost weights.
    pub fn new(weights: MotionMatchWeights) -> Self {
        Self {
            weights,
            entries: Vec::new(),
        }
    }

    /// Returns the number of indexed pose features.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` iff no pose features are indexed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts a pose feature into the database.
    pub fn add_feature(&mut self, feature: MotionPoseFeature) {
        self.entries.push(feature);
    }

    /// Automatically bakes deterministic locomotion pose features from all clips in an
    /// [`AnimGraphDocument`] at every tick `0..clip.duration_ticks`.
    pub fn from_anim_graph(
        graph: &AnimGraphDocument,
        future_offsets_ticks: &[u32],
        weights: MotionMatchWeights,
    ) -> Self {
        let mut db = Self::new(weights);
        for clip in graph.clips.values() {
            let hz = i64::from(clip.sample_rate_hz.max(1));
            for frame in 0..clip.duration_ticks {
                let (p0, y0) = clip.sample_root_at(frame);
                let next_tick = frame.saturating_add(1);
                let (p1, _) = clip.sample_root_at(next_tick);
                let vel = [
                    (p1[0] - p0[0]).saturating_mul(hz),
                    (p1[1] - p0[1]).saturating_mul(hz),
                    (p1[2] - p0[2]).saturating_mul(hz),
                ];

                let mut future_trajectory = Vec::with_capacity(future_offsets_ticks.len());
                for &offset in future_offsets_ticks {
                    let (pf, yf) = clip.sample_root_at(frame.saturating_add(offset));
                    let rel_pos = WorldPos::from_micrometers(
                        pf[0].saturating_sub(p0[0]),
                        pf[1].saturating_sub(p0[1]),
                        pf[2].saturating_sub(p0[2]),
                    );
                    let rel_yaw = wrap_delta_yaw_micro_rad(i64::from(yf) - i64::from(y0));
                    future_trajectory.push(TrajectoryQueryPoint {
                        future_offset_ticks: offset,
                        target_pos: rel_pos,
                        facing_yaw_micro_rad: rel_yaw,
                    });
                }

                db.add_feature(MotionPoseFeature {
                    clip_id: clip.clip_id.clone(),
                    frame_index: frame,
                    velocity_um_per_s: vel,
                    future_trajectory,
                });
            }
        }
        db
    }

    /// Selects the lowest-cost `(clip_id, frame_index)` matching `query_trajectory` and
    /// `current_vel_um_per_s`, breaking ties strictly by `(cost, clip_id, frame_index)`.
    pub fn query_best_frame(
        &self,
        query_trajectory: &[TrajectoryQueryPoint],
        current_vel_um_per_s: [i64; 3],
    ) -> Option<MotionMatchResult> {
        let mut best: Option<(&MotionPoseFeature, u128)> = None;

        for entry in &self.entries {
            let cost = self.compute_cost(entry, query_trajectory, current_vel_um_per_s);
            let is_better = match best {
                None => true,
                Some((best_entry, best_cost)) => {
                    (cost, entry.clip_id.as_str(), entry.frame_index)
                        < (best_cost, best_entry.clip_id.as_str(), best_entry.frame_index)
                }
            };
            if is_better {
                best = Some((entry, cost));
            }
        }

        best.map(|(entry, cost)| MotionMatchResult {
            clip_id: entry.clip_id.clone(),
            frame_index: entry.frame_index,
            cost,
        })
    }

    fn compute_cost(
        &self,
        entry: &MotionPoseFeature,
        query_trajectory: &[TrajectoryQueryPoint],
        current_vel_um_per_s: [i64; 3],
    ) -> u128 {
        // Velocity L1 error in mm/s.
        let mut vel_err_mm_s = 0_u128;
        for axis in 0..3 {
            let diff = (i128::from(entry.velocity_um_per_s[axis])
                - i128::from(current_vel_um_per_s[axis]))
            .unsigned_abs();
            vel_err_mm_s = vel_err_mm_s.saturating_add(diff / 1_000);
        }
        let mut total = vel_err_mm_s.saturating_mul(u128::from(self.weights.velocity_weight));

        // Trajectory position (mm) + facing yaw (mrad) error matched by closest future_offset_ticks.
        for q_pt in query_trajectory {
            if let Some(e_pt) = find_closest_trajectory_point(&entry.future_trajectory, q_pt.future_offset_ticks) {
                let pos_mm = e_pt.target_pos.manhattan_distance_um(q_pt.target_pos) / 1_000;
                let dyaw_urad = wrap_delta_yaw_micro_rad(
                    i64::from(e_pt.facing_yaw_micro_rad) - i64::from(q_pt.facing_yaw_micro_rad),
                )
                .unsigned_abs();
                let dyaw_mrad = u128::from(dyaw_urad) / 1_000;

                total = total
                    .saturating_add(pos_mm.saturating_mul(u128::from(self.weights.trajectory_pos_weight)))
                    .saturating_add(dyaw_mrad.saturating_mul(u128::from(self.weights.trajectory_yaw_weight)));
            } else {
                // Penalize missing trajectory horizon deterministically.
                total = total.saturating_add(1_000_000_u128);
            }
        }

        total
    }
}

fn find_closest_trajectory_point(
    points: &[TrajectoryQueryPoint],
    target_offset_ticks: u32,
) -> Option<&TrajectoryQueryPoint> {
    points.iter().min_by_key(|p| {
        (
            p.future_offset_ticks.abs_diff(target_offset_ticks),
            p.future_offset_ticks,
        )
    })
}
