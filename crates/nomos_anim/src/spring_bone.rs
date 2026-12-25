//! **PRESENTATION-DOMAIN ONLY** damped Spring-Bone Verlet chain (cloth, hair, tassels, ropes).
//!
//! # Dual-Domain Firewall Contract (`AGENTS.md` §2)
//! [`SpringBoneChain`] executes **strictly inside `PresentationWorld`**, reading anchor
//! [`WorldPos`] values one-way from `&SimWorldView<'_>` and NEVER writing back into `SimWorld`.

use glam::I64Vec3;
use nomos_core::{math::DetMath, WorldPos};
use serde::{Deserialize, Serialize};

use crate::AnimError;

/// Configuration for a **Presentation-domain only** damped Verlet [`SpringBoneChain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringBoneConfig {
    /// Rest length of each link in micrometers (`> 0`).
    pub segment_lengths_um: Vec<i64>,
    /// Restoring spring stiffness factor in `[0.0, 1.0]` pulling links toward `rest_direction`.
    pub stiffness: f32,
    /// Per-step velocity damping factor in `[0.0, 1.0]`.
    pub damping: f32,
    /// Constant world-space acceleration (gravity) in `m/s²` (default `[0.0, -9.81, 0.0]`).
    pub gravity_m_s2: [f32; 3],
    /// Preferred rest axis direction (automatically normalized using `DetMath::sqrt_f32`).
    pub rest_direction: [f32; 3],
    /// Distance-constraint solver passes per step (`>= 1`).
    pub constraint_iterations: u32,
}

impl Default for SpringBoneConfig {
    fn default() -> Self {
        Self {
            segment_lengths_um: vec![150_000, 150_000, 150_000],
            stiffness: 0.12,
            damping: 0.18,
            gravity_m_s2: [0.0, -9.81, 0.0],
            rest_direction: [0.0, -1.0, 0.0],
            constraint_iterations: 4,
        }
    }
}

/// **PRESENTATION-DOMAIN ONLY** damped Verlet spring-bone chain anchored to a read-only [`WorldPos`].
///
/// Simulates links in anchor-relative meters (`i128` delta tracking on anchor motion) so secondary
/// motion remains completely free of Large World Coordinate float jitter at any world offset.
#[derive(Clone, Debug)]
pub struct SpringBoneChain {
    last_anchor: WorldPos,
    segment_lengths_m: Vec<f32>,
    stiffness: f32,
    damping: f32,
    gravity_m_s2: [f32; 3],
    rest_dir: [f32; 3],
    constraint_iterations: u32,
    /// Node positions relative to `last_anchor` in meters (`nodes[0] == [0, 0, 0]`).
    curr_offsets_m: Vec<[f32; 3]>,
    prev_offsets_m: Vec<[f32; 3]>,
}

impl SpringBoneChain {
    /// Initializes a resting Presentation-only [`SpringBoneChain`] pinned at read-only `anchor`.
    pub fn new(anchor: WorldPos, config: SpringBoneConfig) -> Result<Self, AnimError> {
        if config.segment_lengths_um.is_empty() {
            return Err(AnimError::InvalidSpringChain(
                "segment_lengths_um must contain at least one link".to_owned(),
            ));
        }
        let mut segment_lengths_m = Vec::with_capacity(config.segment_lengths_um.len());
        for (idx, &len_um) in config.segment_lengths_um.iter().enumerate() {
            if len_um <= 0 {
                return Err(AnimError::InvalidSpringChain(format!(
                    "segment {idx} length must be positive micrometers, got {len_um}"
                )));
            }
            segment_lengths_m.push(DetMath::canonicalize_f32((len_um as f32) * 1e-6_f32));
        }
        let rest_dir = normalize3(config.rest_direction, [0.0, -1.0, 0.0]);
        let node_count = segment_lengths_m.len() + 1;
        let mut curr_offsets_m = Vec::with_capacity(node_count);
        curr_offsets_m.push([0.0, 0.0, 0.0]);

        let mut cursor = [0.0_f32; 3];
        for &seg_len in &segment_lengths_m {
            cursor = [
                DetMath::canonicalize_f32(cursor[0] + rest_dir[0] * seg_len),
                DetMath::canonicalize_f32(cursor[1] + rest_dir[1] * seg_len),
                DetMath::canonicalize_f32(cursor[2] + rest_dir[2] * seg_len),
            ];
            curr_offsets_m.push(cursor);
        }
        let prev_offsets_m = curr_offsets_m.clone();

        Ok(Self {
            last_anchor: anchor,
            segment_lengths_m,
            stiffness: DetMath::canonicalize_f32(config.stiffness.clamp(0.0, 1.0)),
            damping: DetMath::canonicalize_f32(config.damping.clamp(0.0, 1.0)),
            gravity_m_s2: [
                DetMath::canonicalize_f32(config.gravity_m_s2[0]),
                DetMath::canonicalize_f32(config.gravity_m_s2[1]),
                DetMath::canonicalize_f32(config.gravity_m_s2[2]),
            ],
            rest_dir,
            constraint_iterations: config.constraint_iterations.max(1),
            curr_offsets_m,
            prev_offsets_m,
        })
    }

    /// Number of nodes including the pinned root anchor (`segment_count + 1`).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.curr_offsets_m.len()
    }

    /// Advances the Presentation-only Verlet spring links for one frame using a read-only `anchor`.
    pub fn step(&mut self, anchor: WorldPos, dt_s: f32) {
        let dt = DetMath::canonicalize_f32(dt_s.clamp(0.0, 0.05));
        let dt_sq = DetMath::canonicalize_f32(dt * dt);

        // Shift free nodes by negative anchor displacement in i128->f32 LWC-safe coordinates.
        let anchor_delta = anchor.camera_relative_meters_f32(self.last_anchor);
        self.last_anchor = anchor;

        let keep_vel = DetMath::canonicalize_f32(1.0_f32 - self.damping);
        for idx in 1..self.curr_offsets_m.len() {
            let shifted_curr = [
                DetMath::canonicalize_f32(self.curr_offsets_m[idx][0] - anchor_delta.x),
                DetMath::canonicalize_f32(self.curr_offsets_m[idx][1] - anchor_delta.y),
                DetMath::canonicalize_f32(self.curr_offsets_m[idx][2] - anchor_delta.z),
            ];
            let shifted_prev = [
                DetMath::canonicalize_f32(self.prev_offsets_m[idx][0] - anchor_delta.x),
                DetMath::canonicalize_f32(self.prev_offsets_m[idx][1] - anchor_delta.y),
                DetMath::canonicalize_f32(self.prev_offsets_m[idx][2] - anchor_delta.z),
            ];

            let vel = [
                DetMath::canonicalize_f32((shifted_curr[0] - shifted_prev[0]) * keep_vel),
                DetMath::canonicalize_f32((shifted_curr[1] - shifted_prev[1]) * keep_vel),
                DetMath::canonicalize_f32((shifted_curr[2] - shifted_prev[2]) * keep_vel),
            ];

            let parent = self.curr_offsets_m[idx - 1];
            let seg_len = self.segment_lengths_m[idx - 1];
            let rest_target = [
                DetMath::canonicalize_f32(parent[0] + self.rest_dir[0] * seg_len),
                DetMath::canonicalize_f32(parent[1] + self.rest_dir[1] * seg_len),
                DetMath::canonicalize_f32(parent[2] + self.rest_dir[2] * seg_len),
            ];

            let next = [
                DetMath::canonicalize_f32(
                    shifted_curr[0]
                        + vel[0]
                        + self.gravity_m_s2[0] * dt_sq
                        + (rest_target[0] - shifted_curr[0]) * self.stiffness,
                ),
                DetMath::canonicalize_f32(
                    shifted_curr[1]
                        + vel[1]
                        + self.gravity_m_s2[1] * dt_sq
                        + (rest_target[1] - shifted_curr[1]) * self.stiffness,
                ),
                DetMath::canonicalize_f32(
                    shifted_curr[2]
                        + vel[2]
                        + self.gravity_m_s2[2] * dt_sq
                        + (rest_target[2] - shifted_curr[2]) * self.stiffness,
                ),
            ];

            self.prev_offsets_m[idx] = shifted_curr;
            self.curr_offsets_m[idx] = next;
        }

        // Enforce exact segment rest lengths via iterative Verlet distance projection.
        self.curr_offsets_m[0] = [0.0, 0.0, 0.0];
        self.prev_offsets_m[0] = [0.0, 0.0, 0.0];
        for _ in 0..self.constraint_iterations {
            for idx in 1..self.curr_offsets_m.len() {
                let parent = self.curr_offsets_m[idx - 1];
                let child = self.curr_offsets_m[idx];
                let diff = [
                    child[0] - parent[0],
                    child[1] - parent[1],
                    child[2] - parent[2],
                ];
                let dist = DetMath::sqrt_f32(
                    diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2],
                );
                let seg_len = self.segment_lengths_m[idx - 1];
                if dist > 1e-6_f32 {
                    let scale = seg_len / dist;
                    self.curr_offsets_m[idx] = [
                        DetMath::canonicalize_f32(parent[0] + diff[0] * scale),
                        DetMath::canonicalize_f32(parent[1] + diff[1] * scale),
                        DetMath::canonicalize_f32(parent[2] + diff[2] * scale),
                    ];
                } else {
                    self.curr_offsets_m[idx] = [
                        DetMath::canonicalize_f32(parent[0] + self.rest_dir[0] * seg_len),
                        DetMath::canonicalize_f32(parent[1] + self.rest_dir[1] * seg_len),
                        DetMath::canonicalize_f32(parent[2] + self.rest_dir[2] * seg_len),
                    ];
                }
            }
        }
    }

    /// Returns read-only anchor-relative meter offsets for presentation rendering.
    #[inline]
    pub fn anchor_relative_offsets_m(&self) -> &[[f32; 3]] {
        &self.curr_offsets_m
    }

    /// Reconstructs world-space node positions for visual debug rendering.
    pub fn node_world_positions(&self) -> Vec<WorldPos> {
        self.curr_offsets_m
            .iter()
            .map(|off| {
                let dx = DetMath::round_f32(off[0] * 1_000_000.0) as i64;
                let dy = DetMath::round_f32(off[1] * 1_000_000.0) as i64;
                let dz = DetMath::round_f32(off[2] * 1_000_000.0) as i64;
                self.last_anchor.saturating_translate(I64Vec3::new(dx, dy, dz))
            })
            .collect()
    }

    /// Sum of squared per-step node displacements (in `m²`), decaying toward `0` as the chain settles.
    pub fn motion_energy_sq(&self) -> f32 {
        let mut sum = 0.0_f32;
        for idx in 1..self.curr_offsets_m.len() {
            let dx = self.curr_offsets_m[idx][0] - self.prev_offsets_m[idx][0];
            let dy = self.curr_offsets_m[idx][1] - self.prev_offsets_m[idx][1];
            let dz = self.curr_offsets_m[idx][2] - self.prev_offsets_m[idx][2];
            sum += dx * dx + dy * dy + dz * dz;
        }
        DetMath::canonicalize_f32(sum)
    }
}

fn normalize3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = DetMath::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if len <= 1e-6_f32 || !len.is_finite() {
        return fallback;
    }
    let inv = 1.0_f32 / len;
    [
        DetMath::canonicalize_f32(v[0] * inv),
        DetMath::canonicalize_f32(v[1] * inv),
        DetMath::canonicalize_f32(v[2] * inv),
    ]
}
