//! Deterministic RVO/ORCA reciprocal local crowd steering solver in 2D XZ space.
//!
//! Uses `i128` relative micrometer coordinates and L1-deterministic `DetMath` (`libm`)
//! operations with zero `HashMap`/`HashSet` and zero raw hardware transcendentals.

use glam::I64Vec3;
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_METER};
use serde::{Deserialize, Serialize};

const EPSILON: f64 = 1e-6;
const UM_PER_M_F64: f64 = MICROMETERS_PER_METER as f64;

/// Configuration for deterministic [`CrowdSteeringSolver`] ORCA half-plane avoidance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrowdSteeringConfig {
    /// Lookahead horizon in milliseconds for agent-to-agent collision avoidance (`> 0`).
    pub time_horizon_ms: u32,
    /// Neighbor search radius in micrometers.
    pub neighbor_dist_um: i64,
    /// Maximum number of nearest neighbors considered per agent.
    pub max_neighbors: usize,
    /// Additional separation buffer added to summed radii in micrometers.
    pub separation_margin_um: i64,
}

impl Default for CrowdSteeringConfig {
    fn default() -> Self {
        Self {
            time_horizon_ms: 2_000,
            neighbor_dist_um: 8_000_000,
            max_neighbors: 12,
            separation_margin_um: 50_000,
        }
    }
}

/// Authoritative crowd agent state on the XZ plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrowdAgent {
    /// Stable deterministic agent identifier (used for deterministic neighbor ordering & tie-breaks).
    pub id: u64,
    /// Authoritative world position in micrometers (`Y` preserved during 2D XZ steering).
    pub position: WorldPos,
    /// Current horizontal velocity `[vx, vz]` in micrometers per second.
    pub velocity_um_per_s: [i64; 2],
    /// Desired horizontal velocity `[vx, vz]` toward the agent's next waypoint in μm/s.
    pub preferred_velocity_um_per_s: [i64; 2],
    /// Agent collision radius in micrometers (`> 0`).
    pub radius_um: i64,
    /// Maximum allowable horizontal speed in micrometers per second (`>= 0`).
    pub max_speed_um_per_s: i64,
}

/// Per-agent computed steering output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrowdSteerOutput {
    pub id: u64,
    pub new_velocity_um_per_s: [i64; 2],
    pub orca_constraints_applied: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct Vec2D {
    x: f64,
    z: f64,
}

impl Vec2D {
    #[inline]
    fn new(x: f64, z: f64) -> Self {
        Self {
            x: DetMath::canonicalize_f64(x),
            z: DetMath::canonicalize_f64(z),
        }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.z + o.z)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.z - o.z)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.z * s)
    }

    #[inline]
    fn dot(self, o: Self) -> f64 {
        DetMath::canonicalize_f64(self.x * o.x + self.z * o.z)
    }

    #[inline]
    fn det(self, o: Self) -> f64 {
        DetMath::canonicalize_f64(self.x * o.z - self.z * o.x)
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    fn norm(self) -> f64 {
        DetMath::sqrt_f64(self.norm_sq())
    }
}

/// Feasible velocity half-plane: `det(direction, v - point) >= 0`.
#[derive(Clone, Copy, Debug)]
struct OrcaLine {
    point: Vec2D,
    direction: Vec2D,
}

/// Deterministic RVO/ORCA reciprocal local crowd steering solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct CrowdSteeringSolver {
    pub config: CrowdSteeringConfig,
}

impl CrowdSteeringSolver {
    /// Creates a new [`CrowdSteeringSolver`] with the specified configuration.
    pub fn new(config: CrowdSteeringConfig) -> Self {
        Self { config }
    }

    /// Computes collision-free horizontal velocities for all `agents` over timestep `dt_ms`.
    ///
    /// Output order matches `agents` input order, while internal neighbor processing is strictly
    /// sorted by `(distance_sq, neighbor.id)` for input-order-independent determinism.
    pub fn compute_velocities(
        &self,
        agents: &[CrowdAgent],
        dt_ms: u32,
    ) -> Vec<CrowdSteerOutput> {
        let dt_s = (f64::from(dt_ms.max(1))) / 1_000.0;
        let inv_dt = 1.0 / dt_s;
        let time_horizon_s = (f64::from(self.config.time_horizon_ms.max(1))) / 1_000.0;
        let inv_tau = 1.0 / time_horizon_s;
        let neighbor_dist_sq_u128 = {
            let d = self.config.neighbor_dist_um.max(0) as u128;
            d.saturating_mul(d)
        };

        let mut outputs = Vec::with_capacity(agents.len());

        for (idx_i, agent_i) in agents.iter().enumerate() {
            let max_speed = (agent_i.max_speed_um_per_s.max(0) as f64) / UM_PER_M_F64;
            let vel_i = um_vel_to_vec2d(agent_i.velocity_um_per_s);
            let mut pref_i = um_vel_to_vec2d(agent_i.preferred_velocity_um_per_s);

            // Clamp preferred velocity to max_speed.
            let pref_len = pref_i.norm();
            if pref_len > max_speed && pref_len > EPSILON {
                pref_i = pref_i.scale(max_speed / pref_len);
            }

            // Collect and deterministically sort nearby neighbors by (dist_sq, id).
            let mut neighbors: Vec<(u128, u64, usize)> = Vec::new();
            for (idx_j, agent_j) in agents.iter().enumerate() {
                if idx_i == idx_j {
                    continue;
                }
                let [dx, _, dz] = agent_j.position.delta_um_i128(agent_i.position);
                let dist_sq = dx
                    .unsigned_abs()
                    .saturating_mul(dx.unsigned_abs())
                    .saturating_add(dz.unsigned_abs().saturating_mul(dz.unsigned_abs()));
                if dist_sq <= neighbor_dist_sq_u128 {
                    neighbors.push((dist_sq, agent_j.id, idx_j));
                }
            }
            neighbors.sort_unstable_by_key(|&(d2, id, _)| (d2, id));
            neighbors.truncate(self.config.max_neighbors);

            // Tiny deterministic right-hand symmetry breaker when directly facing an oncoming neighbor,
            // preventing zero-velocity deadlocks in perfectly symmetric crossings.
            let mut has_symmetry_conflict = false;
            let mut orca_lines: Vec<OrcaLine> = Vec::with_capacity(neighbors.len());

            for &(_, _, idx_j) in &neighbors {
                let agent_j = &agents[idx_j];
                let [dx_i128, _, dz_i128] = agent_j.position.delta_um_i128(agent_i.position);
                let rel_pos = Vec2D::new(
                    (dx_i128 as f64) / UM_PER_M_F64,
                    (dz_i128 as f64) / UM_PER_M_F64,
                );
                let vel_j = um_vel_to_vec2d(agent_j.velocity_um_per_s);
                let rel_vel = vel_i.sub(vel_j);

                let dist_sq = rel_pos.norm_sq();
                let combined_radius = (agent_i
                    .radius_um
                    .saturating_add(agent_j.radius_um)
                    .saturating_add(self.config.separation_margin_um)
                    .max(1) as f64)
                    / UM_PER_M_F64;
                let combined_radius_sq = combined_radius * combined_radius;

                if pref_len > EPSILON && dist_sq > EPSILON {
                    let cross = rel_pos.det(pref_i).abs();
                    let approaching = rel_pos.dot(pref_i) > 0.0;
                    if approaching && cross < 0.05 * DetMath::sqrt_f64(dist_sq) * pref_len {
                        has_symmetry_conflict = true;
                    }
                }

                let (u, direction) = if dist_sq > combined_radius_sq {
                    let w = rel_vel.sub(rel_pos.scale(inv_tau));
                    let w_len_sq = w.norm_sq();
                    let dot_product1 = w.dot(rel_pos);

                    if dot_product1 < 0.0
                        && dot_product1 * dot_product1 > combined_radius_sq * w_len_sq
                    {
                        let w_len = DetMath::sqrt_f64(w_len_sq);
                        let unit_w = if w_len > EPSILON {
                            w.scale(1.0 / w_len)
                        } else {
                            deterministic_fallback_unit(agent_i.id, agent_j.id)
                        };
                        let dir = Vec2D::new(unit_w.z, -unit_w.x);
                        let u_vec = unit_w.scale(combined_radius * inv_tau - w_len);
                        (u_vec, dir)
                    } else {
                        let leg = DetMath::sqrt_f64((dist_sq - combined_radius_sq).max(0.0));
                        let det_rw = rel_pos.det(w);
                        let dir = if det_rw >= 0.0 {
                            // Consistent right-hand pass leg (`det(rel_pos, w) >= 0`)
                            Vec2D::new(
                                (rel_pos.x * leg - rel_pos.z * combined_radius) / dist_sq,
                                (rel_pos.x * combined_radius + rel_pos.z * leg) / dist_sq,
                            )
                        } else {
                            // Opposite pass leg (`det(rel_pos, w) < 0`)
                            Vec2D::new(
                                -(rel_pos.x * leg + rel_pos.z * combined_radius) / dist_sq,
                                -(-rel_pos.x * combined_radius + rel_pos.z * leg) / dist_sq,
                            )
                        };
                        let u_vec = dir.scale(rel_vel.dot(dir)).sub(rel_vel);
                        (u_vec, dir)
                    }
                } else {
                    // Already penetrating or touching: push apart within a single timestep.
                    let w = rel_vel.sub(rel_pos.scale(inv_dt));
                    let w_len = w.norm();
                    let unit_w = if w_len > EPSILON {
                        w.scale(1.0 / w_len)
                    } else {
                        deterministic_fallback_unit(agent_i.id, agent_j.id)
                    };
                    let dir = Vec2D::new(unit_w.z, -unit_w.x);
                    let u_vec = unit_w.scale(combined_radius * inv_dt - w_len);
                    (u_vec, dir)
                };

                let point = vel_i.add(u.scale(0.5));
                orca_lines.push(OrcaLine { point, direction });
            }

            if has_symmetry_conflict && pref_len > EPSILON {
                // Consistent right-handed lateral bias breaks head-on traffic symmetries early.
                let right_unit = Vec2D::new(-pref_i.z / pref_len, pref_i.x / pref_len);
                let nudged = pref_i.add(right_unit.scale(0.15 * pref_len));
                let nudged_len = nudged.norm();
                if nudged_len > max_speed && nudged_len > EPSILON {
                    pref_i = nudged.scale(max_speed / nudged_len);
                } else {
                    pref_i = nudged;
                }
            }

            let mut result_vel = Vec2D::default();
            let line_fail = linear_program2(&orca_lines, max_speed, pref_i, false, &mut result_vel);
            if line_fail < orca_lines.len() {
                linear_program3(&orca_lines, line_fail, max_speed, &mut result_vel);
            }

            // Symmetric multi-agent deadlock escape: if ORCA constraints stall progress near zero
            // despite a strong desired velocity, test a right-handed 60° roundabout tangent while
            // strictly preserving every ORCA collision-free half-plane.
            if !orca_lines.is_empty() && pref_len > 0.1 {
                let speed_now = result_vel.norm();
                if speed_now < 0.25 * pref_len {
                    let right_unit = Vec2D::new(-pref_i.z / pref_len, pref_i.x / pref_len);
                    // Rotate preferred velocity ~60° right-handed to exit symmetric LP apex cones.
                    let roundabout_pref = pref_i
                        .scale(0.5)
                        .add(right_unit.scale(0.866_025_4 * pref_len));
                    let mut alt_vel = Vec2D::default();
                    let alt_fail =
                        linear_program2(&orca_lines, max_speed, roundabout_pref, false, &mut alt_vel);
                    if alt_fail == orca_lines.len() && alt_vel.norm() > speed_now + 0.05 {
                        result_vel = alt_vel;
                    }
                }
            }

            // Clamp final speed strictly within max_speed_um_per_s.
            let final_len = result_vel.norm();
            if final_len > max_speed && final_len > EPSILON {
                result_vel = result_vel.scale(max_speed / final_len);
            }

            let new_vx = DetMath::round_f64(result_vel.x * UM_PER_M_F64) as i64;
            let new_vz = DetMath::round_f64(result_vel.z * UM_PER_M_F64) as i64;

            outputs.push(CrowdSteerOutput {
                id: agent_i.id,
                new_velocity_um_per_s: [new_vx, new_vz],
                orca_constraints_applied: orca_lines.len(),
            });
        }

        outputs
    }

    /// Computes ORCA velocities and advances all agents' authoritative [`WorldPos`] by `dt_ms`.
    pub fn step_agents(
        &self,
        agents: &mut [CrowdAgent],
        dt_ms: u32,
    ) -> Vec<CrowdSteerOutput> {
        let outputs = self.compute_velocities(agents, dt_ms);
        let dt_i128 = i128::from(dt_ms);
        for (agent, out) in agents.iter_mut().zip(outputs.iter()) {
            agent.velocity_um_per_s = out.new_velocity_um_per_s;
            let dx = ((i128::from(out.new_velocity_um_per_s[0]) * dt_i128) / 1_000) as i64;
            let dz = ((i128::from(out.new_velocity_um_per_s[1]) * dt_i128) / 1_000) as i64;
            agent.position = agent.position.saturating_translate(I64Vec3::new(dx, 0, dz));
        }
        outputs
    }
}

#[inline]
fn um_vel_to_vec2d(vel_um_per_s: [i64; 2]) -> Vec2D {
    Vec2D::new(
        (vel_um_per_s[0] as f64) / UM_PER_M_F64,
        (vel_um_per_s[1] as f64) / UM_PER_M_F64,
    )
}

#[inline]
fn deterministic_fallback_unit(id_i: u64, id_j: u64) -> Vec2D {
    if id_i < id_j {
        Vec2D::new(1.0, 0.0)
    } else {
        Vec2D::new(-1.0, 0.0)
    }
}

/// 1D linear program along `lines[line_no]` subject to `0..line_no` and speed disc `radius`.
fn linear_program1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f64,
    opt_vel: Vec2D,
    direction_opt: bool,
    result: &mut Vec2D,
) -> bool {
    let line = lines[line_no];
    let dot_product = line.point.dot(line.direction);
    let discriminant = dot_product * dot_product + radius * radius - line.point.norm_sq();
    if discriminant < 0.0 {
        return false;
    }

    let sqrt_discriminant = DetMath::sqrt_f64(discriminant);
    let mut t_left = -dot_product - sqrt_discriminant;
    let mut t_right = -dot_product + sqrt_discriminant;

    for other in &lines[..line_no] {
        let denominator = line.direction.det(other.direction);
        let numerator = other.direction.det(line.point.sub(other.point));

        if denominator.abs() <= EPSILON {
            if numerator < 0.0 {
                return false;
            }
            continue;
        }

        let t = numerator / denominator;
        if denominator > 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }

        if t_left > t_right {
            return false;
        }
    }

    if direction_opt {
        if opt_vel.dot(line.direction) > 0.0 {
            *result = line.point.add(line.direction.scale(t_right));
        } else {
            *result = line.point.add(line.direction.scale(t_left));
        }
    } else {
        let t = line.direction.dot(opt_vel.sub(line.point));
        let clamped_t = if t < t_left {
            t_left
        } else if t > t_right {
            t_right
        } else {
            t
        };
        *result = line.point.add(line.direction.scale(clamped_t));
    }

    true
}

/// 2D linear program minimizing `|v - opt_vel|` inside speed disc `radius` subject to all `lines`.
fn linear_program2(
    lines: &[OrcaLine],
    radius: f64,
    opt_vel: Vec2D,
    direction_opt: bool,
    result: &mut Vec2D,
) -> usize {
    if direction_opt {
        *result = opt_vel.scale(radius);
    } else if opt_vel.norm_sq() > radius * radius {
        let len = opt_vel.norm();
        *result = if len > EPSILON {
            opt_vel.scale(radius / len)
        } else {
            Vec2D::default()
        };
    } else {
        *result = opt_vel;
    }

    for (i, line) in lines.iter().enumerate() {
        if line.direction.det(line.point.sub(*result)) > 0.0 {
            let temp_result = *result;
            if !linear_program1(lines, i, radius, opt_vel, direction_opt, result) {
                *result = temp_result;
                return i;
            }
        }
    }

    lines.len()
}

/// Fallback 3D-projected LP minimizing maximum constraint penetration when half-planes are infeasible.
fn linear_program3(lines: &[OrcaLine], begin_line: usize, radius: f64, result: &mut Vec2D) {
    let mut distance = 0.0_f64;

    for i in begin_line..lines.len() {
        let line_i = lines[i];
        if line_i.direction.det(line_i.point.sub(*result)) > distance {
            let mut proj_lines: Vec<OrcaLine> = Vec::with_capacity(i);

            for line_j in &lines[..i] {
                let determinant = line_i.direction.det(line_j.direction);
                let point = if determinant.abs() <= EPSILON {
                    if line_i.direction.dot(line_j.direction) > 0.0 {
                        continue;
                    }
                    line_i.point.add(line_j.point).scale(0.5)
                } else {
                    let scale = line_j.direction.det(line_i.point.sub(line_j.point)) / determinant;
                    line_i.point.add(line_i.direction.scale(scale))
                };

                let diff_dir = line_j.direction.sub(line_i.direction);
                let diff_len = diff_dir.norm();
                if diff_len <= EPSILON {
                    continue;
                }
                let direction = diff_dir.scale(1.0 / diff_len);
                proj_lines.push(OrcaLine { point, direction });
            }

            let temp_result = *result;
            let opt_dir = Vec2D::new(-line_i.direction.z, line_i.direction.x);
            if linear_program2(&proj_lines, radius, opt_dir, true, result) < proj_lines.len() {
                *result = temp_result;
            }
            distance = line_i.direction.det(line_i.point.sub(*result));
        }
    }
}
