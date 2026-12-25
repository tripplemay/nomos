//! Deterministic 64v/124t Meshlet Builder, Compute Indirect Culler,
//! 30m Streaming ClusterBLAS / Metal 4 ResidencySet Mirror, and Hard-Capped ASTC SVT Ring Pool.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use nomos_core::{math::DetMath, Tick, WorldPos};
use serde::{Deserialize, Serialize};

use crate::scene_renderer::VertexData;
use crate::{GeometryVisibilityMask, RhiError};

/// Maximum unique vertices per meshlet (hardware Mesh Shader + VisBuffer contract).
pub const MAX_MESHLET_VERTICES: usize = 64;

/// Maximum triangles per meshlet (hardware Mesh Shader + VisBuffer contract).
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// Near-field streaming radius in meters for high-detail Cluster BLAS slots (beyond -> `ProxyBlas`).
pub const CLUSTER_BLAS_STREAM_RADIUS_M: f32 = 30.0;

#[inline]
fn det_len3(v: Vec3) -> f32 {
    DetMath::sqrt_f32(v.x * v.x + v.y * v.y + v.z * v.z)
}

#[inline]
fn det_normalize3(v: Vec3) -> Vec3 {
    let len = det_len3(v);
    if len <= 1e-12 {
        Vec3::ZERO
    } else {
        Vec3::new(v.x / len, v.y / len, v.z / len)
    }
}

/// Conservative bounding sphere around a meshlet's unique vertices.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletBoundingSphere {
    pub center: [f32; 3],
    pub radius: f32,
}

/// Normal cone used for hardware/compute cluster backface culling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletNormalCone {
    pub axis: [f32; 3],
    /// `sin(half_angle)` in `[0.0, 1.0]`. A value of `1.0` indicates a degenerate (non-cullable) cone.
    pub cutoff: f32,
    pub apex: [f32; 3],
}

/// Single deterministic `<= 64` vertex, `<= 124` triangle meshlet with `LockBorder` seam mask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletDescriptor {
    pub meshlet_id: u32,
    /// Global vertex indices referenced by this meshlet (`len <= 64`).
    pub vertex_indices: Vec<u32>,
    /// Meshlet-local triangle indices (`len == triangle_count * 3`, each `< vertex_indices.len()`).
    pub local_indices: Vec<u8>,
    pub triangle_count: u32,
    /// Bit `i` is `1` iff local vertex `i` lies on a shared edge between distinct meshlets (`LockBorder`).
    pub lock_border_mask: u64,
    pub bounding_sphere: MeshletBoundingSphere,
    pub normal_cone: MeshletNormalCone,
}

impl MeshletDescriptor {
    /// Returns the number of `LockBorder`-locked vertices in this meshlet.
    #[inline]
    pub const fn locked_border_vertex_count(&self) -> u32 {
        self.lock_border_mask.count_ones()
    }

    /// Returns `true` iff local vertex index `local_idx` is locked on a meshlet seam.
    #[inline]
    pub const fn is_local_vertex_border_locked(&self, local_idx: usize) -> bool {
        local_idx < MAX_MESHLET_VERTICES && ((self.lock_border_mask >> local_idx) & 1) != 0
    }
}

/// Output of [`build_meshlets`] / [`build_meshlets_from_positions`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletBuildResult {
    pub meshlets: Vec<MeshletDescriptor>,
    /// Global vertex indices locked across meshlet borders to guarantee zero LOD seam cracking.
    pub locked_border_vertices: BTreeSet<u32>,
    pub total_triangles: u32,
    pub meshlet_blake3: [u8; 32],
}

/// Indirect draw argument matching `wgpu::DrawIndexedIndirect` / Metal / Vulkan indirect layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

/// Six inward-pointing normalized frustum planes (`dot(n, p) + d >= 0` is inside).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumPlanes {
    pub planes: [[f32; 4]; 6],
}

impl FrustumPlanes {
    /// Extracts 6 normalized Gribb-Hartmann frustum planes for right-handed `0..1` clip depth.
    pub fn from_view_proj_rh_zero_to_one(view_proj: Mat4) -> Self {
        let cols = view_proj.to_cols_array_2d();
        let row = |r: usize| -> [f32; 4] { [cols[0][r], cols[1][r], cols[2][r], cols[3][r]] };
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);

        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];

        let raw = [
            add(r3, r0), // Left:   x + w >= 0
            sub(r3, r0), // Right:  w - x >= 0
            add(r3, r1), // Bottom: y + w >= 0
            sub(r3, r1), // Top:    w - y >= 0
            r2,          // Near:   z >= 0 (0..1 depth)
            sub(r3, r2), // Far:    w - z >= 0
        ];

        let mut planes = [[0.0_f32; 4]; 6];
        for (dst, p) in planes.iter_mut().zip(raw.iter()) {
            let len = DetMath::sqrt_f32(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).max(1e-12);
            *dst = [
                DetMath::canonicalize_f32(p[0] / len),
                DetMath::canonicalize_f32(p[1] / len),
                DetMath::canonicalize_f32(p[2] / len),
                DetMath::canonicalize_f32(p[3] / len),
            ];
        }
        Self { planes }
    }

    /// Returns `true` if a sphere intersects or lies inside all 6 frustum planes.
    pub fn intersects_sphere(&self, sphere: MeshletBoundingSphere) -> bool {
        let [cx, cy, cz] = sphere.center;
        for p in &self.planes {
            let signed_dist = p[0] * cx + p[1] * cy + p[2] * cz + p[3];
            if signed_dist < -sphere.radius {
                return false;
            }
        }
        true
    }
}

/// Output of [`cull_meshlets_compute_indirect`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeIndirectCullResult {
    pub visible_meshlet_indices: Vec<u32>,
    pub draw_indirect_commands: Vec<DrawIndexedIndirectCommand>,
    pub frustum_culled_count: u32,
    pub backface_culled_count: u32,
    pub visible_count: u32,
    pub dispatch_workgroups_x: u32,
}

/// Deterministic meshlet builder (`MAX_MESHLET_VERTICES = 64`, `MAX_MESHLET_TRIANGLES = 124`)
/// with greedy vertex-reuse clustering, `LockBorder` shared border tracking, bounding spheres,
/// and normal cones.
pub fn build_meshlets(
    vertices: &[VertexData],
    indices: &[u32],
) -> Result<MeshletBuildResult, RhiError> {
    let positions: Vec<[f32; 3]> = vertices
        .iter()
        .map(|v| [v.pos_u[0], v.pos_u[1], v.pos_u[2]])
        .collect();
    build_meshlets_from_positions(&positions, indices)
}

/// Builds deterministic `64v/124t` meshlets directly from a position buffer and triangle indices.
pub fn build_meshlets_from_positions(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<MeshletBuildResult, RhiError> {
    if !indices.len().is_multiple_of(3) {
        return Err(RhiError::Validation(format!(
            "triangle index count {} is not divisible by 3",
            indices.len()
        )));
    }
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return Ok(MeshletBuildResult {
            meshlets: Vec::new(),
            locked_border_vertices: BTreeSet::new(),
            total_triangles: 0,
            meshlet_blake3: *blake3::hash(b"NOMOS_MESHLET_EMPTY").as_bytes(),
        });
    }

    // Validate indices and build deterministic vertex -> incident triangles adjacency list.
    let mut vert_to_tris: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
    for (ti, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
        for &vi in tri {
            let idx = vi as usize;
            if idx >= positions.len() {
                return Err(RhiError::Validation(format!(
                    "triangle {ti} references out-of-range vertex {vi} (len={})",
                    positions.len()
                )));
            }
            vert_to_tris[idx].push(ti);
        }
    }

    // Precompute triangle centroids for deterministic nearest-seed tie-breaking.
    let tri_centroids: Vec<Vec3> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let a = Vec3::from_array(positions[tri[0] as usize]);
            let b = Vec3::from_array(positions[tri[1] as usize]);
            let c = Vec3::from_array(positions[tri[2] as usize]);
            (a + b + c) * (1.0_f32 / 3.0_f32)
        })
        .collect();

    let mut emitted = vec![false; tri_count];
    let mut remaining = tri_count;
    let mut meshlets: Vec<MeshletDescriptor> = Vec::new();
    let mut next_scan_cursor = 0_usize;

    while remaining > 0 {
        while next_scan_cursor < tri_count && emitted[next_scan_cursor] {
            next_scan_cursor += 1;
        }
        let seed_tri = next_scan_cursor;

        let mut vertex_indices: Vec<u32> = Vec::with_capacity(MAX_MESHLET_VERTICES);
        let mut local_vertex_map: BTreeMap<u32, u8> = BTreeMap::new();
        let mut local_indices: Vec<u8> = Vec::with_capacity(MAX_MESHLET_TRIANGLES * 3);
        let mut meshlet_tris: Vec<usize> = Vec::with_capacity(MAX_MESHLET_TRIANGLES);
        let mut frontier: BTreeSet<usize> = BTreeSet::new();

        let add_tri = |ti: usize,
                       emitted: &mut [bool],
                       remaining: &mut usize,
                       vertex_indices: &mut Vec<u32>,
                       local_vertex_map: &mut BTreeMap<u32, u8>,
                       local_indices: &mut Vec<u8>,
                       meshlet_tris: &mut Vec<usize>,
                       frontier: &mut BTreeSet<usize>| {
            emitted[ti] = true;
            *remaining -= 1;
            meshlet_tris.push(ti);
            let tri = [indices[ti * 3], indices[ti * 3 + 1], indices[ti * 3 + 2]];
            for v in tri {
                let local = match local_vertex_map.get(&v) {
                    Some(&l) => l,
                    None => {
                        let l = vertex_indices.len() as u8;
                        vertex_indices.push(v);
                        local_vertex_map.insert(v, l);
                        l
                    }
                };
                local_indices.push(local);
                for &adj_tri in &vert_to_tris[v as usize] {
                    if !emitted[adj_tri] {
                        frontier.insert(adj_tri);
                    }
                }
            }
            frontier.remove(&ti);
        };

        add_tri(
            seed_tri,
            &mut emitted,
            &mut remaining,
            &mut vertex_indices,
            &mut local_vertex_map,
            &mut local_indices,
            &mut meshlet_tris,
            &mut frontier,
        );

        let mut centroid_accum = tri_centroids[seed_tri];

        while meshlet_tris.len() < MAX_MESHLET_TRIANGLES && remaining > 0 {
            let current_center = centroid_accum / (meshlet_tris.len() as f32);
            let mut best_tri: Option<usize> = None;
            let mut best_added_verts = usize::MAX;
            let mut best_dist_sq = f32::INFINITY;

            // Evaluate adjacent frontier triangles first (maximizing vertex reuse, breaking ties by distance then index).
            frontier.retain(|&ti| !emitted[ti]);
            for &cand in &frontier {
                let tri = [
                    indices[cand * 3],
                    indices[cand * 3 + 1],
                    indices[cand * 3 + 2],
                ];
                let mut new_verts = 0_usize;
                for i in 0..3 {
                    let v = tri[i];
                    let dup_in_tri = (0..i).any(|j| tri[j] == v);
                    if !dup_in_tri && !local_vertex_map.contains_key(&v) {
                        new_verts += 1;
                    }
                }
                if vertex_indices.len() + new_verts > MAX_MESHLET_VERTICES {
                    continue;
                }
                let d = tri_centroids[cand] - current_center;
                let dist_sq = d.x * d.x + d.y * d.y + d.z * d.z;
                let better = match best_tri {
                    None => true,
                    Some(prev) => {
                        new_verts < best_added_verts
                            || (new_verts == best_added_verts
                                && (dist_sq < best_dist_sq - 1e-6
                                    || ((dist_sq - best_dist_sq).abs() <= 1e-6 && cand < prev)))
                    }
                };
                if better {
                    best_tri = Some(cand);
                    best_added_verts = new_verts;
                    best_dist_sq = dist_sq;
                }
            }

            let Some(chosen) = best_tri else {
                break;
            };
            add_tri(
                chosen,
                &mut emitted,
                &mut remaining,
                &mut vertex_indices,
                &mut local_vertex_map,
                &mut local_indices,
                &mut meshlet_tris,
                &mut frontier,
            );
            centroid_accum += tri_centroids[chosen];
        }

        let bounding_sphere = compute_bounding_sphere(positions, &vertex_indices);
        let normal_cone = compute_normal_cone(positions, indices, &meshlet_tris, bounding_sphere);

        let meshlet_id = meshlets.len() as u32;
        meshlets.push(MeshletDescriptor {
            meshlet_id,
            vertex_indices,
            local_indices,
            triangle_count: meshlet_tris.len() as u32,
            lock_border_mask: 0,
            bounding_sphere,
            normal_cone,
        });
    }

    // LockBorder pass: identify undirected edges shared across >= 2 distinct meshlets.
    let mut edge_owners: BTreeMap<(u32, u32), BTreeSet<u32>> = BTreeMap::new();
    for m in &meshlets {
        for tri in m.local_indices.as_chunks::<3>().0 {
            let g = [
                m.vertex_indices[usize::from(tri[0])],
                m.vertex_indices[usize::from(tri[1])],
                m.vertex_indices[usize::from(tri[2])],
            ];
            for (a, b) in [(g[0], g[1]), (g[1], g[2]), (g[2], g[0])] {
                let edge = if a <= b { (a, b) } else { (b, a) };
                edge_owners.entry(edge).or_default().insert(m.meshlet_id);
            }
        }
    }

    let mut locked_border_vertices: BTreeSet<u32> = BTreeSet::new();
    for ((a, b), owners) in &edge_owners {
        if owners.len() >= 2 {
            locked_border_vertices.insert(*a);
            locked_border_vertices.insert(*b);
        }
    }

    for m in &mut meshlets {
        let mut mask = 0_u64;
        for (local_idx, &global_v) in m.vertex_indices.iter().enumerate() {
            if locked_border_vertices.contains(&global_v) {
                mask |= 1_u64 << local_idx;
            }
        }
        m.lock_border_mask = mask;
    }

    let meshlet_blake3 = hash_meshlets(&meshlets, &locked_border_vertices);
    Ok(MeshletBuildResult {
        meshlets,
        locked_border_vertices,
        total_triangles: tri_count as u32,
        meshlet_blake3,
    })
}

fn compute_bounding_sphere(positions: &[[f32; 3]], vertex_indices: &[u32]) -> MeshletBoundingSphere {
    if vertex_indices.is_empty() {
        return MeshletBoundingSphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.0,
        };
    }
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &vi in vertex_indices {
        let p = Vec3::from_array(positions[vi as usize]);
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let center = (min_p + max_p) * 0.5_f32;
    let mut max_dist_sq = 0.0_f32;
    for &vi in vertex_indices {
        let d = Vec3::from_array(positions[vi as usize]) - center;
        let d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if d2 > max_dist_sq {
            max_dist_sq = d2;
        }
    }
    MeshletBoundingSphere {
        center: [
            DetMath::canonicalize_f32(center.x),
            DetMath::canonicalize_f32(center.y),
            DetMath::canonicalize_f32(center.z),
        ],
        radius: DetMath::sqrt_f32(max_dist_sq),
    }
}

fn compute_normal_cone(
    positions: &[[f32; 3]],
    indices: &[u32],
    meshlet_tris: &[usize],
    sphere: MeshletBoundingSphere,
) -> MeshletNormalCone {
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(meshlet_tris.len());
    let mut axis_sum = Vec3::ZERO;
    for &ti in meshlet_tris {
        let a = Vec3::from_array(positions[indices[ti * 3] as usize]);
        let b = Vec3::from_array(positions[indices[ti * 3 + 1] as usize]);
        let c = Vec3::from_array(positions[indices[ti * 3 + 2] as usize]);
        let n = det_normalize3((b - a).cross(c - a));
        if det_len3(n) > 0.5 {
            tri_normals.push(n);
            axis_sum += n;
        }
    }

    let axis = det_normalize3(axis_sum);
    if tri_normals.is_empty() || det_len3(axis) < 0.5 {
        return MeshletNormalCone {
            axis: [0.0, 1.0, 0.0],
            cutoff: 1.0,
            apex: sphere.center,
        };
    }

    let mut min_dot = 1.0_f32;
    for &n in &tri_normals {
        let d = n.dot(axis).clamp(-1.0, 1.0);
        if d < min_dot {
            min_dot = d;
        }
    }

    if min_dot <= 0.1_f32 {
        return MeshletNormalCone {
            axis: [
                DetMath::canonicalize_f32(axis.x),
                DetMath::canonicalize_f32(axis.y),
                DetMath::canonicalize_f32(axis.z),
            ],
            cutoff: 1.0,
            apex: sphere.center,
        };
    }

    let sin_half_angle = DetMath::sqrt_f32((1.0_f32 - min_dot * min_dot).max(0.0));
    let apex_offset = sphere.radius / min_dot;
    let center = Vec3::from_array(sphere.center);
    let apex = center - axis * apex_offset;

    MeshletNormalCone {
        axis: [
            DetMath::canonicalize_f32(axis.x),
            DetMath::canonicalize_f32(axis.y),
            DetMath::canonicalize_f32(axis.z),
        ],
        cutoff: DetMath::canonicalize_f32(sin_half_angle),
        apex: [
            DetMath::canonicalize_f32(apex.x),
            DetMath::canonicalize_f32(apex.y),
            DetMath::canonicalize_f32(apex.z),
        ],
    }
}

fn hash_meshlets(meshlets: &[MeshletDescriptor], locked: &BTreeSet<u32>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_MESHLET_64V124T_V1");
    hasher.update(&(meshlets.len() as u32).to_le_bytes());
    for m in meshlets {
        hasher.update(&m.meshlet_id.to_le_bytes());
        hasher.update(&m.triangle_count.to_le_bytes());
        hasher.update(&m.lock_border_mask.to_le_bytes());
        hasher.update(&(m.vertex_indices.len() as u32).to_le_bytes());
        for &v in &m.vertex_indices {
            hasher.update(&v.to_le_bytes());
        }
        hasher.update(&m.local_indices);
        for c in m.bounding_sphere.center {
            hasher.update(&c.to_bits().to_le_bytes());
        }
        hasher.update(&m.bounding_sphere.radius.to_bits().to_le_bytes());
        for a in m.normal_cone.axis {
            hasher.update(&a.to_bits().to_le_bytes());
        }
        hasher.update(&m.normal_cone.cutoff.to_bits().to_le_bytes());
    }
    hasher.update(&(locked.len() as u32).to_le_bytes());
    for &lv in locked {
        hasher.update(&lv.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Deterministic Compute Indirect frustum & normal-cone meshlet culler.
///
/// Mirrors the WebGPU & Desktop Compute Indirect culling pass (`64` threads/workgroup).
pub fn cull_meshlets_compute_indirect(
    meshlets: &[MeshletDescriptor],
    view_proj: Mat4,
    camera_pos: Vec3,
    enable_normal_cone_cull: bool,
) -> ComputeIndirectCullResult {
    let frustum = FrustumPlanes::from_view_proj_rh_zero_to_one(view_proj);
    let mut visible_meshlet_indices = Vec::new();
    let mut draw_indirect_commands = Vec::new();
    let mut frustum_culled_count = 0_u32;
    let mut backface_culled_count = 0_u32;
    let mut first_index_cursor = 0_u32;

    for m in meshlets {
        let idx_count = m.triangle_count * 3;
        if !frustum.intersects_sphere(m.bounding_sphere) {
            frustum_culled_count += 1;
            first_index_cursor += idx_count;
            continue;
        }

        if enable_normal_cone_cull && m.normal_cone.cutoff < 0.999_f32 {
            let center = Vec3::from_array(m.bounding_sphere.center);
            let axis = Vec3::from_array(m.normal_cone.axis);
            let view_vec = center - camera_pos;
            let dist = det_len3(view_vec);
            // Conservative sphere-cone backface test: backfacing iff dot(center - cam, axis) >= cutoff * dist + radius.
            if view_vec.dot(axis) >= m.normal_cone.cutoff * dist + m.bounding_sphere.radius {
                backface_culled_count += 1;
                first_index_cursor += idx_count;
                continue;
            }
        }

        visible_meshlet_indices.push(m.meshlet_id);
        draw_indirect_commands.push(DrawIndexedIndirectCommand {
            index_count: idx_count,
            instance_count: 1,
            first_index: first_index_cursor,
            base_vertex: 0,
            first_instance: m.meshlet_id,
        });
        first_index_cursor += idx_count;
    }

    let visible_count = visible_meshlet_indices.len() as u32;
    let dispatch_workgroups_x = (meshlets.len() as u32).div_ceil(64);
    ComputeIndirectCullResult {
        visible_meshlet_indices,
        draw_indirect_commands,
        frustum_culled_count,
        backface_culled_count,
        visible_count,
        dispatch_workgroups_x,
    }
}

/// Deterministic subdivided flat/curved grid mesh generator (`cols * rows * 2` triangles).
pub fn generate_subdivided_grid_mesh(
    cols: u32,
    rows: u32,
    spacing_m: f32,
) -> (Vec<VertexData>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(((cols + 1) * (rows + 1)) as usize);
    for r in 0..=rows {
        for c in 0..=cols {
            let x = (c as f32) * spacing_m;
            let z = -(r as f32) * spacing_m;
            let u = (c as f32) / (cols.max(1) as f32);
            let v = (r as f32) / (rows.max(1) as f32);
            vertices.push(VertexData {
                pos_u: [x, 0.0, z, u],
                norm_v: [0.0, 1.0, 0.0, v],
            });
        }
    }
    let stride = cols + 1;
    let mut indices = Vec::with_capacity((cols * rows * 6) as usize);
    for r in 0..rows {
        for c in 0..cols {
            let i00 = r * stride + c;
            let i10 = i00 + 1;
            let i01 = (r + 1) * stride + c;
            let i11 = i01 + 1;
            // CCW outward (+Y normal) in right-handed Y-up, -Z forward.
            indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    (vertices, indices)
}

// ================================================================================================
// ClusterBLAS 30m Near-Field Streaming Pool + ProxyBlas + Metal 4 ResidencySetTracker + Vulkan CLAS
// ================================================================================================

/// Metal 4 `MTLResidencySet` deterministic mirror tracking GPU resource residency commits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencySetTracker {
    resident_allocations: BTreeMap<u64, u64>,
    total_resident_bytes: u64,
    commit_generation: u64,
    dirty: bool,
}

impl ResidencySetTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_allocation(&mut self, allocation_id: u64, size_bytes: u64) {
        if let Some(prev) = self.resident_allocations.insert(allocation_id, size_bytes) {
            self.total_resident_bytes = self
                .total_resident_bytes
                .saturating_sub(prev)
                .saturating_add(size_bytes);
        } else {
            self.total_resident_bytes = self.total_resident_bytes.saturating_add(size_bytes);
        }
        self.dirty = true;
    }

    pub fn remove_allocation(&mut self, allocation_id: u64) -> bool {
        if let Some(prev) = self.resident_allocations.remove(&allocation_id) {
            self.total_resident_bytes = self.total_resident_bytes.saturating_sub(prev);
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Mirrors `-[MTLResidencySet commit]`, advancing the deterministic commit generation if dirty.
    pub fn commit(&mut self) -> u64 {
        if self.dirty {
            self.commit_generation += 1;
            self.dirty = false;
        }
        self.commit_generation
    }

    #[inline]
    pub fn contains(&self, allocation_id: u64) -> bool {
        self.resident_allocations.contains_key(&allocation_id)
    }

    #[inline]
    pub fn allocation_count(&self) -> usize {
        self.resident_allocations.len()
    }

    #[inline]
    pub fn total_resident_bytes(&self) -> u64 {
        self.total_resident_bytes
    }

    #[inline]
    pub fn commit_generation(&self) -> u64 {
        self.commit_generation
    }
}

/// Vulkan `VK_NV_cluster_acceleration_structure` per-cluster build descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClasDescriptor {
    pub cluster_id: u32,
    pub entity_id: u64,
    pub max_vertices: u32,
    pub max_triangles: u32,
    pub vertex_buffer_offset: u64,
    pub index_buffer_offset: u64,
    pub visibility_mask: GeometryVisibilityMask,
    pub estimated_clas_bytes: u64,
}

/// Near-field (`<= 30m`) high-detail Cluster BLAS residency slot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterBlasSlot {
    pub slot_index: u32,
    pub entity_id: u64,
    pub allocation_id: u64,
    pub clas_descriptors: Vec<ClasDescriptor>,
    pub resident_bytes: u64,
    pub last_used_tick: Tick,
    pub distance_m: f32,
}

/// Far-field (`> 30m`) coarse proxy BLAS fallback conserving VRAM and BVH rebuild cost.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProxyBlas {
    pub entity_id: u64,
    pub allocation_id: u64,
    pub proxy_bytes: u64,
    pub aabb_min_m: [f32; 3],
    pub aabb_max_m: [f32; 3],
    pub visibility_mask: GeometryVisibilityMask,
    pub distance_m: f32,
}

/// Streaming input candidate evaluated by [`ClusterBlasPool::stream_update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterBlasCandidate {
    pub entity_id: u64,
    pub world_pos: WorldPos,
    pub aabb_min_m: [f32; 3],
    pub aabb_max_m: [f32; 3],
    pub meshlet_count: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub visibility_mask: GeometryVisibilityMask,
}

/// Summary report emitted by [`ClusterBlasPool::stream_update`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterBlasStreamReport {
    pub near_cluster_entities: usize,
    pub far_proxy_entities: usize,
    pub total_clas_clusters: usize,
    pub evicted_entities: usize,
    pub residency_commit_generation: u64,
    pub total_resident_bytes: u64,
}

/// Deterministic 30-meter streaming Cluster BLAS pool with far-field [`ProxyBlas`] fallback,
/// Metal 4 [`ResidencySetTracker`], and Vulkan [`ClasDescriptor`] emission.
#[derive(Clone, Debug)]
pub struct ClusterBlasPool {
    stream_radius_m: f32,
    max_near_slots: usize,
    next_allocation_id: u64,
    near_slots: BTreeMap<u64, ClusterBlasSlot>,
    far_proxies: BTreeMap<u64, ProxyBlas>,
    residency_set: ResidencySetTracker,
}

impl ClusterBlasPool {
    /// Creates a new streaming pool using the canonical `CLUSTER_BLAS_STREAM_RADIUS_M = 30.0`.
    pub fn new(max_near_slots: usize) -> Self {
        Self {
            stream_radius_m: CLUSTER_BLAS_STREAM_RADIUS_M,
            max_near_slots: max_near_slots.max(1),
            next_allocation_id: 1,
            near_slots: BTreeMap::new(),
            far_proxies: BTreeMap::new(),
            residency_set: ResidencySetTracker::new(),
        }
    }

    pub fn stream_radius_m(&self) -> f32 {
        self.stream_radius_m
    }

    pub fn near_slots(&self) -> &BTreeMap<u64, ClusterBlasSlot> {
        &self.near_slots
    }

    pub fn far_proxies(&self) -> &BTreeMap<u64, ProxyBlas> {
        &self.far_proxies
    }

    pub fn residency_set(&self) -> &ResidencySetTracker {
        &self.residency_set
    }

    /// Streams near-field (`<= 30m`) candidates into Cluster BLAS slots and demotes far-field
    /// (`> 30m`) candidates to [`ProxyBlas`], committing the Metal 4 [`ResidencySetTracker`].
    pub fn stream_update(
        &mut self,
        camera_origin: WorldPos,
        candidates: &[ClusterBlasCandidate],
        tick: Tick,
    ) -> ClusterBlasStreamReport {
        let mut active_ids = BTreeSet::new();
        let mut sorted: Vec<(u64, f32, ClusterBlasCandidate)> = candidates
            .iter()
            .map(|&c| {
                active_ids.insert(c.entity_id);
                let rel = c.world_pos.camera_relative_meters_f32(camera_origin);
                let dist = det_len3(rel);
                (c.entity_id, dist, c)
            })
            .collect();

        // Deterministic sort: nearest distance first, tie-break by entity_id.
        sorted.sort_by(|a, b| {
            a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
        });

        let mut evicted_entities = 0_usize;

        // Evict entities no longer present in active candidate set.
        let stale_near: Vec<u64> = self
            .near_slots
            .keys()
            .copied()
            .filter(|id| !active_ids.contains(id))
            .collect();
        for id in stale_near {
            if let Some(slot) = self.near_slots.remove(&id) {
                self.residency_set.remove_allocation(slot.allocation_id);
                evicted_entities += 1;
            }
        }
        let stale_far: Vec<u64> = self
            .far_proxies
            .keys()
            .copied()
            .filter(|id| !active_ids.contains(id))
            .collect();
        for id in stale_far {
            if let Some(proxy) = self.far_proxies.remove(&id) {
                self.residency_set.remove_allocation(proxy.allocation_id);
                evicted_entities += 1;
            }
        }

        // Partition into near-field (<= 30m and within max_near_slots) vs far-field proxy.
        let mut desired_near = BTreeSet::new();
        for &(entity_id, dist, _) in &sorted {
            if dist <= self.stream_radius_m && desired_near.len() < self.max_near_slots {
                desired_near.insert(entity_id);
            }
        }

        // Demote slots that moved out of near-field.
        let demote_ids: Vec<u64> = self
            .near_slots
            .keys()
            .copied()
            .filter(|id| !desired_near.contains(id))
            .collect();
        for id in demote_ids {
            if let Some(slot) = self.near_slots.remove(&id) {
                self.residency_set.remove_allocation(slot.allocation_id);
                evicted_entities += 1;
            }
        }

        for (slot_ord, &(entity_id, dist, cand)) in sorted.iter().enumerate() {
            if desired_near.contains(&entity_id) {
                if let Some(proxy) = self.far_proxies.remove(&entity_id) {
                    self.residency_set.remove_allocation(proxy.allocation_id);
                }
                if let Some(existing) = self.near_slots.get_mut(&entity_id) {
                    existing.last_used_tick = tick;
                    existing.distance_m = dist;
                    continue;
                }
                let meshlet_count = cand.meshlet_count.max(1);
                let mut clas_descriptors = Vec::with_capacity(meshlet_count as usize);
                let mut total_bytes = 0_u64;
                for m_idx in 0..meshlet_count {
                    let est_bytes = 2_048_u64
                        + u64::from(cand.vertex_count.min(MAX_MESHLET_VERTICES as u32)) * 16
                        + u64::from(cand.triangle_count.min(MAX_MESHLET_TRIANGLES as u32)) * 12;
                    let aligned = est_bytes.div_ceil(256) * 256;
                    total_bytes += aligned;
                    clas_descriptors.push(ClasDescriptor {
                        cluster_id: ((entity_id as u32) << 12) ^ m_idx,
                        entity_id,
                        max_vertices: MAX_MESHLET_VERTICES as u32,
                        max_triangles: MAX_MESHLET_TRIANGLES as u32,
                        vertex_buffer_offset: u64::from(m_idx) * (MAX_MESHLET_VERTICES as u64) * 32,
                        index_buffer_offset: u64::from(m_idx)
                            * (MAX_MESHLET_TRIANGLES as u64)
                            * 3,
                        visibility_mask: cand.visibility_mask,
                        estimated_clas_bytes: aligned,
                    });
                }
                let alloc_id = self.next_allocation_id;
                self.next_allocation_id += 1;
                self.residency_set.add_allocation(alloc_id, total_bytes);
                self.near_slots.insert(
                    entity_id,
                    ClusterBlasSlot {
                        slot_index: slot_ord as u32,
                        entity_id,
                        allocation_id: alloc_id,
                        clas_descriptors,
                        resident_bytes: total_bytes,
                        last_used_tick: tick,
                        distance_m: dist,
                    },
                );
            } else {
                // Far-field (> 30m) or over-capacity fallback -> lightweight ProxyBlas (512 bytes).
                const PROXY_BLAS_BYTES: u64 = 512;
                if let Some(existing_proxy) = self.far_proxies.get_mut(&entity_id) {
                    existing_proxy.distance_m = dist;
                    continue;
                }
                let alloc_id = self.next_allocation_id;
                self.next_allocation_id += 1;
                self.residency_set
                    .add_allocation(alloc_id, PROXY_BLAS_BYTES);
                self.far_proxies.insert(
                    entity_id,
                    ProxyBlas {
                        entity_id,
                        allocation_id: alloc_id,
                        proxy_bytes: PROXY_BLAS_BYTES,
                        aabb_min_m: cand.aabb_min_m,
                        aabb_max_m: cand.aabb_max_m,
                        visibility_mask: cand.visibility_mask,
                        distance_m: dist,
                    },
                );
            }
        }

        let commit_gen = self.residency_set.commit();
        let total_clas_clusters: usize = self
            .near_slots
            .values()
            .map(|s| s.clas_descriptors.len())
            .sum();

        ClusterBlasStreamReport {
            near_cluster_entities: self.near_slots.len(),
            far_proxy_entities: self.far_proxies.len(),
            total_clas_clusters,
            evicted_entities,
            residency_commit_generation: commit_gen,
            total_resident_bytes: self.residency_set.total_resident_bytes(),
        }
    }

    /// Collects all active near-field Vulkan `ClasDescriptor`s in deterministic entity order.
    pub fn active_clas_descriptors(&self) -> Vec<ClasDescriptor> {
        let mut out = Vec::new();
        for slot in self.near_slots.values() {
            out.extend_from_slice(&slot.clas_descriptors);
        }
        out
    }
}

// ================================================================================================
// Hard VRAM-Capped ASTC Sparse Virtual Texture (SVT) Ring Pool
// ================================================================================================

/// ASTC compressed block footprint for Sparse Virtual Texture pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstcBlockFormat {
    /// 4x4 texels per 16-byte block (8.0 bpp, close-up 10cm 8K microsurface tier).
    Astc4x4,
    /// 6x6 texels per 16-byte block (3.56 bpp, mid-range 4K tier).
    Astc6x6,
    /// 8x8 texels per 16-byte block (2.0 bpp, vista 2K tier).
    Astc8x8,
}

impl AstcBlockFormat {
    /// Computes exact compressed byte footprint for a square `tile_dim x tile_dim` SVT page.
    pub const fn page_bytes(self, tile_dim: u32) -> u64 {
        let block = match self {
            Self::Astc4x4 => 4_u64,
            Self::Astc6x6 => 6_u64,
            Self::Astc8x8 => 8_u64,
        };
        let blocks_per_side = (tile_dim as u64).div_ceil(block);
        blocks_per_side * blocks_per_side * 16
    }
}

/// Unique deterministic identifier for a virtual texture page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SvtPageKey {
    pub texture_id: u32,
    pub mip_level: u8,
    pub tile_x: u16,
    pub tile_y: u16,
}

/// Handle returned by [`AstcSvtRingPool::request_page`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvtPageHandle {
    pub slot_index: u32,
    pub key: SvtPageKey,
    pub byte_size: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug)]
struct SvtPageEntry {
    slot_index: u32,
    byte_size: u64,
    last_used_tick: Tick,
    generation: u64,
}

/// Hard VRAM-capped ASTC Sparse Virtual Texture page ring pool with deterministic LRU/FIFO eviction.
///
/// Invariant strictly enforced on every allocation: `used_bytes() <= max_vram_bytes()`.
#[derive(Clone, Debug)]
pub struct AstcSvtRingPool {
    max_vram_bytes: u64,
    used_bytes: u64,
    next_slot_index: u32,
    generation: u64,
    pages: BTreeMap<SvtPageKey, SvtPageEntry>,
    ring_queue: VecDeque<SvtPageKey>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl AstcSvtRingPool {
    /// Creates an ASTC SVT ring pool with a hard VRAM cap in bytes.
    pub fn new(max_vram_bytes: u64) -> Self {
        Self {
            max_vram_bytes,
            used_bytes: 0,
            next_slot_index: 0,
            generation: 0,
            pages: BTreeMap::new(),
            ring_queue: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn max_vram_bytes(&self) -> u64 {
        self.max_vram_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[inline]
    pub fn resident_page_count(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    #[inline]
    pub fn is_resident(&self, key: SvtPageKey) -> bool {
        self.pages.contains_key(&key)
    }

    /// Requests (or streams in) an ASTC SVT page, deterministically evicting oldest pages
    /// so `used_bytes <= max_vram_bytes` is never violated.
    pub fn request_page(
        &mut self,
        key: SvtPageKey,
        format: AstcBlockFormat,
        tile_dim: u32,
        tick: Tick,
    ) -> Result<SvtPageHandle, RhiError> {
        let byte_size = format.page_bytes(tile_dim);
        if byte_size == 0 || tile_dim == 0 {
            return Err(RhiError::Validation(
                "SVT tile_dim must be non-zero".to_owned(),
            ));
        }
        if byte_size > self.max_vram_bytes {
            return Err(RhiError::BudgetExceeded {
                actual_bytes: byte_size,
                limit_bytes: self.max_vram_bytes,
            });
        }

        if let Some(entry) = self.pages.get_mut(&key) {
            entry.last_used_tick = tick;
            self.hits += 1;
            return Ok(SvtPageHandle {
                slot_index: entry.slot_index,
                key,
                byte_size: entry.byte_size,
                generation: entry.generation,
            });
        }

        self.misses += 1;

        // Deterministic eviction: evict least-recently-used pages (tie-break by ring FIFO order)
        // until the new page fits strictly within max_vram_bytes.
        let mut recycled_slot: Option<u32> = None;
        while self.used_bytes + byte_size > self.max_vram_bytes {
            let victim = self
                .pages
                .iter()
                .min_by_key(|(k, e)| (e.last_used_tick, **k))
                .map(|(k, _)| *k)
                .or_else(|| self.ring_queue.pop_front());
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.pages.remove(&victim_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.byte_size);
                self.evictions += 1;
                if recycled_slot.is_none() {
                    recycled_slot = Some(removed.slot_index);
                }
            }
            if let Some(pos) = self.ring_queue.iter().position(|&k| k == victim_key) {
                self.ring_queue.remove(pos);
            }
        }

        let slot_index = recycled_slot.unwrap_or_else(|| {
            let s = self.next_slot_index;
            self.next_slot_index += 1;
            s
        });
        self.generation += 1;
        let gen = self.generation;
        self.pages.insert(
            key,
            SvtPageEntry {
                slot_index,
                byte_size,
                last_used_tick: tick,
                generation: gen,
            },
        );
        self.ring_queue.push_back(key);
        self.used_bytes += byte_size;

        debug_assert!(self.used_bytes <= self.max_vram_bytes);

        Ok(SvtPageHandle {
            slot_index,
            key,
            byte_size,
            generation: gen,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_renderer::{look_at_rh_deterministic, perspective_rh_zero_to_one};

    #[test]
    fn meshlet_builder_enforces_64v_124t_lock_border_and_determinism() {
        // 16x16 grid = 289 vertices, 512 triangles -> must split into multiple <=64v/<=124t meshlets!
        let (verts, indices) = generate_subdivided_grid_mesh(16, 16, 0.5);
        let res1 = build_meshlets(&verts, &indices).expect("build meshlets run 1");
        let res2 = build_meshlets(&verts, &indices).expect("build meshlets run 2");

        assert_eq!(res1.meshlet_blake3, res2.meshlet_blake3);
        assert_eq!(res1.total_triangles, 512);
        assert!(res1.meshlets.len() >= 5, "expected >=5 meshlets, got {}", res1.meshlets.len());
        assert!(
            !res1.locked_border_vertices.is_empty(),
            "multi-meshlet grid must have LockBorder seam vertices"
        );

        let mut covered_tris = 0_u32;
        for m in &res1.meshlets {
            assert!(m.vertex_indices.len() <= MAX_MESHLET_VERTICES);
            assert!(m.triangle_count as usize <= MAX_MESHLET_TRIANGLES);
            assert_eq!(m.local_indices.len(), (m.triangle_count * 3) as usize);
            for &li in &m.local_indices {
                assert!((li as usize) < m.vertex_indices.len());
            }
            assert!(m.bounding_sphere.radius > 0.0);
            // Flat +Y grid has exact normal cone axis (0, 1, 0) and cutoff ~ 0.0!
            assert!((m.normal_cone.axis[1] - 1.0).abs() < 1e-4);
            assert!(m.normal_cone.cutoff < 1e-3);
            assert!(m.locked_border_vertex_count() > 0);
            covered_tris += m.triangle_count;
        }
        assert_eq!(covered_tris, 512);
    }

    #[test]
    fn compute_indirect_culler_filters_frustum_and_backfacing_cones() {
        let (verts, indices) = generate_subdivided_grid_mesh(12, 12, 0.5);
        let built = build_meshlets(&verts, &indices).expect("build grid meshlets");

        // Camera above grid looking at grid center (3, 0, -3): all +Y faces are front-facing.
        let cam_above = Vec3::new(3.0, 8.0, 5.0);
        let view_above = look_at_rh_deterministic(cam_above, Vec3::new(3.0, 0.0, -3.0), Vec3::Y);
        let proj = perspective_rh_zero_to_one(0.9, 16.0 / 9.0, 0.1, 100.0);
        let vis_above =
            cull_meshlets_compute_indirect(&built.meshlets, proj * view_above, cam_above, true);
        assert_eq!(vis_above.visible_count, built.meshlets.len() as u32);
        assert_eq!(vis_above.backface_culled_count, 0);
        assert_eq!(vis_above.draw_indirect_commands.len(), built.meshlets.len());

        // Camera below grid looking UP at grid center: all +Y normals face AWAY -> backface culled!
        let cam_below = Vec3::new(3.0, -10.0, 5.0);
        let view_below = look_at_rh_deterministic(cam_below, Vec3::new(3.0, 0.0, -3.0), Vec3::Y);
        let vis_below =
            cull_meshlets_compute_indirect(&built.meshlets, proj * view_below, cam_below, true);
        assert_eq!(vis_below.visible_count, 0);
        assert_eq!(vis_below.backface_culled_count, built.meshlets.len() as u32);

        // Camera looking away (+Z): all meshlets frustum-culled!
        let view_away = look_at_rh_deterministic(cam_above, Vec3::new(3.0, 8.0, 30.0), Vec3::Y);
        let vis_away =
            cull_meshlets_compute_indirect(&built.meshlets, proj * view_away, cam_above, false);
        assert_eq!(vis_away.visible_count, 0);
        assert_eq!(vis_away.frustum_culled_count, built.meshlets.len() as u32);
    }

    #[test]
    fn cluster_blas_pool_streams_30m_near_field_and_far_proxy_with_residency_set() {
        let mut pool = ClusterBlasPool::new(8);
        let cam = WorldPos::ZERO;
        let candidates = vec![
            ClusterBlasCandidate {
                entity_id: 10,
                world_pos: WorldPos::from_meters_i64(0, 0, -12).unwrap(), // 12m -> near ClusterBLAS
                aabb_min_m: [-1.0, 0.0, -1.0],
                aabb_max_m: [1.0, 3.0, 1.0],
                meshlet_count: 4,
                vertex_count: 64,
                triangle_count: 124,
                visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
            },
            ClusterBlasCandidate {
                entity_id: 20,
                world_pos: WorldPos::from_meters_i64(0, 0, -29).unwrap(), // 29m -> near ClusterBLAS
                aabb_min_m: [-2.0, 0.0, -2.0],
                aabb_max_m: [2.0, 4.0, 2.0],
                meshlet_count: 3,
                vertex_count: 48,
                triangle_count: 96,
                visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
            },
            ClusterBlasCandidate {
                entity_id: 30,
                world_pos: WorldPos::from_meters_i64(0, 0, -45).unwrap(), // 45m > 30m -> ProxyBlas
                aabb_min_m: [-3.0, 0.0, -3.0],
                aabb_max_m: [3.0, 6.0, 3.0],
                meshlet_count: 6,
                vertex_count: 64,
                triangle_count: 124,
                visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
            },
        ];

        let r1 = pool.stream_update(cam, &candidates, Tick(1));
        assert_eq!(r1.near_cluster_entities, 2);
        assert_eq!(r1.far_proxy_entities, 1);
        assert_eq!(r1.total_clas_clusters, 7);
        assert_eq!(r1.residency_commit_generation, 1);
        assert!(pool.near_slots().contains_key(&10));
        assert!(pool.near_slots().contains_key(&20));
        assert!(pool.far_proxies().contains_key(&30));
        assert_eq!(pool.residency_set().allocation_count(), 3);
        assert_eq!(pool.active_clas_descriptors().len(), 7);

        // Move camera to z = -40m -> entity 30 (5m away) promotes to ClusterBLAS, entity 10 (28m) stays near!
        let r2 = pool.stream_update(
            WorldPos::from_meters_i64(0, 0, -40).unwrap(),
            &candidates,
            Tick(2),
        );
        assert_eq!(r2.near_cluster_entities, 3);
        assert_eq!(r2.far_proxy_entities, 0);
        assert!(pool.near_slots().contains_key(&30));
        assert!(r2.residency_commit_generation > r1.residency_commit_generation);
    }

    #[test]
    fn astc_svt_ring_pool_enforces_hard_vram_cap_with_deterministic_eviction() {
        // ASTC 4x4 128x128 tile = (128/4)^2 * 16 = 16,384 bytes per page.
        // Cap pool to exactly 4 pages (65,536 bytes).
        let page_bytes = AstcBlockFormat::Astc4x4.page_bytes(128);
        assert_eq!(page_bytes, 16_384);

        let cap = page_bytes * 4;
        let mut pool = AstcSvtRingPool::new(cap);

        for i in 0..10_u16 {
            let key = SvtPageKey {
                texture_id: 1,
                mip_level: 0,
                tile_x: i,
                tile_y: 0,
            };
            let handle = pool
                .request_page(key, AstcBlockFormat::Astc4x4, 128, Tick(u64::from(i + 1)))
                .expect("stream page within cap");
            assert_eq!(handle.byte_size, page_bytes);
            assert!(
                pool.used_bytes() <= pool.max_vram_bytes(),
                "VRAM cap violated: {} > {}",
                pool.used_bytes(),
                pool.max_vram_bytes()
            );
        }

        assert_eq!(pool.used_bytes(), cap);
        assert_eq!(pool.resident_page_count(), 4);
        let (hits, misses, evictions) = pool.stats();
        assert_eq!(hits, 0);
        assert_eq!(misses, 10);
        assert_eq!(evictions, 6);

        // Pages 6..=9 must be resident; pages 0..=5 deterministically evicted.
        assert!(!pool.is_resident(SvtPageKey { texture_id: 1, mip_level: 0, tile_x: 0, tile_y: 0 }));
        assert!(pool.is_resident(SvtPageKey { texture_id: 1, mip_level: 0, tile_x: 9, tile_y: 0 }));

        // Page larger than entire VRAM cap must be rejected cleanly.
        let tiny_pool = AstcSvtRingPool::new(1024);
        let mut tiny = tiny_pool;
        let err = tiny.request_page(
            SvtPageKey { texture_id: 2, mip_level: 0, tile_x: 0, tile_y: 0 },
            AstcBlockFormat::Astc4x4,
            128,
            Tick(1),
        );
        assert!(matches!(err, Err(RhiError::BudgetExceeded { .. })));
    }
}
