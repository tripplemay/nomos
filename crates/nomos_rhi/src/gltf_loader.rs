//! Pure-Rust, zero-`unsafe` glTF 2.0 (`.glb`) commercial PBR & skeletal mesh importer.
//!
//! Capabilities:
//! - Multi-material triangle expansion in Right-Handed `+Y Up, -Z Forward` meters
//! - Embedded per-asset PBR textures (`baseColor`, `normal`, packed `ORM`/`ARM`, `emissive`)
//!   decoded via `image` (`png` / `jpeg`), capped cleanly at `2048px` with deterministic `blake3` keys
//! - `alphaMode` (`Opaque`, `Mask { cutoff }`, `Blend`) & `doubleSided` foliage support
//! - Optional glTF `Skin` (`JOINTS_0` / `WEIGHTS_0` / inverse bind matrices) & CPU linear blend skinning
//! - Roof cutaway tagging (`cutaway_roof=true` when node/mesh/material contains `"roof"` or `"cutaway"`)

use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::{Mat3, Mat4, Vec3};
use image::imageops::FilterType;
use nomos_core::math::DetMath;

use crate::material_bank::SongMaterialId;
use crate::scene_renderer::VertexData;
use crate::RhiError;

/// Maximum per-asset embedded texture dimension decoded into GPU memory (`2048x2048`).
pub const MAX_EMBEDDED_TEXTURE_DIM: u32 = 2048;

/// Decoded embedded glTF RGBA8 image keyed deterministically by content `blake3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedTextureRgba8 {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub srgb: bool,
    pub blake3: [u8; 32],
}

/// glTF alpha compositing mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GltfAlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Per-vertex skeletal skinning weights (`JOINTS_0` + `WEIGHTS_0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinVertexWeights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// Extracted glTF skeleton hierarchy and inverse bind matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedGltfSkin {
    pub inverse_bind_matrices: Vec<[[f32; 4]; 4]>,
    pub joint_parents: Vec<Option<usize>>,
    pub joint_names: Vec<String>,
    pub rest_translations: Vec<[f32; 3]>,
    pub rest_rotations: Vec<[f32; 4]>,
    pub rest_scales: Vec<[f32; 3]>,
}

/// Single material submesh expanded into triangle-list [`VertexData`] vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedGltfSubmesh {
    pub name: String,
    pub vertices: Vec<VertexData>,
    /// Deterministic hash over expanded vertices for GPU buffer & Metal 4 BLAS caching.
    pub mesh_blake3: [u8; 32],
    /// Linear base color multiplier (channels `> 1.0` encode HDR emissive radiance).
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub tex_weight: f32,
    pub material_id: u32,
    pub cutaway_roof: bool,
    pub albedo_tex: Option<Arc<EmbeddedTextureRgba8>>,
    pub normal_tex: Option<Arc<EmbeddedTextureRgba8>>,
    pub normal_scale: f32,
    pub orm_tex: Option<Arc<EmbeddedTextureRgba8>>,
    pub emissive_tex: Option<Arc<EmbeddedTextureRgba8>>,
    pub alpha_mode: GltfAlphaMode,
    pub double_sided: bool,
    pub skin_weights: Vec<SkinVertexWeights>,
}

impl LoadedGltfSubmesh {
    /// Returns `true` when this submesh carries any embedded per-asset PBR texture or alpha cutout.
    pub fn has_embedded_material(&self) -> bool {
        self.albedo_tex.is_some()
            || self.normal_tex.is_some()
            || self.orm_tex.is_some()
            || self.emissive_tex.is_some()
            || matches!(self.alpha_mode, GltfAlphaMode::Mask { .. })
    }
}

/// Deterministic CPU linear blend skinning from bind-pose vertices into 48B [`VertexData`].
pub fn skin_submesh_vertices(
    submesh: &LoadedGltfSubmesh,
    joint_matrices: &[Mat4],
    out: &mut Vec<VertexData>,
) {
    out.clear();
    out.reserve(submesh.vertices.len());
    if submesh.skin_weights.len() != submesh.vertices.len() || joint_matrices.is_empty() {
        out.extend_from_slice(&submesh.vertices);
        return;
    }
    for (v, sw) in submesh.vertices.iter().zip(submesh.skin_weights.iter()) {
        let p = Vec3::new(v.pos_u[0], v.pos_u[1], v.pos_u[2]);
        let n = Vec3::new(v.norm_v[0], v.norm_v[1], v.norm_v[2]);
        let mut sp = Vec3::ZERO;
        let mut sn = Vec3::ZERO;
        let mut wsum = 0.0_f32;
        for slot in 0..4 {
            let w = sw.weights[slot];
            let j = sw.joints[slot] as usize;
            if w > 0.0 && j < joint_matrices.len() {
                let m = joint_matrices[j];
                sp += m.transform_point3(p) * w;
                sn += m.transform_vector3(n) * w;
                wsum += w;
            }
        }
        if wsum > 1e-4 {
            let inv = 1.0_f32 / wsum;
            let fp = sp * inv;
            let fnm = normalize_det_vec3(sn * inv, n);
            out.push(VertexData {
                pos_u: [fp.x, fp.y, fp.z, v.pos_u[3]],
                norm_v: [fnm.x, fnm.y, fnm.z, v.norm_v[3]],
                color_ao: v.color_ao,
            });
        } else {
            out.push(*v);
        }
    }
}

/// Deterministic geometry QC summary produced by [`inspect_glb_qc`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlbQcSummary {
    pub prefab_uri: String,
    pub submesh_count: usize,
    pub triangle_count: usize,
    pub cutaway_roof_submeshes: usize,
    pub nan_vertex_count: usize,
    pub degenerate_triangle_count: usize,
    pub invalid_normal_count: usize,
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub source_blake3: [u8; 32],
    pub passed: bool,
}

/// Validates an imported [`LoadedGltfAsset`] for real-time raster & hardware RT readiness.
pub fn inspect_glb_qc(asset: &LoadedGltfAsset) -> GlbQcSummary {
    let mut nan_vertex_count = 0_usize;
    let mut degenerate_triangle_count = 0_usize;
    let mut invalid_normal_count = 0_usize;
    let mut cutaway_roof_submeshes = 0_usize;

    for sm in &asset.submeshes {
        if sm.cutaway_roof {
            cutaway_roof_submeshes += 1;
        }
        for v in &sm.vertices {
            if !v.pos_u.iter().all(|c| c.is_finite()) || !v.norm_v.iter().all(|c| c.is_finite()) {
                nan_vertex_count += 1;
            }
            let n_len_sq = v.norm_v[0] * v.norm_v[0]
                + v.norm_v[1] * v.norm_v[1]
                + v.norm_v[2] * v.norm_v[2];
            if !(0.80..=1.25).contains(&n_len_sq) {
                invalid_normal_count += 1;
            }
        }
        for tri in sm.vertices.as_chunks::<3>().0 {
            let p0 = Vec3::new(tri[0].pos_u[0], tri[0].pos_u[1], tri[0].pos_u[2]);
            let p1 = Vec3::new(tri[1].pos_u[0], tri[1].pos_u[1], tri[1].pos_u[2]);
            let p2 = Vec3::new(tri[2].pos_u[0], tri[2].pos_u[1], tri[2].pos_u[2]);
            let area2 = (p1 - p0).cross(p2 - p0).length();
            if !area2.is_finite() || area2 < 1e-8 {
                degenerate_triangle_count += 1;
            }
        }
    }

    let passed = asset.triangle_count > 0
        && nan_vertex_count == 0
        && degenerate_triangle_count == 0
        && invalid_normal_count == 0;

    GlbQcSummary {
        prefab_uri: asset.prefab_uri.clone(),
        submesh_count: asset.submeshes.len(),
        triangle_count: asset.triangle_count,
        cutaway_roof_submeshes,
        nan_vertex_count,
        degenerate_triangle_count,
        invalid_normal_count,
        bounds_min_m: asset.bounds_min_m,
        bounds_max_m: asset.bounds_max_m,
        source_blake3: asset.source_blake3,
        passed,
    }
}

/// Complete imported glTF 2.0 (`.glb`) asset bound to a `cas://` prefab URI.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedGltfAsset {
    pub prefab_uri: String,
    pub submeshes: Vec<LoadedGltfSubmesh>,
    pub skin: Option<Arc<LoadedGltfSkin>>,
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub triangle_count: usize,
    pub source_blake3: [u8; 32],
}

/// Deterministic `BTreeMap`-backed `cas://` prefab mesh asset registry.
#[derive(Clone, Debug, Default)]
pub struct CasAssetRegistry {
    assets: BTreeMap<String, Arc<LoadedGltfAsset>>,
}

impl CasAssetRegistry {
    pub fn new() -> Self {
        Self { assets: BTreeMap::new() }
    }

    pub fn register(&mut self, asset: LoadedGltfAsset) {
        self.assets.insert(asset.prefab_uri.clone(), Arc::new(asset));
    }

    pub fn get(&self, prefab_uri: &str) -> Option<&Arc<LoadedGltfAsset>> {
        self.assets.get(prefab_uri)
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Arc<LoadedGltfAsset>)> {
        self.assets.iter()
    }

    /// Deterministically scans `root_dir` for `*.glb` files, registering `<stem>.glb` as
    /// `format!("{uri_prefix}/{stem}")`. Returns an empty registry if `root_dir` does not exist.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_directory(root_dir: &Path, uri_prefix: &str) -> Result<Self, RhiError> {
        let mut registry = Self::new();
        if !root_dir.is_dir() {
            return Ok(registry);
        }
        let mut entries: Vec<_> = std::fs::read_dir(root_dir)
            .map_err(|e| RhiError::Io(e.to_string()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
            })
            .collect();
        entries.sort();

        let prefix = uri_prefix.trim_end_matches('/');
        for path in entries {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let uri = format!("{prefix}/{stem}");
            let asset = load_glb_from_path(&uri, &path)?;
            registry.register(asset);
        }
        Ok(registry)
    }
}

/// Loads a binary glTF 2.0 (`.glb`) asset from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_glb_from_path(prefab_uri: &str, path: &Path) -> Result<LoadedGltfAsset, RhiError> {
    let bytes = std::fs::read(path).map_err(|e| RhiError::Io(format!("{}: {e}", path.display())))?;
    load_glb_from_bytes(prefab_uri, &bytes)
}

fn decode_gltf_image(
    img: &gltf::Image<'_>,
    bin: Option<&[u8]>,
    srgb: bool,
    cache: &mut BTreeMap<usize, Arc<EmbeddedTextureRgba8>>,
) -> Option<Arc<EmbeddedTextureRgba8>> {
    let idx = img.index();
    let key = idx * 2 + usize::from(srgb);
    if let Some(hit) = cache.get(&key) {
        return Some(Arc::clone(hit));
    }
    let raw_bytes = match img.source() {
        gltf::image::Source::View { view, .. } => {
            let blob = bin?;
            let start = view.offset();
            let end = start.checked_add(view.length())?;
            blob.get(start..end)?
        }
        gltf::image::Source::Uri { .. } => return None,
    };
    let mut dyn_img = image::load_from_memory(raw_bytes).ok()?;
    let (w, h) = (dyn_img.width(), dyn_img.height());
    if w > MAX_EMBEDDED_TEXTURE_DIM || h > MAX_EMBEDDED_TEXTURE_DIM {
        dyn_img = dyn_img.resize(
            MAX_EMBEDDED_TEXTURE_DIM,
            MAX_EMBEDDED_TEXTURE_DIM,
            FilterType::Triangle,
        );
    }
    let rgba = dyn_img.to_rgba8();
    let (rw, rh) = (rgba.width(), rgba.height());
    let pixels = rgba.into_raw();
    let mut hasher = blake3::Hasher::new();
    hasher.update(if srgb { b"SRGB" } else { b"LINR" });
    hasher.update(&rw.to_le_bytes());
    hasher.update(&rh.to_le_bytes());
    hasher.update(&pixels);
    let tex = Arc::new(EmbeddedTextureRgba8 {
        width: rw,
        height: rh,
        rgba8: pixels,
        srgb,
        blake3: *hasher.finalize().as_bytes(),
    });
    cache.insert(key, Arc::clone(&tex));
    Some(tex)
}

fn build_packed_orm_tex(
    occ: Option<&Arc<EmbeddedTextureRgba8>>,
    mr: Option<&Arc<EmbeddedTextureRgba8>>,
) -> Option<Arc<EmbeddedTextureRgba8>> {
    match (occ, mr) {
        (None, None) => None,
        (Some(ao), None) => Some(Arc::clone(ao)),
        (None, Some(m)) => {
            let mut packed = m.rgba8.clone();
            for px in packed.as_chunks_mut::<4>().0 {
                px[0] = 255; // default AO = 1.0
                px[3] = 0;   // puddle mask = 0.0 on per-asset PBR meshes
            }
            let mut h = blake3::Hasher::new();
            h.update(b"ORM_MR_ONLY");
            h.update(&m.blake3);
            Some(Arc::new(EmbeddedTextureRgba8 {
                width: m.width,
                height: m.height,
                rgba8: packed,
                srgb: false,
                blake3: *h.finalize().as_bytes(),
            }))
        }
        (Some(ao), Some(m)) => {
            if ao.blake3 == m.blake3 {
                // Already ARM-packed (Poly Haven / glTF shared image: R=AO, G=Rough, B=Metal).
                let mut packed = m.rgba8.clone();
                for px in packed.as_chunks_mut::<4>().0 {
                    px[3] = 0;
                }
                let mut h = blake3::Hasher::new();
                h.update(b"ORM_ARM_SHARED");
                h.update(&m.blake3);
                return Some(Arc::new(EmbeddedTextureRgba8 {
                    width: m.width,
                    height: m.height,
                    rgba8: packed,
                    srgb: false,
                    blake3: *h.finalize().as_bytes(),
                }));
            }
            let (tw, th) = (m.width, m.height);
            let mut packed = m.rgba8.clone();
            for y in 0..th {
                let ay = ((y as u64 * ao.height as u64) / th.max(1) as u64) as usize;
                for x in 0..tw {
                    let ax = ((x as u64 * ao.width as u64) / tw.max(1) as u64) as usize;
                    let ao_idx = (ay * ao.width as usize + ax) * 4;
                    let dst = (y as usize * tw as usize + x as usize) * 4;
                    packed[dst] = ao.rgba8[ao_idx];
                    packed[dst + 3] = 0;
                }
            }
            let mut h = blake3::Hasher::new();
            h.update(b"ORM_MERGED");
            h.update(&ao.blake3);
            h.update(&m.blake3);
            Some(Arc::new(EmbeddedTextureRgba8 {
                width: tw,
                height: th,
                rgba8: packed,
                srgb: false,
                blake3: *h.finalize().as_bytes(),
            }))
        }
    }
}

fn extract_first_skin(gltf: &gltf::Gltf, bin: Option<&[u8]>) -> Option<Arc<LoadedGltfSkin>> {
    let skin = gltf.skins().next()?;
    let joints: Vec<_> = skin.joints().collect();
    if joints.is_empty() {
        return None;
    }
    let mut node_to_joint: BTreeMap<usize, usize> = BTreeMap::new();
    for (jidx, node) in joints.iter().enumerate() {
        node_to_joint.insert(node.index(), jidx);
    }
    let mut joint_parents = vec![None; joints.len()];
    for (jidx, node) in joints.iter().enumerate() {
        for child in node.children() {
            if let Some(&cidx) = node_to_joint.get(&child.index()) {
                joint_parents[cidx] = Some(jidx);
            }
        }
    }
    let reader = skin.reader(|buffer| match buffer.source() {
        gltf::buffer::Source::Bin => bin,
        gltf::buffer::Source::Uri(_) => None,
    });
    let mut ibms: Vec<[[f32; 4]; 4]> = reader
        .read_inverse_bind_matrices()
        .map(Iterator::collect)
        .unwrap_or_default();
    while ibms.len() < joints.len() {
        ibms.push(Mat4::IDENTITY.to_cols_array_2d());
    }
    let mut joint_names = Vec::with_capacity(joints.len());
    let mut rest_translations = Vec::with_capacity(joints.len());
    let mut rest_rotations = Vec::with_capacity(joints.len());
    let mut rest_scales = Vec::with_capacity(joints.len());
    for node in &joints {
        let (t, r, s) = node.transform().decomposed();
        joint_names.push(node.name().unwrap_or("joint").to_owned());
        rest_translations.push(t);
        rest_rotations.push(r);
        rest_scales.push(s);
    }
    Some(Arc::new(LoadedGltfSkin {
        inverse_bind_matrices: ibms,
        joint_parents,
        joint_names,
        rest_translations,
        rest_rotations,
        rest_scales,
    }))
}

/// Parses a binary glTF 2.0 (`.glb`) buffer into multi-material triangle-list submeshes.
pub fn load_glb_from_bytes(prefab_uri: &str, bytes: &[u8]) -> Result<LoadedGltfAsset, RhiError> {
    let source_blake3 = *blake3::hash(bytes).as_bytes();
    let gltf = gltf::Gltf::from_slice(bytes)
        .map_err(|e| RhiError::Validation(format!("invalid GLB '{prefab_uri}': {e}")))?;
    let bin = gltf.blob.as_deref();
    let skin = extract_first_skin(&gltf, bin);

    let mut submeshes = Vec::new();
    let mut img_cache = BTreeMap::new();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut triangle_count = 0_usize;

    let scene = gltf.default_scene().or_else(|| gltf.scenes().next());
    if let Some(scene) = scene {
        for root in scene.nodes() {
            walk_node(
                &root,
                Mat4::IDENTITY,
                bin,
                &mut img_cache,
                &mut submeshes,
                &mut bmin,
                &mut bmax,
                &mut triangle_count,
            );
        }
    }

    if triangle_count == 0 {
        bmin = Vec3::ZERO;
        bmax = Vec3::ZERO;
    }

    Ok(LoadedGltfAsset {
        prefab_uri: prefab_uri.to_owned(),
        submeshes,
        skin,
        bounds_min_m: bmin.to_array(),
        bounds_max_m: bmax.to_array(),
        triangle_count,
        source_blake3,
    })
}

fn normalize_det_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq <= 1e-12 {
        return fallback;
    }
    v * (1.0_f32 / DetMath::sqrt_f32(len_sq))
}

fn triplanar_box_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ay >= ax && ay >= az {
        [p.x * 0.5, p.z * 0.5]
    } else if ax >= az {
        [p.z * 0.5, p.y * 0.5]
    } else {
        [p.x * 0.5, p.y * 0.5]
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_node(
    node: &gltf::Node<'_>,
    parent_tf: Mat4,
    bin: Option<&[u8]>,
    img_cache: &mut BTreeMap<usize, Arc<EmbeddedTextureRgba8>>,
    out_submeshes: &mut Vec<LoadedGltfSubmesh>,
    bmin: &mut Vec3,
    bmax: &mut Vec3,
    tri_count: &mut usize,
) {
    let local_tf = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_tf = parent_tf * local_tf;
    let upper = Mat3::from_mat4(world_tf);
    let normal_mat = if upper.determinant().abs() > 1e-10 {
        upper.inverse().transpose()
    } else {
        upper
    };
    let node_name = node.name().unwrap_or("");
    let node_lower = node_name.to_ascii_lowercase();
    let is_skinned = node.skin().is_some();

    if let Some(mesh) = node.mesh() {
        let mesh_name = mesh.name().unwrap_or("");
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buffer| match buffer.source() {
                gltf::buffer::Source::Bin => bin,
                gltf::buffer::Source::Uri(_) => None,
            });
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let raw_positions: Vec<[f32; 3]> = pos_iter.collect();
            if raw_positions.is_empty() {
                continue;
            }
            let raw_normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(Iterator::collect)
                .unwrap_or_default();
            let raw_uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_default();
            let raw_colors: Vec<[f32; 4]> = reader
                .read_colors(0)
                .map(|c| c.into_rgba_f32().collect())
                .unwrap_or_default();
            let raw_joints: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect())
                .unwrap_or_default();
            let raw_weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_default();
            let indices: Vec<u32> = if let Some(idx_iter) = reader.read_indices() {
                idx_iter.into_u32().collect()
            } else {
                (0..raw_positions.len() as u32).collect()
            };
            let tri_index_len = (indices.len() / 3) * 3;
            if tri_index_len == 0 {
                continue;
            }

            let has_skin = is_skinned
                && raw_joints.len() == raw_positions.len()
                && raw_weights.len() == raw_positions.len();
            let bake_tf = if has_skin { Mat4::IDENTITY } else { world_tf };
            let bake_nrm = if has_skin { Mat3::IDENTITY } else { normal_mat };

            let mut verts = Vec::with_capacity(tri_index_len);
            let mut skin_weights = if has_skin {
                Vec::with_capacity(tri_index_len)
            } else {
                Vec::new()
            };
            for tri in indices[..tri_index_len].as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= raw_positions.len() || i1 >= raw_positions.len() || i2 >= raw_positions.len()
                {
                    continue;
                }
                let p0 = bake_tf.transform_point3(Vec3::from_array(raw_positions[i0]));
                let p1 = bake_tf.transform_point3(Vec3::from_array(raw_positions[i1]));
                let p2 = bake_tf.transform_point3(Vec3::from_array(raw_positions[i2]));
                let face_n = normalize_det_vec3((p1 - p0).cross(p2 - p0), Vec3::Y);

                for (local_idx, wp) in [(i0, p0), (i1, p1), (i2, p2)] {
                    let bwp = if has_skin {
                        world_tf.transform_point3(wp)
                    } else {
                        wp
                    };
                    *bmin = bmin.min(bwp);
                    *bmax = bmax.max(bwp);
                    let wn = raw_normals
                        .get(local_idx)
                        .map(|n| normalize_det_vec3(bake_nrm * Vec3::from_array(*n), face_n))
                        .unwrap_or(face_n);
                    let uv = raw_uvs
                        .get(local_idx)
                        .copied()
                        .unwrap_or_else(|| triplanar_box_uv(wp, wn));
                    let color_ao = raw_colors.get(local_idx).copied().unwrap_or_else(|| {
                        let ao = 0.78 + 0.22 * (bwp.y / 0.65).clamp(0.0, 1.0);
                        let moisture = (1.0 - (bwp.y / 0.95).clamp(0.0, 1.0))
                            * (1.0 - wn.y.abs() * 0.35);
                        [ao, 0.0, moisture, 1.0]
                    });
                    verts.push(VertexData {
                        pos_u: [wp.x, wp.y, wp.z, uv[0]],
                        norm_v: [wn.x, wn.y, wn.z, uv[1]],
                        color_ao,
                    });
                    if has_skin {
                        skin_weights.push(SkinVertexWeights {
                            joints: raw_joints[local_idx],
                            weights: raw_weights[local_idx],
                        });
                    }
                }
            }
            if verts.is_empty() {
                continue;
            }

            let mesh_blake3 = *blake3::hash(bytemuck::cast_slice(&verts)).as_bytes();
            let mat = prim.material();
            let mat_name = mat.name().unwrap_or("");
            let mat_lower = mat_name.to_ascii_lowercase();
            let pbr = mat.pbr_metallic_roughness();
            let bc = pbr.base_color_factor();
            let em = mat.emissive_factor();
            let has_emissive = em[0] > 0.0 || em[1] > 0.0 || em[2] > 0.0;

            let albedo_tex = pbr
                .base_color_texture()
                .and_then(|ti| decode_gltf_image(&ti.texture().source(), bin, true, img_cache));
            let normal_tex_info = mat.normal_texture();
            let normal_scale = normal_tex_info.as_ref().map_or(1.0, |n| n.scale());
            let normal_tex = normal_tex_info
                .and_then(|ti| decode_gltf_image(&ti.texture().source(), bin, false, img_cache));
            let occ_tex = mat
                .occlusion_texture()
                .and_then(|ti| decode_gltf_image(&ti.texture().source(), bin, false, img_cache));
            let mr_tex = pbr
                .metallic_roughness_texture()
                .and_then(|ti| decode_gltf_image(&ti.texture().source(), bin, false, img_cache));
            let orm_tex = build_packed_orm_tex(occ_tex.as_ref(), mr_tex.as_ref());
            let emissive_tex = mat
                .emissive_texture()
                .and_then(|ti| decode_gltf_image(&ti.texture().source(), bin, true, img_cache));

            let alpha_mode = match mat.alpha_mode() {
                gltf::material::AlphaMode::Opaque => GltfAlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => GltfAlphaMode::Mask {
                    cutoff: mat.alpha_cutoff().unwrap_or(0.5),
                },
                gltf::material::AlphaMode::Blend => GltfAlphaMode::Blend,
            };
            let double_sided = mat.double_sided();

            let base_color = if has_emissive && emissive_tex.is_none() {
                [
                    (bc[0] + em[0] * 2.2).clamp(0.0, 4.0),
                    (bc[1] + em[1] * 2.2).clamp(0.0, 4.0),
                    (bc[2] + em[2] * 2.2).clamp(0.0, 4.0),
                    bc[3].clamp(0.0, 1.0),
                ]
            } else {
                [
                    bc[0].clamp(0.0, 1.0),
                    bc[1].clamp(0.0, 1.0),
                    bc[2].clamp(0.0, 1.0),
                    bc[3].clamp(0.0, 1.0),
                ]
            };
            let hint_key = if !mat_name.is_empty() {
                mat_name
            } else if !node_name.is_empty() {
                node_name
            } else {
                mesh_name
            };
            let mat_id = SongMaterialId::from_name_hint(hint_key) as u32;
            let tex_weight = if mat_id == SongMaterialId::TacticalOverlayClean as u32 {
                0.0
            } else {
                0.90
            };
            let cutaway_roof = node_lower.contains("roof")
                || node_lower.contains("cutaway")
                || mat_lower.contains("roof")
                || mat_lower.contains("cutaway")
                || mesh_name.to_ascii_lowercase().contains("roof");

            *tri_count += verts.len() / 3;
            out_submeshes.push(LoadedGltfSubmesh {
                name: format!(
                    "{}_{}",
                    if !node_name.is_empty() {
                        node_name
                    } else {
                        "mesh"
                    },
                    prim_idx
                ),
                vertices: verts,
                mesh_blake3,
                base_color,
                metallic: pbr.metallic_factor().clamp(0.0, 1.0),
                roughness: pbr.roughness_factor().clamp(0.045, 1.0),
                tex_weight,
                material_id: mat_id,
                cutaway_roof,
                albedo_tex,
                normal_tex,
                normal_scale,
                orm_tex,
                emissive_tex,
                alpha_mode,
                double_sided,
                skin_weights,
            });
        }
    }

    for child in node.children() {
        walk_node(
            &child,
            world_tf,
            bin,
            img_cache,
            out_submeshes,
            bmin,
            bmax,
            tri_count,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_test_glb(mat_name: &str, node_name: &str) -> Vec<u8> {
        let mut bin = Vec::new();
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
        let uvs: [[f32; 2]; 3] = [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
        let indices: [u16; 3] = [0, 1, 2];

        for p in positions {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for n in normals {
            for c in n {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for t in uvs {
            for c in t {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_str = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"name":"{node_name}","mesh":0,"translation":[0,2,0]}}],"materials":[{{"name":"{mat_name}","pbrMetallicRoughness":{{"baseColorFactor":[0.8,0.7,0.6,1.0],"metallicFactor":0.15,"roughnessFactor":0.65}}}}],"meshes":[{{"name":"m","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}},{{"buffer":0,"byteOffset":72,"byteLength":24}},{{"buffer":0,"byteOffset":96,"byteLength":6}}],"buffers":[{{"byteLength":{}}}]}}"#,
            bin.len()
        );
        let mut json_bytes = json_str.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn glb_loader_parses_multi_material_mesh_and_registers_cas_uri() {
        let glb = build_minimal_test_glb("song_slate_roof_mat", "gatehouse_roof");
        let asset = load_glb_from_bytes("cas://qinghe_1122/test_gatehouse_v1", &glb)
            .expect("valid GLB must load cleanly");

        assert_eq!(asset.triangle_count, 1);
        assert_eq!(asset.submeshes.len(), 1);
        let sm = &asset.submeshes[0];
        assert_eq!(sm.material_id, SongMaterialId::SongSlateRoofTile as u32);
        assert!(sm.cutaway_roof);
        assert_eq!(sm.vertices.len(), 3);
        assert!((asset.bounds_min_m[1] - 2.0).abs() < 1e-5);
        assert!((asset.bounds_max_m[1] - 3.0).abs() < 1e-5);
        assert!((sm.vertices[0].norm_v[2] - 1.0).abs() < 1e-5);

        let mut reg = CasAssetRegistry::new();
        reg.register(asset);
        assert_eq!(reg.len(), 1);
        assert!(reg.get("cas://qinghe_1122/test_gatehouse_v1").is_some());
    }
}
