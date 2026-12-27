//! WebGPU `<25MB` Instant-Play Same-Source Distillation Pipeline (`nomos cook`).
//!
//! Converts a desktop ray-traced [`ResolvedSceneLockfile`] into a self-contained WebGPU bundle:
//! 1. `probes.sh.bin`: Deterministic L2 SH light probes baked via [`RayQueryGiSolver`].
//! 2. `meshlets.bin`: `64v/124t` packed scene geometry meshlets with `LockBorder` + cones.
//! 3. `atlas.ktx2`: Khronos KTX2-header-tagged compressed BasisLZ texture atlas.
//! 4. `scene.resolved.ron`: Canonical resolved lockfile copy.
//! 5. Optional `<guest>.wasm` copied verbatim when `wasm_guest_path` is provided.
//! 6. `index.html`: Instant-play WebGPU bootstrapper.
//! 7. `manifest.json`: Deterministic asset manifest with BLAKE3 integrity hashes.
//!
//! Hard invariant: total emitted bundle byte footprint MUST satisfy `<= 25 MiB`
//! (`WEBGPU_MAX_BUNDLE_BYTES`).

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use glam::{Mat4, Vec3};
use nomos_world_ir::{IrValue, ResolvedSceneLockfile};
use serde::{Deserialize, Serialize};

use crate::meshlet::{build_meshlets_from_positions, MeshletBuildResult};
use crate::rayquery_gi::RayQueryGiSolver;
use crate::scene_renderer::{procedural_song_timber_albedo_64x64, unit_cube_vertices};
use crate::RhiError;

/// Hard WebGPU instant-play total bundle ceiling (`25 MiB = 26,214,400 bytes`).
pub const WEBGPU_MAX_BUNDLE_BYTES: u64 = 25 * 1024 * 1024;

/// Official Khronos KTX2 12-byte file identifier (`«KTX 20»\r\n\x1A\n`).
pub const KTX2_IDENTIFIER: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Binary magic header for distilled `meshlets.bin` payloads.
pub const MESHLETS_BIN_MAGIC: &[u8; 8] = b"NOMS_ML1";

const EMBEDDED_PBR_WGSL: &str = include_str!("embedded/pbr_basic.wgsl");
const EMBEDDED_WEBGPU_JS: &str = include_str!("webgpu_runtime/nomos_webgpu.js");
const EMBEDDED_INDEX_HTML: &str = include_str!("webgpu_runtime/index.html");

/// Configuration governing [`distill_scene_to_webgpu_bundle`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WebGpuDistillConfig {
    /// Bundle size budget in bytes (clamped internally to `<= WEBGPU_MAX_BUNDLE_BYTES`).
    pub max_bundle_bytes: u64,
    /// Spacing between baked L2 SH probes in meters.
    pub probe_spacing_m: f32,
    /// Number of Fibonacci-sphere radiance rays integrated per baked SH probe.
    pub samples_per_probe: u32,
    /// Square texture atlas resolution in pixels (power of two, e.g. `64`).
    pub atlas_dimension: u32,
    /// Optional directory containing `*.glb` prefab meshes to pack into `meshes.bin` + `meshes.json`.
    #[serde(default)]
    pub mesh_assets_dir: Option<PathBuf>,
    /// Optional `cas://` URI prefix used when registering `mesh_assets_dir` (defaults to `cas://qinghe_1122`).
    #[serde(default)]
    pub mesh_uri_prefix: Option<String>,
    /// Optional directory containing `*_albedo.png` / `*_normal.png` / `*_orm.png` overrides to pack
    /// into a 16-layer `256x256` WebGPU material strip (`materials_*.png` + `materials.json`).
    #[serde(default)]
    pub material_bank_dir: Option<PathBuf>,
}

impl Default for WebGpuDistillConfig {
    fn default() -> Self {
        Self {
            max_bundle_bytes: WEBGPU_MAX_BUNDLE_BYTES,
            probe_spacing_m: 6.0,
            samples_per_probe: 8,
            atlas_dimension: 64,
            mesh_assets_dir: None,
            mesh_uri_prefix: None,
            material_bank_dir: None,
        }
    }
}

/// Per-file integrity entry stored inside [`DistilledBundleReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistilledAssetEntry {
    pub file_name: String,
    pub byte_size: u64,
    pub blake3: String,
}

/// Complete report returned by [`distill_scene_to_webgpu_bundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistilledBundleReport {
    pub scene_id: String,
    pub out_dir: String,
    pub files: BTreeMap<String, DistilledAssetEntry>,
    pub total_bytes: u64,
    pub budget_bytes: u64,
    pub meshlet_count: u32,
    pub locked_border_vertex_count: u32,
    pub probe_count: u32,
    pub wasm_guest_included: bool,
    pub bundle_blake3: String,
}

fn build_scene_geometry_meshlets(
    lockfile: &ResolvedSceneLockfile,
) -> Result<(Vec<[f32; 3]>, MeshletBuildResult), RhiError> {
    let origin = lockfile.anchor_cell.origin_world_pos();
    let cube_verts = unit_cube_vertices();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Build deduplicated 8-vertex, 12-triangle boxes per entity so meshlet builder packs shared
    // vertices cleanly and produces genuine multi-meshlet 64v/124t clusters.
    const UNIT_BOX_CORNERS: [[f32; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    const UNIT_BOX_TRIS: [u32; 36] = [
        4, 5, 6, 4, 6, 7, // +Z
        1, 0, 3, 1, 3, 2, // -Z
        5, 1, 2, 5, 2, 6, // +X
        0, 4, 7, 0, 7, 3, // -X
        7, 6, 2, 7, 2, 3, // +Y
        0, 1, 5, 0, 5, 4, // -Y
    ];

    if lockfile.entities.is_empty() {
        // Fallback single ground cube if scene has zero entities.
        let base = 0_u32;
        for v in &cube_verts {
            positions.push([v.pos_u[0], v.pos_u[1], v.pos_u[2]]);
        }
        for i in 0..cube_verts.len() as u32 {
            indices.push(base + i);
        }
    } else {
        for rec in &lockfile.entities {
            let size = rec.bounds_um.size_um();
            let sx = (size[0].max(100_000) as f64 / 1_000_000.0) as f32;
            let sy = (size[1].max(100_000) as f64 / 1_000_000.0) as f32;
            let sz = (size[2].max(100_000) as f64 / 1_000_000.0) as f32;

            let cx =
                ((rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) as f64 / 2_000_000.0) as f32;
            let cy =
                ((rec.bounds_um.min_um[1] + rec.bounds_um.max_um[1]) as f64 / 2_000_000.0) as f32;
            let cz =
                ((rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) as f64 / 2_000_000.0) as f32;

            let base_tf = rec
                .world_pos
                .camera_relative_transform_f32(origin, rec.yaw_micro_rad, 0);
            let model = base_tf
                * Mat4::from_translation(Vec3::new(cx, cy, cz))
                * Mat4::from_scale(Vec3::new(sx, sy, sz));

            let base_idx = positions.len() as u32;
            for c in UNIT_BOX_CORNERS {
                let p = model.transform_point3(Vec3::from_array(c));
                positions.push([p.x, p.y, p.z]);
            }
            for &ti in &UNIT_BOX_TRIS {
                indices.push(base_idx + ti);
            }
        }
    }

    let built = build_meshlets_from_positions(&positions, &indices)?;
    Ok((positions, built))
}

fn encode_meshlets_binary(positions: &[[f32; 3]], built: &MeshletBuildResult) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        32 + positions.len() * 12 + built.meshlets.len() * 256,
    );
    out.extend_from_slice(MESHLETS_BIN_MAGIC);
    out.extend_from_slice(&1_u32.to_le_bytes()); // format version
    out.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    out.extend_from_slice(&(built.meshlets.len() as u32).to_le_bytes());
    out.extend_from_slice(&built.total_triangles.to_le_bytes());
    out.extend_from_slice(&built.meshlet_blake3);

    for p in positions {
        for coord in p {
            out.extend_from_slice(&coord.to_bits().to_le_bytes());
        }
    }
    for m in &built.meshlets {
        out.extend_from_slice(&m.meshlet_id.to_le_bytes());
        out.extend_from_slice(&(m.vertex_indices.len() as u32).to_le_bytes());
        out.extend_from_slice(&m.triangle_count.to_le_bytes());
        out.extend_from_slice(&m.lock_border_mask.to_le_bytes());
        for c in m.bounding_sphere.center {
            out.extend_from_slice(&c.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&m.bounding_sphere.radius.to_bits().to_le_bytes());
        for a in m.normal_cone.axis {
            out.extend_from_slice(&a.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&m.normal_cone.cutoff.to_bits().to_le_bytes());
        for &vi in &m.vertex_indices {
            out.extend_from_slice(&vi.to_le_bytes());
        }
        out.extend_from_slice(&m.local_indices);
    }
    out
}

/// Encodes a deterministic WebGPU-ready Khronos KTX2 file (80-byte spec header + level index +
/// BasisLZ-tagged compressed 4x4 block endpoint payload derived from procedural Song timber atlas).
fn encode_ktx2_compressed_atlas(dimension: u32) -> Vec<u8> {
    let dim = dimension.clamp(16, 256);
    let src_64 = procedural_song_timber_albedo_64x64();

    // Compress into deterministic 4x4 block endpoints (8 bytes/block -> 8x compression vs RGBA8).
    let blocks_x = dim.div_ceil(4);
    let blocks_y = dim.div_ceil(4);
    let mut payload = Vec::with_capacity((blocks_x * blocks_y * 8) as usize);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut sum_r = 0_u32;
            let mut sum_g = 0_u32;
            let mut sum_b = 0_u32;
            let mut min_luma = 255_u8;
            let mut max_luma = 0_u8;
            let mut selector_bits = 0_u16;
            for py in 0..4_u32 {
                for px in 0..4_u32 {
                    let sx = ((bx * 4 + px) * 64 / dim).min(63) as usize;
                    let sy = ((by * 4 + py) * 64 / dim).min(63) as usize;
                    let off = (sy * 64 + sx) * 4;
                    let r = src_64[off];
                    let g = src_64[off + 1];
                    let b = src_64[off + 2];
                    sum_r += u32::from(r);
                    sum_g += u32::from(g);
                    sum_b += u32::from(b);
                    let luma = ((u32::from(r) * 77 + u32::from(g) * 150 + u32::from(b) * 29) >> 8) as u8;
                    min_luma = min_luma.min(luma);
                    max_luma = max_luma.max(luma);
                    if luma > 160 {
                        selector_bits |= 1_u16 << (py * 4 + px);
                    }
                }
            }
            payload.push((sum_r / 16) as u8);
            payload.push((sum_g / 16) as u8);
            payload.push((sum_b / 16) as u8);
            payload.push(min_luma);
            payload.push(max_luma);
            payload.push(0xFF);
            payload.extend_from_slice(&selector_bits.to_le_bytes());
        }
    }

    // Minimal KTX2 Key/Value data tagging Nomos BasisU WebGPU atlas metadata.
    let kvd_entry = b"KTXwriter\0Nomos-RHI-WebGPU-Distiller-v2\0";
    let kvd_len = kvd_entry.len() as u32;
    let mut kvd_block = Vec::with_capacity(4 + kvd_entry.len() + 4);
    kvd_block.extend_from_slice(&kvd_len.to_le_bytes());
    kvd_block.extend_from_slice(kvd_entry);
    while !kvd_block.len().is_multiple_of(4) {
        kvd_block.push(0);
    }

    // KTX2 layout: 80B header + 24B level index (1 mip level) + KVD + mip 0 payload.
    let header_and_index_len = 80_u32 + 24_u32;
    let kvd_offset = header_and_index_len;
    let kvd_byte_len = kvd_block.len() as u32;
    let data_offset = u64::from((kvd_offset + kvd_byte_len).div_ceil(16) * 16);
    let payload_len = payload.len() as u64;

    let mut out = Vec::with_capacity((data_offset + payload_len) as usize);
    out.extend_from_slice(&KTX2_IDENTIFIER); // 0..12
    out.extend_from_slice(&0_u32.to_le_bytes()); // vkFormat = VK_FORMAT_UNDEFINED (BasisU)
    out.extend_from_slice(&1_u32.to_le_bytes()); // typeSize
    out.extend_from_slice(&dim.to_le_bytes()); // pixelWidth
    out.extend_from_slice(&dim.to_le_bytes()); // pixelHeight
    out.extend_from_slice(&0_u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0_u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1_u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&1_u32.to_le_bytes()); // levelCount
    out.extend_from_slice(&1_u32.to_le_bytes()); // supercompressionScheme = 1 (BasisLZ)
    out.extend_from_slice(&0_u32.to_le_bytes()); // dfdByteOffset
    out.extend_from_slice(&0_u32.to_le_bytes()); // dfdByteLength
    out.extend_from_slice(&kvd_offset.to_le_bytes()); // kvdByteOffset
    out.extend_from_slice(&kvd_byte_len.to_le_bytes()); // kvdByteLength
    out.extend_from_slice(&0_u64.to_le_bytes()); // sgdByteOffset
    out.extend_from_slice(&0_u64.to_le_bytes()); // sgdByteLength
    debug_assert_eq!(out.len(), 80);

    // Level 0 index entry (24 bytes): byteOffset, byteLength, uncompressedByteLength.
    out.extend_from_slice(&data_offset.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&u64::from(dim * dim * 4).to_le_bytes());
    out.extend_from_slice(&kvd_block);
    while (out.len() as u64) < data_offset {
        out.push(0);
    }
    out.extend_from_slice(&payload);
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn build_index_html(scene_id: &str) -> String {
    EMBEDDED_INDEX_HTML.replace("{{SCENE_ID}}", &html_escape(scene_id))
}

fn build_scene_json(lockfile: &ResolvedSceneLockfile) -> String {
    let mut out = String::with_capacity(512 + lockfile.entities.len() * 192);
    let ac = lockfile.anchor_cell.0;
    out.push_str("{\n");
    out.push_str(&format!("  \"scene_id\": \"{}\",\n", json_escape(&lockfile.scene_id)));
    out.push_str(&format!("  \"anchor_cell\": [{}, {}, {}],\n", ac.x, ac.y, ac.z));
    out.push_str(&format!(
        "  \"resolved_blake3\": \"{}\",\n",
        json_escape(&lockfile.resolved_blake3)
    ));
    out.push_str("  \"entities\": [\n");
    let count = lockfile.entities.len();
    for (idx, rec) in lockfile.entities.iter().enumerate() {
        let wp = rec.world_pos.0;
        let bmin = rec.bounds_um.min_um;
        let bmax = rec.bounds_um.max_um;
        let cutaway_layer = match rec.merged_fields.get("cutaway_layer") {
            Some(IrValue::Int(v)) => *v,
            _ => 0,
        };
        let lit = matches!(rec.merged_fields.get("lit"), Some(IrValue::Bool(true)));
        let torch_lit = matches!(rec.merged_fields.get("torch_lit"), Some(IrValue::Bool(true)));
        let comma = if idx + 1 < count { "," } else { "" };
        out.push_str(&format!(
            "    {{\"id\": \"{}\", \"prefab\": \"{}\", \"world_pos_um\": [{}, {}, {}], \"yaw_micro_rad\": {}, \"bounds_um\": {{\"min_um\": [{}, {}, {}], \"max_um\": [{}, {}, {}]}}, \"cutaway_layer\": {}, \"lit\": {}, \"torch_lit\": {}}}{comma}\n",
            json_escape(&rec.id),
            json_escape(&rec.prefab.0),
            wp.x, wp.y, wp.z,
            rec.yaw_micro_rad,
            bmin[0], bmin[1], bmin[2],
            bmax[0], bmax[1], bmax[2],
            cutaway_layer,
            lit,
            torch_lit,
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

fn build_manifest_json(
    scene_id: &str,
    budget_bytes: u64,
    meshlet_count: u32,
    locked_border_vertex_count: u32,
    probe_count: u32,
    wasm_guest_file: Option<&str>,
    assets: &BTreeMap<String, DistilledAssetEntry>,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"nomos.webgpu.distill.v1\",\n");
    out.push_str(&format!("  \"scene_id\": \"{}\",\n", json_escape(scene_id)));
    out.push_str(&format!("  \"budget_bytes\": {budget_bytes},\n"));
    out.push_str(&format!("  \"meshlet_count\": {meshlet_count},\n"));
    out.push_str(&format!(
        "  \"locked_border_vertex_count\": {locked_border_vertex_count},\n"
    ));
    out.push_str(&format!("  \"probe_count\": {probe_count},\n"));
    match wasm_guest_file {
        Some(name) => out.push_str(&format!(
            "  \"wasm_guest\": \"{}\",\n",
            json_escape(name)
        )),
        None => out.push_str("  \"wasm_guest\": null,\n"),
    }
    out.push_str("  \"files\": [\n");
    let total_entries = assets.len();
    for (idx, entry) in assets.values().enumerate() {
        let comma = if idx + 1 < total_entries { "," } else { "" };
        out.push_str(&format!(
            "    {{\"file\": \"{}\", \"bytes\": {}, \"blake3\": \"{}\"}}{comma}\n",
            json_escape(&entry.file_name),
            entry.byte_size,
            entry.blake3
        ));
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Distills a resolved scene lockfile into a self-contained `<25MB` instant-play WebGPU bundle:
/// - `probes.sh.bin` (deterministic L2 SH probes baked via [`RayQueryGiSolver`])
/// - `meshlets.bin` (`64v/124t` scene geometry meshlets with `LockBorder` + normal cones)
/// - `atlas.ktx2` (KTX2-header-tagged compressed texture atlas)
/// - `scene.resolved.ron`
/// - `index.html` (WebGPU instant-play bootstrapper)
/// - `manifest.json`
/// - optional copied WASM guest module when `wasm_guest_path` is `Some`.
pub fn distill_scene_to_webgpu_bundle(
    lockfile: &ResolvedSceneLockfile,
    out_dir: &Path,
    wasm_guest_path: Option<&Path>,
    config: &WebGpuDistillConfig,
) -> Result<DistilledBundleReport, RhiError> {
    if !lockfile.verify_integrity() {
        return Err(RhiError::Validation(
            "ResolvedSceneLockfile failed integrity verification before WebGPU distillation"
                .to_owned(),
        ));
    }

    let budget_bytes = config.max_bundle_bytes.min(WEBGPU_MAX_BUNDLE_BYTES);
    if budget_bytes == 0 {
        return Err(RhiError::Validation(
            "WebGpuDistillConfig::max_bundle_bytes must be > 0".to_owned(),
        ));
    }

    fs::create_dir_all(out_dir).map_err(|e| RhiError::Io(format!("{}: {e}", out_dir.display())))?;

    // 1. Bake deterministic L2 SH light probes (`probes.sh.bin`).
    let anchor = lockfile.anchor_cell.origin_world_pos();
    let mut gi_solver = RayQueryGiSolver::from_resolved_scene(lockfile, anchor);

    let mut min_p = Vec3::new(-12.0, 0.5, -24.0);
    let mut max_p = Vec3::new(12.0, 6.5, 4.0);
    if !lockfile.entities.is_empty() {
        let mut s_min = Vec3::splat(f32::INFINITY);
        let mut s_max = Vec3::splat(f32::NEG_INFINITY);
        for rec in &lockfile.entities {
            let rel = rec.world_pos.camera_relative_meters_f32(anchor);
            s_min = s_min.min(rel);
            s_max = s_max.max(rel);
        }
        min_p = Vec3::new(s_min.x - 2.0, 1.0, s_min.z - 2.0);
        max_p = Vec3::new(s_max.x + 2.0, (s_max.y + 2.0).max(3.0), s_max.z + 2.0);
    }
    gi_solver.bake_spatial_hash_sh(min_p, max_p, config.probe_spacing_m, config.samples_per_probe);
    let probes_bin = gi_solver.sh_cache.encode_probes_binary();
    let probe_count = gi_solver.sh_cache.probe_count() as u32;

    // 2. Pack 64v/124t scene geometry meshlets (`meshlets.bin`).
    let (positions, meshlets) = build_scene_geometry_meshlets(lockfile)?;
    let meshlets_bin = encode_meshlets_binary(&positions, &meshlets);
    let meshlet_count = meshlets.meshlets.len() as u32;
    let locked_border_vertex_count = meshlets.locked_border_vertices.len() as u32;

    // 3. Emit KTX2-header-tagged compressed texture atlas (`atlas.ktx2`).
    let atlas_ktx2 = encode_ktx2_compressed_atlas(config.atlas_dimension);

    // 4. Canonical `scene.resolved.ron`.
    let resolved_ron = lockfile
        .to_ron_pretty()
        .map_err(|e| RhiError::Validation(e.to_string()))?;

    // Collect payload map in deterministic BTreeMap order before enforcing budget & writing.
    let mut payloads: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    payloads.insert("probes.sh.bin".to_owned(), probes_bin);
    payloads.insert("meshlets.bin".to_owned(), meshlets_bin);
    payloads.insert("atlas.ktx2".to_owned(), atlas_ktx2);
    payloads.insert("scene.resolved.ron".to_owned(), resolved_ron.into_bytes());
    payloads.insert("scene.json".to_owned(), build_scene_json(lockfile).into_bytes());
    payloads.insert("pbr_basic.wgsl".to_owned(), EMBEDDED_PBR_WGSL.as_bytes().to_vec());
    payloads.insert("nomos_webgpu.js".to_owned(), EMBEDDED_WEBGPU_JS.as_bytes().to_vec());

    // 4b. Optional Phase B .glb prefab vertex pack + 16-layer 256px OpenPBR material strips.
    #[cfg(not(target_arch = "wasm32"))]
    pack_optional_phase_b_webgpu_assets(lockfile, config, &mut payloads)?;
    #[cfg(target_arch = "wasm32")]
    let _ = (&config.mesh_assets_dir, &config.mesh_uri_prefix, &config.material_bank_dir);

    // 5. Optional WASM guest copy.
    let mut wasm_guest_name: Option<String> = None;
    if let Some(wasm_src) = wasm_guest_path {
        let bytes = fs::read(wasm_src)
            .map_err(|e| RhiError::Io(format!("{}: {e}", wasm_src.display())))?;
        let fname = wasm_src
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .unwrap_or("guest.wasm")
            .to_owned();
        wasm_guest_name = Some(fname.clone());
        payloads.insert(fname, bytes);
    }

    // 6. `index.html` instant-play WebGPU runtime shell.
    payloads.insert("index.html".to_owned(), build_index_html(&lockfile.scene_id).into_bytes());

    // Build pre-manifest entries so manifest.json carries exact BLAKE3 for every bundle file.
    let mut files: BTreeMap<String, DistilledAssetEntry> = BTreeMap::new();
    for (name, data) in &payloads {
        files.insert(
            name.clone(),
            DistilledAssetEntry {
                file_name: name.clone(),
                byte_size: data.len() as u64,
                blake3: blake3::hash(data).to_hex().to_string(),
            },
        );
    }

    // 7. `manifest.json`.
    let manifest_json = build_manifest_json(
        &lockfile.scene_id,
        budget_bytes,
        meshlet_count,
        locked_border_vertex_count,
        probe_count,
        wasm_guest_name.as_deref(),
        &files,
    );
    let manifest_bytes = manifest_json.into_bytes();
    files.insert(
        "manifest.json".to_owned(),
        DistilledAssetEntry {
            file_name: "manifest.json".to_owned(),
            byte_size: manifest_bytes.len() as u64,
            blake3: blake3::hash(&manifest_bytes).to_hex().to_string(),
        },
    );
    payloads.insert("manifest.json".to_owned(), manifest_bytes);

    // 8. Enforce hard <= 25 MiB budget BEFORE persisting bundle outputs.
    let total_bytes: u64 = payloads.values().map(|v| v.len() as u64).sum();
    if total_bytes > budget_bytes {
        return Err(RhiError::BudgetExceeded {
            actual_bytes: total_bytes,
            limit_bytes: budget_bytes,
        });
    }

    let mut bundle_hasher = blake3::Hasher::new();
    bundle_hasher.update(b"NOMOS_WEBGPU_BUNDLE_V1");
    bundle_hasher.update(&(payloads.len() as u32).to_le_bytes());

    for (name, data) in &payloads {
        let dest = out_dir.join(name);
        fs::write(&dest, data).map_err(|e| RhiError::Io(format!("{}: {e}", dest.display())))?;
        bundle_hasher.update(&(name.len() as u32).to_le_bytes());
        bundle_hasher.update(name.as_bytes());
        bundle_hasher.update(&(data.len() as u64).to_le_bytes());
        bundle_hasher.update(data);
    }

    Ok(DistilledBundleReport {
        scene_id: lockfile.scene_id.clone(),
        out_dir: out_dir.display().to_string(),
        files,
        total_bytes,
        budget_bytes,
        meshlet_count,
        locked_border_vertex_count,
        probe_count,
        wasm_guest_included: wasm_guest_name.is_some(),
        bundle_blake3: bundle_hasher.finalize().to_hex().to_string(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_rgba_strip_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, RhiError> {
    let mut buf = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buf, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::default());
        encoder.set_filter(png::Filter::Paeth);
        let mut writer = encoder
            .write_header()
            .map_err(|e| RhiError::Io(format!("PNG header error: {e}")))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| RhiError::Io(format!("PNG encode error: {e}")))?;
    }
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_optional_phase_b_webgpu_assets(
    lockfile: &ResolvedSceneLockfile,
    config: &WebGpuDistillConfig,
    payloads: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), RhiError> {
    if let Some(dir) = config.mesh_assets_dir.as_deref() {
        if dir.is_dir() {
            let prefix = config
                .mesh_uri_prefix
                .as_deref()
                .unwrap_or("cas://qinghe_1122");
            let reg = crate::gltf_loader::CasAssetRegistry::load_directory(dir, prefix)?;
            let mut needed: BTreeSet<String> = lockfile
                .entities
                .iter()
                .map(|rec| rec.prefab.0.clone())
                .collect();
            let patrol_uri = format!("{}/jin_heavy_sentry_v1", prefix.trim_end_matches('/'));
            if reg.get(&patrol_uri).is_some() {
                needed.insert(patrol_uri);
            }
            for dressing_stem in [
                "song_pine_tree_v1",
                "song_bamboo_clump_v1",
                "song_moss_rock_v1",
                "song_wooden_cart_v1",
                "song_grain_sack_stack_v1",
                "song_wine_jar_cluster_v1",
                "song_hitching_post_v1",
                "song_stone_lantern_v1",
                "song_banner_pole_v1",
                "song_barricade_chevaux_v1",
                "song_stone_steps_v1",
            ] {
                let duri = format!("{}/{dressing_stem}", prefix.trim_end_matches('/'));
                if reg.get(&duri).is_some() {
                    needed.insert(duri);
                }
            }

            let mut meshes_bin: Vec<u8> = Vec::new();
            let mut next_vert = crate::scene_renderer::UNIT_CUBE_VERTEX_COUNT;
            let mut prefab_entries: Vec<String> = Vec::new();
            for uri in needed {
                let Some(asset) = reg.get(&uri) else {
                    continue;
                };
                // Keep WebGPU bundle lean (<15 MiB): high-poly desktop showcase scans (>10k tris)
                // stay native-resident rather than inflating meshes.bin.
                if asset.triangle_count > 10_000 {
                    continue;
                }
                let mut sm_entries = Vec::new();
                for sm in &asset.submeshes {
                    if sm.vertices.is_empty() {
                        continue;
                    }
                    let vstart = next_vert;
                    let vcount = sm.vertices.len() as u32;
                    meshes_bin.extend_from_slice(bytemuck::cast_slice(&sm.vertices));
                    next_vert += vcount;
                    sm_entries.push(format!(
                        "      {{\"vertex_start\": {vstart}, \"vertex_count\": {vcount}, \"base_color\": [{:.6}, {:.6}, {:.6}, {:.6}], \"metallic\": {:.6}, \"roughness\": {:.6}, \"tex_weight\": {:.6}, \"material_id\": {}, \"cutaway_roof\": {}}}",
                        sm.base_color[0],
                        sm.base_color[1],
                        sm.base_color[2],
                        sm.base_color[3],
                        sm.metallic,
                        sm.roughness,
                        sm.tex_weight,
                        sm.material_id,
                        sm.cutaway_roof
                    ));
                }
                if !sm_entries.is_empty() {
                    prefab_entries.push(format!(
                        "    \"{}\": [\n{}\n    ]",
                        json_escape(&uri),
                        sm_entries.join(",\n")
                    ));
                }
            }

            let total_static_vertices = next_vert - crate::scene_renderer::UNIT_CUBE_VERTEX_COUNT;
            if total_static_vertices > 0 {
                let meshes_json = format!(
                    "{{\n  \"vertex_offset_base\": {},\n  \"total_static_vertices\": {total_static_vertices},\n  \"prefabs\": {{\n{}\n  }}\n}}\n",
                    crate::scene_renderer::UNIT_CUBE_VERTEX_COUNT,
                    prefab_entries.join(",\n")
                );
                payloads.insert("meshes.bin".to_owned(), meshes_bin);
                payloads.insert("meshes.json".to_owned(), meshes_json.into_bytes());
            }
        }
    }

    if let Some(mat_dir) = config.material_bank_dir.as_deref() {
        if mat_dir.is_dir() {
            let bank = crate::material_bank::PbrMaterialBank::load_from_dir_or_default(mat_dir);
            let chain = bank.build_mip_chains();
            let lvl = chain
                .levels
                .iter()
                .find(|l| l.size <= 256)
                .unwrap_or(&chain.levels[0]);
            let strip_h = lvl.size * bank.layer_count;
            let alb_png = encode_rgba_strip_png(lvl.size, strip_h, &lvl.albedo_rgba8)?;
            let nrm_png = encode_rgba_strip_png(lvl.size, strip_h, &lvl.normal_rgba8)?;
            let orm_png = encode_rgba_strip_png(lvl.size, strip_h, &lvl.orm_rgba8)?;
            let mats_json = format!(
                "{{\"size\": {}, \"layers\": {}}}\n",
                lvl.size, bank.layer_count
            );
            payloads.insert("materials_albedo.png".to_owned(), alb_png);
            payloads.insert("materials_normal.png".to_owned(), nrm_png);
            payloads.insert("materials_orm.png".to_owned(), orm_png);
            payloads.insert("materials.json".to_owned(), mats_json.into_bytes());
        }
    }

    Ok(())
}
