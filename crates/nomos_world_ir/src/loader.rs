//! Directory-based `.ron` scene loader and deterministic `.resolved.ron` lockfile emitter.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use nomos_core::CellId;
use serde::{Deserialize, Serialize};

use crate::prefab::{PrefabCatalog, PrefabColliderSpec};
use crate::solver::{resolve_entities_with_catalog, ResolvedEntityRecord};
use crate::{EntityIrNode, IrValue, WorldIrError};

/// Top-level scene manifest stored in `<scene_dir>/scene.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneManifest {
    pub scene_id: String,
    pub default_grid_step_um: i64,
    pub anchor_cell: CellId,
}

/// Layer document stored in `<scene_dir>/layers/*.ron`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityLayerDocument {
    pub layer_name: String,
    pub entities: Vec<EntityIrNode>,
}

/// Canonical resolved scene lockfile written to `<scene_dir>/scene.resolved.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSceneLockfile {
    pub format_version: u32,
    pub scene_id: String,
    pub anchor_cell: CellId,
    pub source_blake3: String,
    pub resolved_blake3: String,
    pub entities: Vec<ResolvedEntityRecord>,
}

impl ResolvedSceneLockfile {
    /// Current lockfile schema format version.
    pub const FORMAT_VERSION: u32 = 1;

    /// Computes a deterministic 64-character lowercase hex BLAKE3 digest over resolved records.
    pub fn compute_resolved_blake3(entities: &[ResolvedEntityRecord]) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_RESOLVED_SCENE_V1");
        hasher.update(&(entities.len() as u64).to_le_bytes());
        for rec in entities {
            hash_str(&mut hasher, &rec.id);
            hash_str(&mut hasher, &rec.prefab.0);
            hasher.update(&rec.world_pos.0.x.to_le_bytes());
            hasher.update(&rec.world_pos.0.y.to_le_bytes());
            hasher.update(&rec.world_pos.0.z.to_le_bytes());
            hasher.update(&rec.cell_id.0.x.to_le_bytes());
            hasher.update(&rec.cell_id.0.y.to_le_bytes());
            hasher.update(&rec.cell_id.0.z.to_le_bytes());
            hasher.update(&rec.yaw_micro_rad.to_le_bytes());
            for v in rec.bounds_um.min_um {
                hasher.update(&v.to_le_bytes());
            }
            for v in rec.bounds_um.max_um {
                hasher.update(&v.to_le_bytes());
            }
            hasher.update(&(rec.merged_fields.len() as u64).to_le_bytes());
            for (k, v) in &rec.merged_fields {
                hash_str(&mut hasher, k);
                hash_ir_value(&mut hasher, v);
            }
            match rec.collider {
                None => {
                    hasher.update(&[0]);
                }
                Some(PrefabColliderSpec::Box { half_extents_um }) => {
                    hasher.update(&[1]);
                    for axis in half_extents_um {
                        hasher.update(&axis.to_le_bytes());
                    }
                }
                Some(PrefabColliderSpec::Capsule {
                    half_cylinder_height_um,
                    radius_um,
                }) => {
                    hasher.update(&[2]);
                    hasher.update(&half_cylinder_height_um.to_le_bytes());
                    hasher.update(&radius_um.to_le_bytes());
                }
                Some(PrefabColliderSpec::Sphere { radius_um }) => {
                    hasher.update(&[3]);
                    hasher.update(&radius_um.to_le_bytes());
                }
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Returns `true` iff `format_version` matches and `resolved_blake3` matches `entities`.
    pub fn verify_integrity(&self) -> bool {
        self.format_version == Self::FORMAT_VERSION
            && self.resolved_blake3 == Self::compute_resolved_blake3(&self.entities)
    }

    /// Serializes this lockfile as canonical pretty RON text.
    pub fn to_ron_pretty(&self) -> Result<String, WorldIrError> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| WorldIrError::Ron(e.to_string()))
    }

    /// Parses and integrity-checks a [`ResolvedSceneLockfile`] from RON text.
    pub fn from_ron_str(ron_text: &str) -> Result<Self, WorldIrError> {
        let lockfile: Self =
            ron::from_str(ron_text).map_err(|e| WorldIrError::Ron(e.to_string()))?;
        Ok(lockfile)
    }
}

/// Platform-independent (Native & WASM32) in-memory representation of a scene directory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneVirtualDirectory {
    pub scene_ron: String,
    pub prefab_files: BTreeMap<String, String>,
    pub layer_files: BTreeMap<String, String>,
}

impl SceneVirtualDirectory {
    /// Computes a deterministic 64-char hex BLAKE3 digest over all source RON files.
    pub fn compute_source_blake3(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_SCENE_SOURCE_V1");
        hash_str(&mut hasher, &self.scene_ron);
        hasher.update(&(self.prefab_files.len() as u64).to_le_bytes());
        for (name, content) in &self.prefab_files {
            hash_str(&mut hasher, name);
            hash_str(&mut hasher, content);
        }
        hasher.update(&(self.layer_files.len() as u64).to_le_bytes());
        for (name, content) in &self.layer_files {
            hash_str(&mut hasher, name);
            hash_str(&mut hasher, content);
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Parses, merges prefabs, validates layers, and solves into a [`ResolvedSceneLockfile`].
    pub fn resolve(&self) -> Result<ResolvedSceneLockfile, WorldIrError> {
        let manifest: SceneManifest =
            ron::from_str(&self.scene_ron).map_err(|e| WorldIrError::Ron(e.to_string()))?;
        if manifest.default_grid_step_um <= 0 {
            return Err(WorldIrError::InvalidGridStep(manifest.default_grid_step_um));
        }

        let mut catalog = PrefabCatalog::new();
        for content in self.prefab_files.values() {
            catalog.merge_ron_str(content)?;
        }

        let mut all_entities = Vec::new();
        for content in self.layer_files.values() {
            let layer: EntityLayerDocument =
                ron::from_str(content).map_err(|e| WorldIrError::Ron(e.to_string()))?;
            all_entities.extend(layer.entities);
        }

        let resolved_entities = resolve_entities_with_catalog(&all_entities, &catalog)?;
        let source_blake3 = self.compute_source_blake3();
        let resolved_blake3 = ResolvedSceneLockfile::compute_resolved_blake3(&resolved_entities);

        Ok(ResolvedSceneLockfile {
            format_version: ResolvedSceneLockfile::FORMAT_VERSION,
            scene_id: manifest.scene_id,
            anchor_cell: manifest.anchor_cell,
            source_blake3,
            resolved_blake3,
            entities: resolved_entities,
        })
    }
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hash_ir_value(hasher: &mut blake3::Hasher, value: &IrValue) {
    match value {
        IrValue::Bool(b) => {
            hasher.update(&[1, u8::from(*b)]);
        }
        IrValue::IntMicrometers(v) => {
            hasher.update(&[2]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::Int(v) => {
            hasher.update(&[3]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::FixedPermille(v) => {
            hasher.update(&[4]);
            hasher.update(&v.to_le_bytes());
        }
        IrValue::Symbol(s) => {
            hasher.update(&[5]);
            hash_str(hasher, s);
        }
        IrValue::List(items) => {
            hasher.update(&[6]);
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_ir_value(hasher, item);
            }
        }
    }
}

fn read_sorted_ron_dir(dir: &Path) -> Result<BTreeMap<String, String>, WorldIrError> {
    let mut files = BTreeMap::new();
    if !dir.exists() {
        return Ok(files);
    }
    let entries = fs::read_dir(dir).map_err(|e| WorldIrError::Io(format!("{}: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| WorldIrError::Io(e.to_string()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_ron = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ron"));
        if !is_ron {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| WorldIrError::Io(format!("non-UTF8 filename: {}", path.display())))?
            .to_owned();
        if name.ends_with(".resolved.ron") {
            continue;
        }
        let content = fs::read_to_string(&path)
            .map_err(|e| WorldIrError::Io(format!("{}: {e}", path.display())))?;
        files.insert(name, content);
    }
    Ok(files)
}

/// Loads `scene.ron`, `prefabs/*.ron`, and `layers/*.ron` deterministically sorted by filename.
pub fn load_scene_directory(dir: &Path) -> Result<SceneVirtualDirectory, WorldIrError> {
    let scene_path = dir.join("scene.ron");
    let scene_ron = fs::read_to_string(&scene_path)
        .map_err(|e| WorldIrError::Io(format!("{}: {e}", scene_path.display())))?;
    let prefab_files = read_sorted_ron_dir(&dir.join("prefabs"))?;
    let layer_files = read_sorted_ron_dir(&dir.join("layers"))?;
    Ok(SceneVirtualDirectory {
        scene_ron,
        prefab_files,
        layer_files,
    })
}

/// Loads and resolves a directory-based `.ron` scene into a [`ResolvedSceneLockfile`].
pub fn resolve_scene_directory(dir: &Path) -> Result<ResolvedSceneLockfile, WorldIrError> {
    load_scene_directory(dir)?.resolve()
}

/// Writes `<dir>/scene.resolved.ron` and returns the written path.
pub fn write_resolved_lockfile(
    dir: &Path,
    lockfile: &ResolvedSceneLockfile,
) -> Result<PathBuf, WorldIrError> {
    let out_path = dir.join("scene.resolved.ron");
    let ron_text = lockfile.to_ron_pretty()?;
    fs::write(&out_path, ron_text)
        .map_err(|e| WorldIrError::Io(format!("{}: {e}", out_path.display())))?;
    Ok(out_path)
}
