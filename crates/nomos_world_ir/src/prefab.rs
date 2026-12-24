//! Content-addressed prefab catalog, bounds, semantic sockets, and collider specs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{IrValue, PrefabRef, WorldIrError};

/// Axis-aligned local bounding box in signed micrometers relative to prefab origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundsUm {
    pub min_um: [i64; 3],
    pub max_um: [i64; 3],
}

impl BoundsUm {
    /// Validates that `min_um[axis] <= max_um[axis]` and sizes do not overflow `i64`.
    pub fn validate(&self, label: &str) -> Result<(), WorldIrError> {
        for axis in 0..3 {
            if self.min_um[axis] > self.max_um[axis] {
                return Err(WorldIrError::InvalidBounds(format!(
                    "{label}: min_um[{axis}] ({}) > max_um[{axis}] ({})",
                    self.min_um[axis], self.max_um[axis]
                )));
            }
            if self.max_um[axis].checked_sub(self.min_um[axis]).is_none() {
                return Err(WorldIrError::InvalidBounds(format!(
                    "{label}: extent overflow on axis {axis}"
                )));
            }
        }
        Ok(())
    }

    /// Bounding box extent `(max - min)` per axis in micrometers.
    #[inline]
    pub const fn size_um(self) -> [i64; 3] {
        [
            self.max_um[0] - self.min_um[0],
            self.max_um[1] - self.min_um[1],
            self.max_um[2] - self.min_um[2],
        ]
    }

    /// Half-extents `((max - min) / 2)` per axis in micrometers.
    #[inline]
    pub const fn half_extents_um(self) -> [i64; 3] {
        let size = self.size_um();
        [size[0] / 2, size[1] / 2, size[2] / 2]
    }

    /// Returns `true` iff any axis has zero extent (`min >= max`).
    #[inline]
    pub const fn is_zero_volume(self) -> bool {
        self.min_um[0] >= self.max_um[0]
            || self.min_um[1] >= self.max_um[1]
            || self.min_um[2] >= self.max_um[2]
    }
}

/// Named local attachment socket for deterministic `SnapToSocket` constraints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticSocket {
    pub name: String,
    pub local_offset_um: [i64; 3],
    pub local_yaw_micro_rad: i32,
}

/// Engine-agnostic collision primitive specification stored on a prefab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefabColliderSpec {
    Box {
        half_extents_um: [i64; 3],
    },
    Capsule {
        half_cylinder_height_um: i64,
        radius_um: i64,
    },
    Sphere {
        radius_um: i64,
    },
}

/// Content-addressed prefab template with default fields, sockets, bounds, and collider.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefabDefinition {
    pub uri: PrefabRef,
    pub bounds_um: BoundsUm,
    pub sockets: BTreeMap<String, SemanticSocket>,
    pub default_fields: BTreeMap<String, IrValue>,
    pub collider: Option<PrefabColliderSpec>,
}

/// RON file container holding one or more [`PrefabDefinition`] records (`prefabs/*.ron`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefabCatalogFile {
    pub prefabs: Vec<PrefabDefinition>,
}

/// Deterministic content-addressed registry of [`PrefabDefinition`] templates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefabCatalog {
    prefabs: BTreeMap<PrefabRef, PrefabDefinition>,
}

impl PrefabCatalog {
    /// Creates an empty [`PrefabCatalog`].
    pub fn new() -> Self {
        Self {
            prefabs: BTreeMap::new(),
        }
    }

    /// Number of registered prefabs.
    #[inline]
    pub fn len(&self) -> usize {
        self.prefabs.len()
    }

    /// Returns `true` iff no prefabs are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prefabs.is_empty()
    }

    /// Registers a validated [`PrefabDefinition`], rejecting invalid URIs, bad bounds, or duplicates.
    pub fn register(&mut self, def: PrefabDefinition) -> Result<(), WorldIrError> {
        if !def.uri.is_valid_cas() {
            return Err(WorldIrError::InvalidPrefabUri(def.uri.0));
        }
        def.bounds_um.validate(&def.uri.0)?;
        if self.prefabs.contains_key(&def.uri) {
            return Err(WorldIrError::DuplicatePrefabUri(def.uri.0));
        }
        self.prefabs.insert(def.uri.clone(), def);
        Ok(())
    }

    /// Parses a [`PrefabCatalogFile`] from RON text and registers all definitions.
    pub fn merge_ron_str(&mut self, ron_text: &str) -> Result<usize, WorldIrError> {
        let file: PrefabCatalogFile =
            ron::from_str(ron_text).map_err(|e| WorldIrError::Ron(e.to_string()))?;
        let count = file.prefabs.len();
        for def in file.prefabs {
            self.register(def)?;
        }
        Ok(count)
    }

    /// Looks up a prefab definition by content-addressed URI.
    #[inline]
    pub fn get(&self, uri: &PrefabRef) -> Option<&PrefabDefinition> {
        self.prefabs.get(uri)
    }

    /// Resolves sparse differential overrides on top of the prefab's `default_fields`.
    pub fn resolve_overrides(
        &self,
        uri: &PrefabRef,
        overrides: &BTreeMap<String, IrValue>,
    ) -> Result<BTreeMap<String, IrValue>, WorldIrError> {
        let def = self
            .get(uri)
            .ok_or_else(|| WorldIrError::UnknownPrefab(uri.0.clone()))?;
        let mut merged = def.default_fields.clone();
        for (key, value) in overrides {
            merged.insert(key.clone(), value.clone());
        }
        Ok(merged)
    }
}
