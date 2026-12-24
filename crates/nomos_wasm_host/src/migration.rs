//! Columnar Schema Diff Auto-Migrator for lossless hot-reload across `PodComponent` versions.
//!
//! Matches fields deterministically by `(field_name, size_bytes)` using `BTreeMap` (zero
//! `HashMap`, zero `unsafe`), preserves surviving field bytes across arbitrary reorderings,
//! additions, and removals, zero-initializes newly added fields, drops removed fields, and
//! rejects same-name incompatible-size changes with [`WasmHostError::IncompatibleFieldSize`].

use std::collections::BTreeMap;

use nomos_ecs::{ComponentSchemaId, PodComponent};
use serde::{Deserialize, Serialize};

use crate::{ComponentSchemaManifest, PodFieldDescriptor, WasmHostError};

/// Single deterministic byte-span copy from an old slot offset to a new slot offset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldCopyOp {
    pub field_name: String,
    pub old_offset_bytes: u32,
    pub new_offset_bytes: u32,
    pub size_bytes: u32,
}

/// Deterministic columnar projection plan from an old [`ComponentSchemaManifest`] to a new one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaMigrationPlan {
    pub component_name: String,
    pub old_schema_id: ComponentSchemaId,
    pub new_schema_id: ComponentSchemaId,
    pub old_stride_bytes: u32,
    pub new_stride_bytes: u32,
    pub new_align_bytes: u32,
    /// Surviving fields matched by `(field_name, size_bytes)`, sorted by `(new_offset_bytes, field_name)`.
    pub copy_ops: Vec<FieldCopyOp>,
    /// Newly added fields in the target schema (zero-initialized during migration).
    pub added_fields: Vec<PodFieldDescriptor>,
    /// Removed fields from the source schema (dropped during migration).
    pub removed_fields: Vec<PodFieldDescriptor>,
}

impl SchemaMigrationPlan {
    /// Returns `true` if every byte offset and total stride is unchanged with no added/removed fields.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.old_stride_bytes == self.new_stride_bytes
            && self.added_fields.is_empty()
            && self.removed_fields.is_empty()
            && self
                .copy_ops
                .iter()
                .all(|op| op.old_offset_bytes == op.new_offset_bytes)
    }
}

impl ComponentSchemaManifest {
    /// Builds a [`ComponentSchemaManifest`] directly from a [`PodComponent`] type and its
    /// `(field_name, offset_bytes, size_bytes)` descriptors (e.g., `MyPod::FIELD_DESCRIPTORS`).
    pub fn from_descriptors<C: PodComponent>(fields: &[(&str, u32, u32)]) -> Self {
        let () = C::LAYOUT_ASSERT;
        Self {
            schema_id: C::schema_id(),
            component_name: C::NAME.to_owned(),
            total_size_bytes: core::mem::size_of::<C>() as u32,
            align_bytes: core::mem::align_of::<C>() as u32,
            fields: fields
                .iter()
                .map(|&(name, offset_bytes, size_bytes)| PodFieldDescriptor {
                    field_name: name.to_owned(),
                    offset_bytes,
                    size_bytes,
                })
                .collect(),
        }
    }

    /// Convenience constructor reading `C::FIELD_DESCRIPTORS` emitted by `define_pod_component!`.
    pub fn from_pod_component<C: PodComponent>() -> Self {
        Self::from_descriptors::<C>(C::FIELD_DESCRIPTORS)
    }
}

/// Validates a [`ComponentSchemaManifest`] and returns a deterministic map of field descriptors
/// keyed by field name.
fn validate_manifest<'a>(
    manifest: &'a ComponentSchemaManifest,
    role: &str,
) -> Result<BTreeMap<&'a str, &'a PodFieldDescriptor>, WasmHostError> {
    if manifest.component_name.is_empty() {
        return Err(WasmHostError::InvalidSchemaManifest(format!(
            "{role} manifest has empty component_name"
        )));
    }
    if manifest.total_size_bytes == 0 {
        return Err(WasmHostError::InvalidSchemaManifest(format!(
            "{role} manifest '{}' must have non-zero total_size_bytes",
            manifest.component_name
        )));
    }
    if manifest.align_bytes == 0
        || manifest.align_bytes > 8
        || !manifest.align_bytes.is_power_of_two()
    {
        return Err(WasmHostError::InvalidSchemaManifest(format!(
            "{role} manifest '{}' has invalid align_bytes={} (must be power-of-two <= 8)",
            manifest.component_name, manifest.align_bytes
        )));
    }

    let mut by_name: BTreeMap<&'a str, &'a PodFieldDescriptor> = BTreeMap::new();
    let mut spans: Vec<(u32, u32, &'a str)> = Vec::with_capacity(manifest.fields.len());

    for field in &manifest.fields {
        let end = field
            .offset_bytes
            .checked_add(field.size_bytes)
            .ok_or_else(|| {
                WasmHostError::InvalidSchemaManifest(format!(
                    "{role} manifest '{}' field '{}' offset+size overflow",
                    manifest.component_name, field.field_name
                ))
            })?;
        if end > manifest.total_size_bytes {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "{role} manifest '{}' field '{}' spans {}..{} exceeding total_size_bytes={}",
                manifest.component_name,
                field.field_name,
                field.offset_bytes,
                end,
                manifest.total_size_bytes
            )));
        }
        if by_name.insert(field.field_name.as_str(), field).is_some() {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "{role} manifest '{}' declares duplicate field '{}'",
                manifest.component_name, field.field_name
            )));
        }
        spans.push((field.offset_bytes, end, field.field_name.as_str()));
    }

    // Verify no overlapping fields within the same struct layout.
    spans.sort_by_key(|&(start, end, name)| (start, end, name));
    for pair in spans.windows(2) {
        let (prev_start, prev_end, prev_name) = pair[0];
        let (curr_start, _, curr_name) = pair[1];
        if curr_start < prev_end {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "{role} manifest '{}' fields '{}' ({}..{}) and '{}' (starts at {}) overlap",
                manifest.component_name, prev_name, prev_start, prev_end, curr_name, curr_start
            )));
        }
    }

    Ok(by_name)
}

/// Computes a deterministic [`SchemaMigrationPlan`] mapping columns from `old` to `new`.
///
/// Rules:
/// - Fields with identical `(field_name, size_bytes)` are preserved across any offset reordering.
/// - Fields only present in `new` are recorded in `added_fields` and zero-initialized.
/// - Fields only present in `old` are recorded in `removed_fields` and dropped.
/// - Fields with the same `field_name` but differing `size_bytes` are rejected with
///   [`WasmHostError::IncompatibleFieldSize`].
pub fn plan_schema_migration(
    old: &ComponentSchemaManifest,
    new: &ComponentSchemaManifest,
) -> Result<SchemaMigrationPlan, WasmHostError> {
    if old.component_name != new.component_name {
        return Err(WasmHostError::InvalidSchemaManifest(format!(
            "cannot migrate component '{}' into unrelated component '{}'",
            old.component_name, new.component_name
        )));
    }

    let old_by_name = validate_manifest(old, "source")?;
    let new_by_name = validate_manifest(new, "target")?;

    let mut copy_ops = Vec::new();
    let mut added_fields = Vec::new();
    let mut removed_fields = Vec::new();

    for (&field_name, &new_field) in &new_by_name {
        if let Some(&old_field) = old_by_name.get(field_name) {
            if old_field.size_bytes != new_field.size_bytes {
                return Err(WasmHostError::IncompatibleFieldSize {
                    component: new.component_name.clone(),
                    field_name: field_name.to_owned(),
                    old_size_bytes: old_field.size_bytes,
                    new_size_bytes: new_field.size_bytes,
                });
            }
            copy_ops.push(FieldCopyOp {
                field_name: field_name.to_owned(),
                old_offset_bytes: old_field.offset_bytes,
                new_offset_bytes: new_field.offset_bytes,
                size_bytes: new_field.size_bytes,
            });
        } else {
            added_fields.push(new_field.clone());
        }
    }

    for (&field_name, &old_field) in &old_by_name {
        if !new_by_name.contains_key(field_name) {
            removed_fields.push(old_field.clone());
        }
    }

    copy_ops.sort_by(|a, b| {
        a.new_offset_bytes
            .cmp(&b.new_offset_bytes)
            .then_with(|| a.field_name.cmp(&b.field_name))
    });
    added_fields.sort_by(|a, b| {
        a.offset_bytes
            .cmp(&b.offset_bytes)
            .then_with(|| a.field_name.cmp(&b.field_name))
    });
    removed_fields.sort_by(|a, b| {
        a.offset_bytes
            .cmp(&b.offset_bytes)
            .then_with(|| a.field_name.cmp(&b.field_name))
    });

    Ok(SchemaMigrationPlan {
        component_name: new.component_name.clone(),
        old_schema_id: old.schema_id,
        new_schema_id: new.schema_id,
        old_stride_bytes: old.total_size_bytes,
        new_stride_bytes: new.total_size_bytes,
        new_align_bytes: new.align_bytes,
        copy_ops,
        added_fields,
        removed_fields,
    })
}

/// Applies `plan` across `slot_count` contiguous POD SoA records from `old_bytes`, returning a
/// newly allocated contiguous byte buffer of `slot_count * plan.new_stride_bytes` bytes.
///
/// Surviving fields are copied byte-for-byte into their new offsets; newly added fields and
/// explicit padding bytes are deterministically zero-initialized.
pub fn migrate_soa_column(
    old_bytes: &[u8],
    slot_count: u32,
    plan: &SchemaMigrationPlan,
) -> Result<Vec<u8>, WasmHostError> {
    let slots = slot_count as usize;
    let old_stride = plan.old_stride_bytes as usize;
    let new_stride = plan.new_stride_bytes as usize;

    let required_old = slots.checked_mul(old_stride).ok_or_else(|| {
        WasmHostError::InvalidSchemaManifest(format!(
            "source column byte length overflow for '{}'",
            plan.component_name
        ))
    })?;
    if old_bytes.len() < required_old {
        return Err(WasmHostError::ColumnBufferTooSmall {
            component: plan.component_name.clone(),
            required_bytes: required_old,
            actual_bytes: old_bytes.len(),
        });
    }

    let new_total = slots.checked_mul(new_stride).ok_or_else(|| {
        WasmHostError::InvalidSchemaManifest(format!(
            "target column byte length overflow for '{}'",
            plan.component_name
        ))
    })?;

    let mut new_bytes = vec![0u8; new_total];

    for slot in 0..slots {
        let old_base = slot * old_stride;
        let new_base = slot * new_stride;
        for op in &plan.copy_ops {
            let size = op.size_bytes as usize;
            if size == 0 {
                continue;
            }
            let src_start = old_base + op.old_offset_bytes as usize;
            let dst_start = new_base + op.new_offset_bytes as usize;
            new_bytes[dst_start..dst_start + size]
                .copy_from_slice(&old_bytes[src_start..src_start + size]);
        }
    }

    Ok(new_bytes)
}
