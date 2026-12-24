//! Host-Inverted `wasmtime::Memory` Zero-Copy POD SoA Arena.
//!
//! Allocates 8-byte-aligned POD SoA columns directly inside a host-owned 32-bit
//! `wasmtime::Memory` imported by WASM guests as `"nomos_host" "soa_memory"`.
//! Uses Wasmtime 42's safe `Memory::data` / `Memory::data_mut` + `bytemuck` for 100% safe
//! (`#![forbid(unsafe_code)]`) zero-copy host/guest shared memory access, deterministic BLAKE3
//! state hashing, atomic transactional schema migration, and full linear-memory snapshot/restore
//! on guest traps.

use std::collections::BTreeMap;

use nomos_ecs::PodComponent;
use serde::{Deserialize, Serialize};
use wasmtime::{AsContext, AsContextMut, Memory, MemoryType, Store};

use crate::migration::{migrate_soa_column, plan_schema_migration, SchemaMigrationPlan};
use crate::{ComponentSchemaManifest, WasmHostError};

/// WASM import module name for the host-inverted SoA linear memory.
pub const HOST_MEMORY_MODULE: &str = "nomos_host";

/// WASM import field name for the host-inverted SoA linear memory.
pub const HOST_MEMORY_NAME: &str = "soa_memory";

/// Standard WebAssembly linear memory page size (`64 KiB`).
pub const WASM_PAGE_BYTES: u32 = 65_536;

/// Required byte alignment for every SoA column base offset inside linear memory.
pub const SOA_COLUMN_ALIGN: u32 = 8;

/// Reserved header bytes at linear address `0..64` so no valid column starts at offset `0`.
pub const SOA_ARENA_BASE_OFFSET: u32 = 64;

/// Layout metadata of a registered POD SoA column inside [`InvertedSoaArena`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoaColumnLayout {
    pub manifest: ComponentSchemaManifest,
    pub base_offset: u32,
    pub stride_bytes: u32,
    pub capacity: u32,
    pub byte_len: u32,
}

/// Internal backup snapshot of arena metadata + linear memory bytes for transactional rollback.
#[derive(Clone)]
pub(crate) struct ArenaRollbackCheckpoint {
    columns: BTreeMap<String, SoaColumnLayout>,
    column_order: Vec<String>,
    next_offset: u32,
    memory_bytes: Vec<u8>,
}

/// Host-owned 32-bit `wasmtime::Memory` backing zero-copy shared POD SoA columns.
pub struct InvertedSoaArena {
    memory: Memory,
    max_pages: u32,
    next_offset: u32,
    columns: BTreeMap<String, SoaColumnLayout>,
    column_order: Vec<String>,
}

#[inline]
fn align_up_u32(value: u32, align: u32) -> Option<u32> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

impl InvertedSoaArena {
    /// Creates a new host-inverted 32-bit `wasmtime::Memory` arena with `initial_pages..=max_pages`
    /// (`64 KiB` per page, backed by Wasmtime's default 32-bit guard pages).
    pub fn new<T: 'static>(
        mut store: impl AsContextMut<Data = T>,
        initial_pages: u32,
        max_pages: u32,
    ) -> Result<Self, WasmHostError> {
        if initial_pages == 0 || max_pages < initial_pages {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "invalid WASM memory page bounds: initial_pages={initial_pages}, max_pages={max_pages}"
            )));
        }
        let mem_ty = MemoryType::new(initial_pages, Some(max_pages));
        let memory = Memory::new(&mut store, mem_ty)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        // Write deterministic magic header in reserved bytes 0..16 so address 0 is never a column.
        let data = memory.data_mut(&mut store);
        data[..8].copy_from_slice(b"NOMOSSOA");
        data[8..12].copy_from_slice(&1_u32.to_le_bytes());
        data[12..16].copy_from_slice(&SOA_ARENA_BASE_OFFSET.to_le_bytes());

        Ok(Self {
            memory,
            max_pages,
            next_offset: SOA_ARENA_BASE_OFFSET,
            columns: BTreeMap::new(),
            column_order: Vec::new(),
        })
    }

    /// Returns the underlying `wasmtime::Memory` handle for linking as `"nomos_host" "soa_memory"`.
    #[inline]
    pub fn memory(&self) -> Memory {
        self.memory
    }

    /// Configured maximum linear memory pages.
    #[inline]
    pub const fn max_pages(&self) -> u32 {
        self.max_pages
    }

    /// Current high-water byte offset allocated inside linear memory.
    #[inline]
    pub const fn used_bytes(&self) -> u32 {
        self.next_offset
    }

    /// Current total byte size of the backing `wasmtime::Memory`.
    #[inline]
    pub fn memory_byte_len<T: 'static>(&self, store: impl AsContext<Data = T>) -> usize {
        self.memory.data(&store).len()
    }

    /// Ensures the backing `wasmtime::Memory` is large enough to cover `required_bytes`.
    fn ensure_byte_capacity<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        required_bytes: usize,
    ) -> Result<(), WasmHostError> {
        let max_bytes = (self.max_pages as usize).saturating_mul(WASM_PAGE_BYTES as usize);
        if required_bytes > max_bytes {
            return Err(WasmHostError::ArenaCapacityExceeded {
                required_bytes,
                max_bytes,
            });
        }
        let current_bytes = self.memory.data(&store).len();
        if required_bytes <= current_bytes {
            return Ok(());
        }
        let page_size = WASM_PAGE_BYTES as usize;
        let needed_pages = required_bytes.div_ceil(page_size) as u64;
        let current_pages = self.memory.size(&store);
        if needed_pages > current_pages {
            let delta = needed_pages - current_pages;
            self.memory
                .grow(&mut store, delta)
                .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        }
        Ok(())
    }

    /// Registers a new 8-byte-aligned [`PodComponent`] SoA column directly inside guest linear
    /// memory, zero-initializing all `capacity` slots.
    pub fn register_column<T: 'static, C: PodComponent>(
        &mut self,
        store: impl AsContextMut<Data = T>,
        capacity: u32,
        fields: &[(&str, u32, u32)],
    ) -> Result<SoaColumnLayout, WasmHostError> {
        let manifest = ComponentSchemaManifest::from_descriptors::<C>(fields);
        self.register_manifest(store, capacity, manifest)
    }

    /// Registers a new 8-byte-aligned column from a [`ComponentSchemaManifest`] directly inside
    /// guest linear memory, zero-initializing all `capacity` slots.
    pub fn register_manifest<T: 'static>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        capacity: u32,
        manifest: ComponentSchemaManifest,
    ) -> Result<SoaColumnLayout, WasmHostError> {
        if manifest.total_size_bytes == 0 {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "cannot register zero-sized component '{}'",
                manifest.component_name
            )));
        }
        if manifest.align_bytes == 0
            || manifest.align_bytes > SOA_COLUMN_ALIGN
            || !manifest.align_bytes.is_power_of_two()
        {
            return Err(WasmHostError::InvalidSchemaManifest(format!(
                "component '{}' align_bytes={} must be a power-of-two <= {SOA_COLUMN_ALIGN}",
                manifest.component_name, manifest.align_bytes
            )));
        }
        if self.columns.contains_key(&manifest.component_name) {
            return Err(WasmHostError::ColumnAlreadyRegistered(
                manifest.component_name,
            ));
        }

        let base_offset = align_up_u32(self.next_offset, SOA_COLUMN_ALIGN).ok_or_else(|| {
            WasmHostError::ArenaCapacityExceeded {
                required_bytes: usize::MAX,
                max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
            }
        })?;
        let stride_bytes = manifest.total_size_bytes;
        let byte_len = capacity.checked_mul(stride_bytes).ok_or_else(|| {
            WasmHostError::ArenaCapacityExceeded {
                required_bytes: usize::MAX,
                max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
            }
        })?;
        let end_offset = base_offset.checked_add(byte_len).ok_or_else(|| {
            WasmHostError::ArenaCapacityExceeded {
                required_bytes: usize::MAX,
                max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
            }
        })?;

        self.ensure_byte_capacity(&mut store, end_offset as usize)?;

        let data = self.memory.data_mut(&mut store);
        data[base_offset as usize..end_offset as usize].fill(0);

        let layout = SoaColumnLayout {
            manifest,
            base_offset,
            stride_bytes,
            capacity,
            byte_len,
        };
        let name = layout.manifest.component_name.clone();
        self.columns.insert(name.clone(), layout.clone());
        self.column_order.push(name);
        self.next_offset = end_offset;
        Ok(layout)
    }

    /// Returns the registered [`SoaColumnLayout`] for `C` (verifying matching schema ID).
    pub fn column_layout<C: PodComponent>(&self) -> Option<&SoaColumnLayout> {
        let layout = self.columns.get(C::NAME)?;
        (layout.manifest.schema_id == C::schema_id()).then_some(layout)
    }

    /// Returns the registered [`SoaColumnLayout`] by stable component name.
    #[inline]
    pub fn column_layout_by_name(&self, component_name: &str) -> Option<&SoaColumnLayout> {
        self.columns.get(component_name)
    }

    fn resolve_typed_column<C: PodComponent>(&self) -> Result<&SoaColumnLayout, WasmHostError> {
        let () = C::LAYOUT_ASSERT;
        let layout = self
            .columns
            .get(C::NAME)
            .ok_or_else(|| WasmHostError::ColumnNotFound(C::NAME.to_owned()))?;
        let expected = C::schema_id();
        if layout.manifest.schema_id != expected
            || layout.stride_bytes as usize != core::mem::size_of::<C>()
        {
            return Err(WasmHostError::SchemaMismatch {
                component: C::NAME.to_owned(),
                expected,
                actual: layout.manifest.schema_id,
            });
        }
        Ok(layout)
    }

    /// Zero-copy writes `value` directly into `slot` of component `C`'s SoA column inside
    /// host-inverted `wasmtime::Memory`.
    pub fn write_slot<T: 'static, C: PodComponent>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        slot: u32,
        value: &C,
    ) -> Result<(), WasmHostError> {
        let layout = self.resolve_typed_column::<C>()?;
        if slot >= layout.capacity {
            return Err(WasmHostError::SlotOutOfBounds {
                component: C::NAME.to_owned(),
                slot,
                capacity: layout.capacity,
            });
        }
        let start = layout.base_offset as usize + (slot as usize) * (layout.stride_bytes as usize);
        let end = start + layout.stride_bytes as usize;
        let dst = &mut self.memory.data_mut(&mut store)[start..end];
        dst.copy_from_slice(bytemuck::bytes_of(value));
        Ok(())
    }

    /// Zero-copy reads `slot` of component `C`'s SoA column directly from host-inverted
    /// `wasmtime::Memory`.
    pub fn read_slot<T: 'static, C: PodComponent>(
        &self,
        store: impl AsContext<Data = T>,
        slot: u32,
    ) -> Result<C, WasmHostError> {
        let layout = self.resolve_typed_column::<C>()?;
        if slot >= layout.capacity {
            return Err(WasmHostError::SlotOutOfBounds {
                component: C::NAME.to_owned(),
                slot,
                capacity: layout.capacity,
            });
        }
        let start = layout.base_offset as usize + (slot as usize) * (layout.stride_bytes as usize);
        let end = start + layout.stride_bytes as usize;
        let slice = &self.memory.data(&store)[start..end];
        let val = bytemuck::try_from_bytes::<C>(slice)
            .copied()
            .unwrap_or_else(|_| bytemuck::pod_read_unaligned(slice));
        Ok(val)
    }

    /// Returns a direct zero-copy typed slice `&[C]` borrowing `wasmtime::Memory` in-place.
    pub fn column_slice<'a, T: 'static, C: PodComponent>(
        &self,
        store: &'a Store<T>,
    ) -> Result<&'a [C], WasmHostError> {
        let layout = self.resolve_typed_column::<C>()?;
        let start = layout.base_offset as usize;
        let end = start + layout.byte_len as usize;
        let raw = &self.memory.data(store)[start..end];
        bytemuck::try_cast_slice::<u8, C>(raw).map_err(|e| {
            WasmHostError::Runtime(format!(
                "zero-copy cast_slice failed for '{}': {e}",
                C::NAME
            ))
        })
    }

    /// Returns a direct zero-copy mutable typed slice `&mut [C]` borrowing `wasmtime::Memory` in-place.
    pub fn column_slice_mut<'a, T: 'static, C: PodComponent>(
        &self,
        store: &'a mut Store<T>,
    ) -> Result<&'a mut [C], WasmHostError> {
        let layout = self.resolve_typed_column::<C>()?;
        let start = layout.base_offset as usize;
        let end = start + layout.byte_len as usize;
        let raw = &mut self.memory.data_mut(store)[start..end];
        bytemuck::try_cast_slice_mut::<u8, C>(raw).map_err(|e| {
            WasmHostError::Runtime(format!(
                "zero-copy cast_slice_mut failed for '{}': {e}",
                C::NAME
            ))
        })
    }

    /// Returns the raw zero-copy byte slice of a registered column inside `wasmtime::Memory`.
    pub fn raw_column_bytes<'a, T: 'static>(
        &self,
        store: &'a Store<T>,
        component_name: &str,
    ) -> Result<&'a [u8], WasmHostError> {
        let layout = self
            .columns
            .get(component_name)
            .ok_or_else(|| WasmHostError::ColumnNotFound(component_name.to_owned()))?;
        let start = layout.base_offset as usize;
        let end = start + layout.byte_len as usize;
        Ok(&self.memory.data(store)[start..end])
    }

    /// Migrates a single registered column to `new_manifest` inside `wasmtime::Memory`.
    pub fn migrate_column<T: 'static>(
        &mut self,
        store: impl AsContextMut<Data = T>,
        new_manifest: ComponentSchemaManifest,
    ) -> Result<SchemaMigrationPlan, WasmHostError> {
        let mut plans = self.migrate_columns(store, &[new_manifest])?;
        Ok(plans.remove(0))
    }

    /// Atomically validates and migrates a batch of registered columns in-place inside
    /// `wasmtime::Memory`, compacting column offsets on 8-byte boundaries so repeated hot reloads
    /// never leak linear address space.
    ///
    /// If any migration plan fails (e.g., [`WasmHostError::IncompatibleFieldSize`]), no column
    /// metadata or linear memory byte is modified.
    pub fn migrate_columns<T: 'static>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        new_manifests: &[ComponentSchemaManifest],
    ) -> Result<Vec<SchemaMigrationPlan>, WasmHostError> {
        if new_manifests.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 1: Validate all migrations up front before touching linear memory.
        let mut planned: BTreeMap<String, (ComponentSchemaManifest, SchemaMigrationPlan)> =
            BTreeMap::new();
        let mut ordered_plans = Vec::with_capacity(new_manifests.len());

        for new_manifest in new_manifests {
            let old_layout = self
                .columns
                .get(&new_manifest.component_name)
                .ok_or_else(|| WasmHostError::ColumnNotFound(new_manifest.component_name.clone()))?;
            if planned.contains_key(&new_manifest.component_name) {
                return Err(WasmHostError::InvalidSchemaManifest(format!(
                    "duplicate migration target for component '{}'",
                    new_manifest.component_name
                )));
            }
            let plan = plan_schema_migration(&old_layout.manifest, new_manifest)?;
            ordered_plans.push(plan.clone());
            planned.insert(
                new_manifest.component_name.clone(),
                (new_manifest.clone(), plan),
            );
        }

        // Phase 2: Project migrating columns and extract untouched columns cleanly.
        let mut staged: Vec<(String, SoaColumnLayout, Vec<u8>)> =
            Vec::with_capacity(self.column_order.len());
        let mut cursor = SOA_ARENA_BASE_OFFSET;

        {
            let mem_data = self.memory.data(&store);
            for name in &self.column_order {
                let old_layout = &self.columns[name];
                let old_start = old_layout.base_offset as usize;
                let old_end = old_start + old_layout.byte_len as usize;
                let old_slice = &mem_data[old_start..old_end];

                let aligned_base = align_up_u32(cursor, SOA_COLUMN_ALIGN).ok_or_else(|| {
                    WasmHostError::ArenaCapacityExceeded {
                        required_bytes: usize::MAX,
                        max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
                    }
                })?;

                if let Some((new_manifest, plan)) = planned.get(name) {
                    let new_bytes = migrate_soa_column(old_slice, old_layout.capacity, plan)?;
                    let byte_len = u32::try_from(new_bytes.len()).map_err(|_| {
                        WasmHostError::ArenaCapacityExceeded {
                            required_bytes: new_bytes.len(),
                            max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
                        }
                    })?;
                    let next = aligned_base.checked_add(byte_len).ok_or_else(|| {
                        WasmHostError::ArenaCapacityExceeded {
                            required_bytes: usize::MAX,
                            max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
                        }
                    })?;
                    let new_layout = SoaColumnLayout {
                        manifest: new_manifest.clone(),
                        base_offset: aligned_base,
                        stride_bytes: new_manifest.total_size_bytes,
                        capacity: old_layout.capacity,
                        byte_len,
                    };
                    staged.push((name.clone(), new_layout, new_bytes));
                    cursor = next;
                } else {
                    let bytes = old_slice.to_vec();
                    let next = aligned_base
                        .checked_add(old_layout.byte_len)
                        .ok_or_else(|| WasmHostError::ArenaCapacityExceeded {
                            required_bytes: usize::MAX,
                            max_bytes: (self.max_pages as usize) * (WASM_PAGE_BYTES as usize),
                        })?;
                    let mut relocated = old_layout.clone();
                    relocated.base_offset = aligned_base;
                    staged.push((name.clone(), relocated, bytes));
                    cursor = next;
                }
            }
        }

        // Phase 3: Ensure capacity and atomically write compacted columns back into wasmtime::Memory.
        self.ensure_byte_capacity(&mut store, cursor as usize)?;
        let clear_end = (self.next_offset.max(cursor)) as usize;
        {
            let mem_data = self.memory.data_mut(&mut store);
            mem_data[SOA_ARENA_BASE_OFFSET as usize..clear_end].fill(0);
            for (_, layout, bytes) in &staged {
                let start = layout.base_offset as usize;
                let end = start + layout.byte_len as usize;
                mem_data[start..end].copy_from_slice(bytes);
            }
        }

        for (name, layout, _) in staged {
            self.columns.insert(name, layout);
        }
        self.next_offset = cursor;

        Ok(ordered_plans)
    }

    /// Computes a deterministic 32-byte BLAKE3 digest over all registered columns (schemas + live
    /// column bytes inside `wasmtime::Memory`) in canonical `BTreeMap` order.
    pub fn blake3_digest<T: 'static>(&self, store: impl AsContext<Data = T>) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_INVERTED_SOA_V1");
        hasher.update(&(self.columns.len() as u64).to_le_bytes());
        let mem = self.memory.data(&store);
        for (name, layout) in &self.columns {
            hasher.update(name.as_bytes());
            hasher.update(&[0xff]);
            hasher.update(&layout.manifest.schema_id.0.to_le_bytes());
            hasher.update(&layout.base_offset.to_le_bytes());
            hasher.update(&layout.stride_bytes.to_le_bytes());
            hasher.update(&layout.capacity.to_le_bytes());
            let start = layout.base_offset as usize;
            let end = start + layout.byte_len as usize;
            hasher.update(&mem[start..end]);
        }
        *hasher.finalize().as_bytes()
    }

    /// Captures a full byte snapshot of the host-inverted `wasmtime::Memory` for trap rollback.
    pub fn snapshot_bytes<T: 'static>(&self, store: impl AsContext<Data = T>) -> Vec<u8> {
        self.memory.data(&store).to_vec()
    }

    /// Restores the host-inverted `wasmtime::Memory` byte-for-byte from `snapshot`.
    pub fn restore_bytes<T: 'static>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        snapshot: &[u8],
    ) -> Result<(), WasmHostError> {
        let max_bytes = (self.max_pages as usize).saturating_mul(WASM_PAGE_BYTES as usize);
        if snapshot.len() > max_bytes {
            return Err(WasmHostError::SnapshotSizeExceeded {
                snapshot_bytes: snapshot.len(),
                max_bytes,
            });
        }
        self.ensure_byte_capacity(&mut store, snapshot.len())?;
        let data = self.memory.data_mut(&mut store);
        data[..snapshot.len()].copy_from_slice(snapshot);
        if data.len() > snapshot.len() {
            data[snapshot.len()..].fill(0);
        }
        Ok(())
    }

    pub(crate) fn checkpoint<T: 'static>(
        &self,
        store: impl AsContext<Data = T>,
    ) -> ArenaRollbackCheckpoint {
        ArenaRollbackCheckpoint {
            columns: self.columns.clone(),
            column_order: self.column_order.clone(),
            next_offset: self.next_offset,
            memory_bytes: self.snapshot_bytes(store),
        }
    }

    pub(crate) fn rollback<T: 'static>(
        &mut self,
        store: impl AsContextMut<Data = T>,
        checkpoint: ArenaRollbackCheckpoint,
    ) -> Result<(), WasmHostError> {
        self.restore_bytes(store, &checkpoint.memory_bytes)?;
        self.columns = checkpoint.columns;
        self.column_order = checkpoint.column_order;
        self.next_offset = checkpoint.next_offset;
        Ok(())
    }
}
