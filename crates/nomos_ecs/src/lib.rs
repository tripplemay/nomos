#![forbid(unsafe_code)]
//! `nomos_ecs` — Dual-Domain Deterministic SoA ECS & One-Way Firewall.
//!
//! Architectural Laws Enforced:
//! 1. **Zero Unsafe in Authoritative Logic**: `#![forbid(unsafe_code)]` with `bytemuck::Pod`
//!    byte-column storage and deterministic `BTreeMap` schema ordering.
//! 2. **WASM32 / Native Layout Lock**: [`PodComponent`] requires `bytemuck::Pod + Zeroable`
//!    and enforces a compile-time `const { assert!(align_of::<Self>() <= 8) }` static assertion.
//! 3. **Type-Level One-Way Firewall**: [`PresentationWorld::sync_from_sim`] ONLY accepts
//!    `&SimWorldView<'_>`, which wraps an immutable `&SimWorld` reference—making reverse
//!    mutation from the presentation layer a compile-time type error.
//! 4. **Zero-Delay Incremental Sync**: Per-column [`DirtyBitset`] pushes only mutated slots.

use std::collections::{BTreeMap, VecDeque};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use nomos_core::{Tick, WorldPos};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Generational entity handle (`8` bytes total, `8`-byte aligned).
#[repr(C, align(8))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Pod,
    Zeroable,
    Serialize,
    Deserialize,
)]
pub struct EntityId {
    pub index: u32,
    pub generation: u32,
}

impl EntityId {
    /// Creates an [`EntityId`] handle from slot index and generation counter.
    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Deterministic 64-bit component schema digest for platform-independent SoA column ordering
/// and Day 6 hot-reload Schema Diff migration.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ComponentSchemaId(pub u64);

/// Cross-WASM compatible POD component contract.
///
/// Binds `bytemuck::Pod + bytemuck::Zeroable` and enforces a compile-time static assertion
/// `const { assert!(core::mem::align_of::<Self>() <= 8) }` so 32-bit `wasmtime::Memory`
/// linear pages and 64-bit native hosts share identical field layouts without pointer/SIMD tearing.
pub trait PodComponent: Pod + Zeroable + Send + Sync + 'static {
    /// Stable ASCII component identifier used to derive [`ComponentSchemaId`].
    const NAME: &'static str;

    /// Monotonic schema version for hot-reload column projection.
    const SCHEMA_VERSION: u32 = 1;

    /// Deterministic `(field_name, offset_bytes, size_bytes)` layout descriptors for
    /// columnar Schema Diff hot-reload migration (auto-populated by [`define_pod_component!`]).
    const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = &[];

    /// Compile-time 8-byte maximum alignment guard.
    const LAYOUT_ASSERT: () = const {
        assert!(
            core::mem::align_of::<Self>() <= 8,
            "PodComponent alignment must be <= 8 bytes for WASM32/Native SoA layout parity"
        );
    };

    /// Evaluates the compile-time alignment assertion and computes the deterministic schema ID.
    #[inline]
    fn schema_id() -> ComponentSchemaId {
        let () = Self::LAYOUT_ASSERT;
        let mut hasher = blake3::Hasher::new();
        hasher.update(Self::NAME.as_bytes());
        hasher.update(&[0xff]);
        hasher.update(&Self::SCHEMA_VERSION.to_le_bytes());
        hasher.update(&(core::mem::size_of::<Self>() as u32).to_le_bytes());
        hasher.update(&(core::mem::align_of::<Self>() as u32).to_le_bytes());
        let digest = hasher.finalize();
        let mut head = [0u8; 8];
        head.copy_from_slice(&digest.as_bytes()[..8]);
        ComponentSchemaId(u64::from_le_bytes(head))
    }
}

/// Built-in authoritative spatial transform POD component (`32` bytes, `8`-byte aligned).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SimTransform {
    /// Authoritative 64-bit micrometer position (`24` bytes, `align(8)`).
    pub position: WorldPos,
    /// Deterministic yaw orientation in microradians around `+Y` (`0` = `-Z` Forward).
    pub yaw_micro_rad: i32,
    /// Deterministic pitch orientation in microradians around `+X`.
    pub pitch_micro_rad: i32,
}

impl SimTransform {
    /// Deterministic `(field_name, offset_bytes, size_bytes)` field descriptors for
    /// columnar Schema Diff hot-reload migration.
    pub const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = &[
        (
            "position",
            core::mem::offset_of!(SimTransform, position) as u32,
            core::mem::size_of::<WorldPos>() as u32,
        ),
        (
            "yaw_micro_rad",
            core::mem::offset_of!(SimTransform, yaw_micro_rad) as u32,
            core::mem::size_of::<i32>() as u32,
        ),
        (
            "pitch_micro_rad",
            core::mem::offset_of!(SimTransform, pitch_micro_rad) as u32,
            core::mem::size_of::<i32>() as u32,
        ),
    ];
}

impl PodComponent for SimTransform {
    const NAME: &'static str = "nomos_ecs::SimTransform";
    const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = Self::FIELD_DESCRIPTORS;
}

/// Declares a cross-WASM ABI-locked [`PodComponent`] struct (`#[repr(C, align(8))]`,
/// `Copy + Clone + Debug + Default + PartialEq + Eq + bytemuck::Pod + bytemuck::Zeroable`),
/// enforces `align_of::<Self>() <= 8` at compile time, implements [`PodComponent`], and emits
/// `pub const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)]` (`(name, offset, size)`)
/// so `nomos_wasm_host` can construct `ComponentSchemaManifest` directly from any POD component.
///
/// # Example
///
/// ```rust
/// use nomos_ecs::{define_pod_component, PodComponent};
///
/// define_pod_component! {
///     /// Authoritative ammunition counter component.
///     pub struct DemoAmmo (name = "demo::Ammo", version = 1) {
///         pub current_rounds: u32,
///         pub max_rounds: u32,
///     }
/// }
///
/// assert_eq!(DemoAmmo::NAME, "demo::Ammo");
/// assert_eq!(DemoAmmo::FIELD_DESCRIPTORS, &[("current_rounds", 0, 4), ("max_rounds", 4, 4)]);
/// ```
#[macro_export]
macro_rules! define_pod_component {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident (name = $schema_name:expr, version = $schema_version:expr $(,)?) {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field_name:ident : $field_ty:ty
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C, align(8))]
        #[derive(
            ::core::marker::Copy,
            ::core::clone::Clone,
            ::core::fmt::Debug,
            ::core::default::Default,
            ::core::cmp::PartialEq,
            ::core::cmp::Eq,
            ::bytemuck::Pod,
            ::bytemuck::Zeroable,
        )]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $field_vis $field_name : $field_ty,
            )*
        }

        const _: () = {
            ::core::assert!(
                ::core::mem::align_of::<$name>() <= 8,
                "define_pod_component!: alignment must be <= 8 bytes for WASM32/Native SoA layout parity"
            );
            ::core::assert!(
                ::core::mem::size_of::<$name>() <= u32::MAX as usize,
                "define_pod_component!: component size must fit in u32"
            );
        };

        impl $name {
            /// Deterministic `(field_name, offset_bytes, size_bytes)` field descriptors for
            /// columnar Schema Diff hot-reload migration.
            pub const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = &[
                $(
                    (
                        ::core::stringify!($field_name),
                        ::core::mem::offset_of!($name, $field_name) as u32,
                        ::core::mem::size_of::<$field_ty>() as u32,
                    ),
                )*
            ];
        }

        impl $crate::PodComponent for $name {
            const NAME: &'static str = $schema_name;
            const SCHEMA_VERSION: u32 = $schema_version;
            const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = Self::FIELD_DESCRIPTORS;
        }
    };

    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident (name = $schema_name:expr $(,)?) {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field_name:ident : $field_ty:ty
            ),* $(,)?
        }
    ) => {
        $crate::define_pod_component! {
            $(#[$meta])*
            $vis struct $name (name = $schema_name, version = 1) {
                $(
                    $(#[$field_meta])*
                    $field_vis $field_name : $field_ty,
                )*
            }
        }
    };

    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field_name:ident : $field_ty:ty
            ),* $(,)?
        }
    ) => {
        $crate::define_pod_component! {
            $(#[$meta])*
            $vis struct $name (
                name = ::core::concat!(::core::module_path!(), "::", ::core::stringify!($name)),
                version = 1
            ) {
                $(
                    $(#[$field_meta])*
                    $field_vis $field_name : $field_ty,
                )*
            }
        }
    };
}

/// Word-packed bitset tracking per-slot incremental mutations for 0-delay Staging push.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyBitset {
    words: Vec<u64>,
}

impl DirtyBitset {
    /// Creates an empty [`DirtyBitset`].
    #[inline]
    pub fn new() -> Self {
        Self { words: Vec::new() }
    }

    /// Marks `slot_index` as dirty, growing the underlying 64-bit word vector as needed.
    #[inline]
    pub fn mark_dirty(&mut self, slot_index: u32) {
        let idx = slot_index as usize;
        let word_idx = idx / 64;
        let bit_idx = idx % 64;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        self.words[word_idx] |= 1_u64 << bit_idx;
    }

    /// Checks whether `slot_index` is currently marked dirty.
    #[inline]
    pub fn is_dirty(&self, slot_index: u32) -> bool {
        let idx = slot_index as usize;
        let word_idx = idx / 64;
        let bit_idx = idx % 64;
        self.words
            .get(word_idx)
            .is_some_and(|w| (w & (1_u64 << bit_idx)) != 0)
    }

    /// Clears all dirty bits in `O(words)` while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Counts total dirty entity slots using hardware/software `count_ones`.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Iterates all dirty slot indices in strictly ascending deterministic order.
    pub fn iter_dirty_indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(word_idx, &word)| DirtyWordIter {
                base_index: (word_idx * 64) as u32,
                remaining_bits: word,
            })
    }
}

struct DirtyWordIter {
    base_index: u32,
    remaining_bits: u64,
}

impl Iterator for DirtyWordIter {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_bits == 0 {
            return None;
        }
        let tz = self.remaining_bits.trailing_zeros();
        self.remaining_bits &= self.remaining_bits - 1;
        Some(self.base_index + tz)
    }
}

/// Safe type-erased POD SoA column backed by contiguous byte storage + slot presence mask.
#[derive(Clone, Debug)]
struct PodSoaColumn {
    name: &'static str,
    elem_size: usize,
    present: DirtyBitset,
    dirty: DirtyBitset,
    raw_bytes: Vec<u8>,
}

impl PodSoaColumn {
    fn new<C: PodComponent>() -> Self {
        let () = C::LAYOUT_ASSERT;
        Self {
            name: C::NAME,
            elem_size: core::mem::size_of::<C>(),
            present: DirtyBitset::new(),
            dirty: DirtyBitset::new(),
            raw_bytes: Vec::new(),
        }
    }

    fn write_slot<C: PodComponent>(&mut self, slot: u32, value: &C) {
        debug_assert_eq!(self.elem_size, core::mem::size_of::<C>());
        let slot_usize = slot as usize;
        if self.elem_size > 0 {
            let needed = (slot_usize + 1) * self.elem_size;
            if self.raw_bytes.len() < needed {
                self.raw_bytes.resize(needed, 0);
            }
            let start = slot_usize * self.elem_size;
            let src = bytemuck::bytes_of(value);
            self.raw_bytes[start..start + self.elem_size].copy_from_slice(src);
        }
        self.present.mark_dirty(slot);
        self.dirty.mark_dirty(slot);
    }

    fn read_slot<C: PodComponent>(&self, slot: u32) -> Option<C> {
        if !self.present.is_dirty(slot) {
            return None;
        }
        if self.elem_size == 0 {
            return Some(C::zeroed());
        }
        let start = (slot as usize) * self.elem_size;
        let slice = self.raw_bytes.get(start..start + self.elem_size)?;
        // Copy through aligned stack value via bytemuck::pod_read_unaligned (100% safe, zero alignment UB).
        Some(bytemuck::pod_read_unaligned(slice))
    }

    fn remove_slot(&mut self, slot: u32) -> bool {
        if !self.present.is_dirty(slot) {
            return false;
        }
        let idx = slot as usize;
        let word_idx = idx / 64;
        let bit_idx = idx % 64;
        if let Some(word) = self.present.words.get_mut(word_idx) {
            *word &= !(1_u64 << bit_idx);
        }
        if self.elem_size > 0 {
            let start = idx * self.elem_size;
            if let Some(slice) = self.raw_bytes.get_mut(start..start + self.elem_size) {
                slice.fill(0);
            }
        }
        self.dirty.mark_dirty(slot);
        true
    }
}

#[derive(Clone, Copy, Debug)]
struct EntitySlotMeta {
    generation: u32,
    alive: bool,
}

/// Errors returned by [`SimWorld`] operations.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EcsError {
    #[error("stale or dead entity handle: index={0}, generation={1}")]
    StaleEntity(u32, u32),
    #[error("simulation tick counter overflow")]
    TickOverflow,
}

/// Authoritative bit-deterministic simulation ECS kernel (`SimWorld`).
///
/// Completely isolated from rendering/GPU/wall-clock state. All internal tables use
/// deterministic `Vec` / `VecDeque` / `BTreeMap` structures—zero `HashMap`.
#[derive(Clone, Debug)]
pub struct SimWorld {
    tick: Tick,
    slots: Vec<EntitySlotMeta>,
    free_slots: VecDeque<u32>,
    alive_count: usize,
    columns: BTreeMap<ComponentSchemaId, PodSoaColumn>,
    despawned_since_clear: Vec<EntityId>,
}

impl Default for SimWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl SimWorld {
    /// Creates a fresh authoritative [`SimWorld`] at [`Tick::GENESIS`].
    pub fn new() -> Self {
        Self {
            tick: Tick::GENESIS,
            slots: Vec::new(),
            free_slots: VecDeque::new(),
            alive_count: 0,
            columns: BTreeMap::new(),
            despawned_since_clear: Vec::new(),
        }
    }

    /// Current authoritative simulation [`Tick`].
    #[inline]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Number of currently alive entities.
    #[inline]
    pub const fn alive_count(&self) -> usize {
        self.alive_count
    }

    /// Advances the authoritative simulation clock by `+1` tick.
    pub fn advance_tick(&mut self) -> Result<Tick, EcsError> {
        self.tick = self.tick.next().ok_or(EcsError::TickOverflow)?;
        Ok(self.tick)
    }

    /// Sets the authoritative simulation [`Tick`] directly when restoring a verified snapshot
    /// or migrated savegame envelope.
    #[inline]
    pub fn set_tick_for_restore(&mut self, tick: Tick) {
        self.tick = tick;
    }

    /// Allocates a generational [`EntityId`], recycling freed slots deterministically (FIFO).
    pub fn spawn(&mut self) -> EntityId {
        self.alive_count += 1;
        if let Some(reused_idx) = self.free_slots.pop_front() {
            let meta = &mut self.slots[reused_idx as usize];
            debug_assert!(!meta.alive);
            meta.alive = true;
            EntityId::new(reused_idx, meta.generation)
        } else {
            let index = u32::try_from(self.slots.len())
                .expect("SimWorld entity capacity exceeded u32::MAX");
            self.slots.push(EntitySlotMeta {
                generation: 1,
                alive: true,
            });
            EntityId::new(index, 1)
        }
    }

    /// Returns `true` iff `entity` refers to an active slot with matching generation.
    #[inline]
    pub fn is_alive(&self, entity: EntityId) -> bool {
        self.slots
            .get(entity.index as usize)
            .is_some_and(|meta| meta.alive && meta.generation == entity.generation)
    }

    /// Despawns `entity`, wiping all attached POD components, recording a despawn event for
    /// incremental presentation cleanup, and bumping the slot generation to invalidate stale handles.
    pub fn despawn(&mut self, entity: EntityId) -> bool {
        if !self.is_alive(entity) {
            return false;
        }
        for col in self.columns.values_mut() {
            col.remove_slot(entity.index);
        }
        let meta = &mut self.slots[entity.index as usize];
        meta.alive = false;
        meta.generation = meta.generation.wrapping_add(1).max(1);
        self.free_slots.push_back(entity.index);
        self.alive_count -= 1;
        self.despawned_since_clear.push(entity);
        true
    }

    /// Inserts or overwrites a [`PodComponent`] for `entity`, marking its SoA slot dirty.
    pub fn insert_component<C: PodComponent>(
        &mut self,
        entity: EntityId,
        component: C,
    ) -> Result<(), EcsError> {
        let () = C::LAYOUT_ASSERT;
        if !self.is_alive(entity) {
            return Err(EcsError::StaleEntity(entity.index, entity.generation));
        }
        let schema_id = C::schema_id();
        let col = self
            .columns
            .entry(schema_id)
            .or_insert_with(PodSoaColumn::new::<C>);
        col.write_slot(entity.index, &component);
        Ok(())
    }

    /// Reads an authoritative [`PodComponent`] value by copy if `entity` is alive and holds `C`.
    pub fn get_component<C: PodComponent>(&self, entity: EntityId) -> Option<C> {
        let () = C::LAYOUT_ASSERT;
        if !self.is_alive(entity) {
            return None;
        }
        let col = self.columns.get(&C::schema_id())?;
        col.read_slot::<C>(entity.index)
    }

    /// Clears all per-column [`DirtyBitset`] trackers and despawn logs after frame staging completes.
    pub fn clear_dirty_tracking(&mut self) {
        for col in self.columns.values_mut() {
            col.dirty.clear();
        }
        self.despawned_since_clear.clear();
    }

    /// Constructs the type-enforced read-only [`SimWorldView`] for [`PresentationWorld::sync_from_sim`].
    #[inline]
    pub fn view(&self) -> SimWorldView<'_> {
        SimWorldView { sim: self }
    }

    /// Computes a deterministic 32-byte BLAKE3 digest of the entire authoritative state tree
    /// (tick, generational slot table, and all POD SoA columns in [`ComponentSchemaId`] order).
    pub fn state_hash_blake3(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_SIMWORLD_V2");
        hasher.update(&self.tick.0.to_le_bytes());
        hasher.update(&(self.slots.len() as u64).to_le_bytes());
        for meta in &self.slots {
            hasher.update(&meta.generation.to_le_bytes());
            hasher.update(&[u8::from(meta.alive)]);
        }
        hasher.update(&(self.columns.len() as u64).to_le_bytes());
        for (schema_id, col) in &self.columns {
            hasher.update(&schema_id.0.to_le_bytes());
            hasher.update(col.name.as_bytes());
            for slot in col.present.iter_dirty_indices() {
                hasher.update(&slot.to_le_bytes());
                if col.elem_size > 0 {
                    let start = (slot as usize) * col.elem_size;
                    hasher.update(&col.raw_bytes[start..start + col.elem_size]);
                }
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// Read-only firewall capability token wrapping an immutable `&SimWorld` borrow.
///
/// Holds a private `&'a SimWorld` field with zero mutable accessors—guaranteeing at compile time
/// that [`PresentationWorld`] and rendering/audio subsystems can NEVER mutate `SimWorld`.
#[derive(Clone, Copy, Debug)]
pub struct SimWorldView<'a> {
    sim: &'a SimWorld,
}

impl<'a> SimWorldView<'a> {
    /// Authoritative [`Tick`] of the borrowed [`SimWorld`].
    #[inline]
    pub const fn tick(&self) -> Tick {
        self.sim.tick()
    }

    /// Number of alive entities in [`SimWorld`].
    #[inline]
    pub const fn alive_count(&self) -> usize {
        self.sim.alive_count()
    }

    /// Checks whether `entity` is alive in [`SimWorld`].
    #[inline]
    pub fn is_alive(&self, entity: EntityId) -> bool {
        self.sim.is_alive(entity)
    }

    /// Resolves the current alive [`EntityId`] for a raw slot index, if alive.
    #[inline]
    pub fn entity_at_slot(&self, slot_index: u32) -> Option<EntityId> {
        let meta = self.sim.slots.get(slot_index as usize)?;
        meta.alive
            .then_some(EntityId::new(slot_index, meta.generation))
    }

    /// Reads a [`PodComponent`] from [`SimWorld`].
    #[inline]
    pub fn get_component<C: PodComponent>(&self, entity: EntityId) -> Option<C> {
        self.sim.get_component::<C>(entity)
    }

    /// Read-only borrow of the [`DirtyBitset`] for component column `C`, if registered.
    #[inline]
    pub fn dirty_bitset<C: PodComponent>(&self) -> Option<&'a DirtyBitset> {
        self.sim.columns.get(&C::schema_id()).map(|c| &c.dirty)
    }

    /// Entities despawned since the last [`SimWorld::clear_dirty_tracking`].
    #[inline]
    pub fn despawned_entities(&self) -> &'a [EntityId] {
        &self.sim.despawned_since_clear
    }

    /// Computes the authoritative BLAKE3 state digest through the read-only view.
    #[inline]
    pub fn state_hash_blake3(&self) -> [u8; 32] {
        self.sim.state_hash_blake3()
    }
}

/// Camera-relative presentation transform derived exclusively from [`SimWorldView`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresentationTransform {
    /// Camera-relative single-precision render offset in meters.
    pub camera_relative_meters: Vec3,
    /// Authoritative source world position cached for camera re-anchoring.
    pub world_pos: WorldPos,
    /// Yaw angle in radians converted via deterministic software scale.
    pub yaw_radians: f32,
}

/// Telemetry summary returned by [`PresentationWorld::sync_from_sim`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    pub synced_tick: Tick,
    pub updated_transforms: usize,
    pub removed_entities: usize,
}

/// Non-deterministic presentation-domain store (GPU staging, particles, spring-bones, interpolation).
///
/// Can ONLY synchronize state via [`PresentationWorld::sync_from_sim`], which takes `&SimWorldView<'_>`.
#[derive(Clone, Debug)]
pub struct PresentationWorld {
    last_synced_tick: Option<Tick>,
    camera_origin: WorldPos,
    render_transforms: BTreeMap<u32, (u32, PresentationTransform)>,
}

impl Default for PresentationWorld {
    fn default() -> Self {
        Self::new(WorldPos::ZERO)
    }
}

impl PresentationWorld {
    /// Creates a [`PresentationWorld`] anchored around `camera_origin`.
    pub fn new(camera_origin: WorldPos) -> Self {
        Self {
            last_synced_tick: None,
            camera_origin,
            render_transforms: BTreeMap::new(),
        }
    }

    /// Updates the presentation camera origin and re-projects cached render transforms in `i128`.
    pub fn set_camera_origin(&mut self, new_origin: WorldPos) {
        self.camera_origin = new_origin;
        for (_, transform) in self.render_transforms.values_mut() {
            transform.camera_relative_meters =
                transform.world_pos.camera_relative_meters_f32(new_origin);
        }
    }

    /// Last [`Tick`] synchronized from [`SimWorldView`].
    #[inline]
    pub const fn last_synced_tick(&self) -> Option<Tick> {
        self.last_synced_tick
    }

    /// Looks up the camera-relative [`PresentationTransform`] for `entity` (verifying generation).
    #[inline]
    pub fn get_render_transform(&self, entity: EntityId) -> Option<&PresentationTransform> {
        let (gen, tf) = self.render_transforms.get(&entity.index)?;
        (*gen == entity.generation).then_some(tf)
    }

    /// Number of active renderable transform proxies.
    #[inline]
    pub fn proxy_count(&self) -> usize {
        self.render_transforms.len()
    }

    /// Incremental one-way synchronization from [`SimWorldView`].
    ///
    /// Type-system firewall: accepts `&SimWorldView<'_>` (immutable read-only view), making
    /// reverse writes into [`SimWorld`] impossible by construction.
    pub fn sync_from_sim(&mut self, sim: &SimWorldView<'_>) -> SyncReport {
        let mut removed_entities = 0usize;
        for &dead in sim.despawned_entities() {
            if let Some(&(cached_gen, _)) = self.render_transforms.get(&dead.index) {
                if cached_gen == dead.generation {
                    self.render_transforms.remove(&dead.index);
                    removed_entities += 1;
                }
            }
        }

        let mut updated_transforms = 0usize;
        if let Some(dirty) = sim.dirty_bitset::<SimTransform>() {
            for slot in dirty.iter_dirty_indices() {
                if let Some(entity) = sim.entity_at_slot(slot) {
                    if let Some(sim_tf) = sim.get_component::<SimTransform>(entity) {
                        let pres_tf = PresentationTransform {
                            camera_relative_meters: sim_tf
                                .position
                                .camera_relative_meters_f32(self.camera_origin),
                            world_pos: sim_tf.position,
                            yaw_radians: (sim_tf.yaw_micro_rad as f32) * 1e-6_f32,
                        };
                        self.render_transforms
                            .insert(entity.index, (entity.generation, pres_tf));
                        updated_transforms += 1;
                    } else {
                        self.render_transforms.remove(&slot);
                    }
                } else if self.render_transforms.remove(&slot).is_some() {
                    removed_entities += 1;
                }
            }
        }

        let synced_tick = sim.tick();
        self.last_synced_tick = Some(synced_tick);
        SyncReport {
            synced_tick,
            updated_transforms,
            removed_entities,
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// L0 Kani Proof (<2.5s): Generational handle recycling never aliases a stale EntityId.
    #[kani::proof]
    fn prove_generational_handle_never_aliases_after_despawn() {
        let mut sim = SimWorld::new();
        let e1 = sim.spawn();
        assert!(sim.is_alive(e1));
        assert!(sim.despawn(e1));
        assert!(!sim.is_alive(e1));

        let e2 = sim.spawn();
        assert_eq!(e1.index, e2.index);
        assert_ne!(e1.generation, e2.generation);
        assert!(!sim.is_alive(e1));
        assert!(sim.is_alive(e2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
    struct HealthPod {
        hp: i32,
        armor: i32,
    }

    impl PodComponent for HealthPod {
        const NAME: &'static str = "test::HealthPod";
    }

    #[test]
    fn generational_handle_recycling_rejects_stale_access() {
        let mut sim = SimWorld::new();
        let e1 = sim.spawn();
        let e2 = sim.spawn();
        assert_eq!(e1, EntityId::new(0, 1));
        assert_eq!(e2, EntityId::new(1, 1));

        sim.insert_component(e1, HealthPod { hp: 100, armor: 50 })
            .expect("insert on alive e1");
        assert!(sim.despawn(e1));
        assert!(!sim.is_alive(e1));
        assert_eq!(sim.get_component::<HealthPod>(e1), None);
        assert_eq!(
            sim.insert_component(e1, HealthPod { hp: 10, armor: 0 }),
            Err(EcsError::StaleEntity(0, 1))
        );

        // Respawn reuses slot 0 with generation 2; old component bytes must not leak!
        let e3 = sim.spawn();
        assert_eq!(e3, EntityId::new(0, 2));
        assert_eq!(sim.get_component::<HealthPod>(e3), None);
        assert!(!sim.is_alive(e1));
    }

    #[test]
    fn dirty_bitset_and_one_way_presentation_firewall_sync() {
        let camera = WorldPos::from_meters_i64(1_000, 10, -2_000).expect("camera pos");
        let mut sim = SimWorld::new();
        let mut presentation = PresentationWorld::new(camera);

        let guard = sim.spawn();
        let patrol = sim.spawn();
        sim.insert_component(
            guard,
            SimTransform {
                position: WorldPos::from_meters_i64(1_005, 10, -2_012).expect("guard pos"),
                yaw_micro_rad: 1_570_796,
                pitch_micro_rad: 0,
            },
        )
        .expect("insert guard transform");
        sim.insert_component(
            patrol,
            SimTransform {
                position: WorldPos::from_meters_i64(990, 12, -2_000).expect("patrol pos"),
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .expect("insert patrol transform");
        sim.advance_tick().expect("tick 1");

        // Sync #1: both dirty slots pushed via read-only SimWorldView
        {
            let view = sim.view();
            assert_eq!(
                view.dirty_bitset::<SimTransform>()
                    .map(DirtyBitset::dirty_count),
                Some(2)
            );
            let report = presentation.sync_from_sim(&view);
            assert_eq!(
                report,
                SyncReport {
                    synced_tick: Tick(1),
                    updated_transforms: 2,
                    removed_entities: 0,
                }
            );
        }
        sim.clear_dirty_tracking();

        let guard_render = presentation
            .get_render_transform(guard)
            .expect("guard render proxy");
        assert_eq!(
            guard_render.camera_relative_meters,
            Vec3::new(5.0, 0.0, -12.0)
        );

        // Sync #2: mutate ONLY patrol; DirtyBitset must touch 1 slot, not 2!
        sim.insert_component(
            patrol,
            SimTransform {
                position: WorldPos::from_meters_i64(995, 12, -2_004).expect("patrol moved"),
                yaw_micro_rad: 0,
                pitch_micro_rad: 0,
            },
        )
        .expect("move patrol");
        sim.advance_tick().expect("tick 2");

        {
            let view = sim.view();
            let report = presentation.sync_from_sim(&view);
            assert_eq!(report.synced_tick, Tick(2));
            assert_eq!(report.updated_transforms, 1);
            assert_eq!(report.removed_entities, 0);
        }
        sim.clear_dirty_tracking();

        // Sync #3: despawn guard -> removed from PresentationWorld, stale handle returns None
        assert!(sim.despawn(guard));
        sim.advance_tick().expect("tick 3");
        {
            let view = sim.view();
            let report = presentation.sync_from_sim(&view);
            assert_eq!(report.removed_entities, 1);
            assert_eq!(presentation.proxy_count(), 1);
            assert!(presentation.get_render_transform(guard).is_none());
        }
    }

    #[test]
    fn blake3_state_hash_is_deterministic_across_replays() {
        let build_world = || {
            let mut w = SimWorld::new();
            let a = w.spawn();
            let b = w.spawn();
            w.insert_component(a, HealthPod { hp: 80, armor: 25 })
                .unwrap();
            w.insert_component(
                b,
                SimTransform {
                    position: WorldPos::from_micrometers(123_456, 0, -987_654),
                    yaw_micro_rad: -314_159,
                    pitch_micro_rad: 0,
                },
            )
            .unwrap();
            w.advance_tick().unwrap();
            w.state_hash_blake3()
        };

        assert_eq!(build_world(), build_world());
    }

    define_pod_component! {
        /// Macro-defined tactical sentry stats component for ABI & descriptor testing.
        struct MacroSentryStats (name = "test::MacroSentryStats", version = 2) {
            hp: i32,
            ammo: u32,
            alert_ticks: u64,
        }
    }

    define_pod_component! {
        struct MacroDefaultNamePod {
            tag: u64,
        }
    }

    #[test]
    fn define_pod_component_macro_enforces_abi_and_field_descriptors() {
        assert_eq!(core::mem::align_of::<MacroSentryStats>(), 8);
        assert_eq!(core::mem::size_of::<MacroSentryStats>(), 16);
        assert_eq!(MacroSentryStats::NAME, "test::MacroSentryStats");
        assert_eq!(MacroSentryStats::SCHEMA_VERSION, 2);
        assert_eq!(
            MacroSentryStats::FIELD_DESCRIPTORS,
            &[("hp", 0, 4), ("ammo", 4, 4), ("alert_ticks", 8, 8)]
        );
        assert_eq!(
            <MacroSentryStats as PodComponent>::FIELD_DESCRIPTORS,
            MacroSentryStats::FIELD_DESCRIPTORS
        );

        let stats = MacroSentryStats {
            hp: 100,
            ammo: 12,
            alert_ticks: 42,
        };
        assert_eq!(bytemuck::bytes_of(&stats).len(), 16);
        assert_eq!(MacroSentryStats::default(), MacroSentryStats::zeroed());

        let mut sim = SimWorld::new();
        let e = sim.spawn();
        sim.insert_component(e, stats)
            .expect("insert macro pod component");
        assert_eq!(sim.get_component::<MacroSentryStats>(e), Some(stats));

        // Verify concise form without explicit (name = ...) works too.
        assert_eq!(core::mem::align_of::<MacroDefaultNamePod>(), 8);
        assert_eq!(MacroDefaultNamePod::SCHEMA_VERSION, 1);
        assert!(MacroDefaultNamePod::NAME.ends_with("::MacroDefaultNamePod"));
        assert_eq!(MacroDefaultNamePod::FIELD_DESCRIPTORS, &[("tag", 0, 8)]);
    }
}
