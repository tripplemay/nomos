#![forbid(unsafe_code)]
//! `nomos_wasm_host` — Host-Inverted Linear Memory & Lossless `<0.5s` Hot-Reload Contract.
//!
//! Architectural Laws Enforced:
//! 1. **Host-Inverted Linear SoA**: Shared POD SoA pages reside inside host-managed 32-bit
//!    `wasmtime::Memory` (with Guard Pages); components obey `align <= 8` (`PodComponent`).
//! 2. **Winch + Epoch Interruption**: Development hot-reload defaults to `Winch` baseline JIT
//!    (`<15ms` compile on ARM64) + `Epoch Interruption` (`<2%` overhead, zero Fuel 2x tax).
//! 3. **Columnar Schema Diff**: Automatic column projection preserves state when fields change.

use nomos_ecs::ComponentSchemaId;
use serde::{Deserialize, Serialize};

/// Cartridge execution & compilation strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CartridgeExecutionTier {
    /// Development `<0.5s` hot-reload via Wasmtime 35+ Winch baseline compiler + Epoch tripwire.
    WasmWinchHotReload,
    /// Headless CI / fuzz verification via Wasmtime Cranelift optimizing JIT.
    WasmCraneliftOptimized,
    /// Release shipping builds: zero-overhead native static linking.
    NativeStaticLinked,
}

/// Epoch-based infinite-loop tripwire budget (`<= 16ms` per simulation step).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochInterruptionPolicy {
    pub epoch_tick_interval_ms: u32,
    pub max_epochs_per_sim_tick: u32,
}

impl Default for EpochInterruptionPolicy {
    fn default() -> Self {
        Self {
            epoch_tick_interval_ms: 4,
            max_epochs_per_sim_tick: 4, // 16ms hard cutoff
        }
    }
}

/// Field layout record used by Day 6 Columnar Schema Diff hot-reload migration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PodFieldDescriptor {
    pub field_name: String,
    pub offset_bytes: u32,
    pub size_bytes: u32,
}

/// Schema manifest for lossless hot-reload migration of a [`nomos_ecs::PodComponent`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentSchemaManifest {
    pub schema_id: ComponentSchemaId,
    pub component_name: String,
    pub total_size_bytes: u32,
    pub align_bytes: u32,
    pub fields: Vec<PodFieldDescriptor>,
}
