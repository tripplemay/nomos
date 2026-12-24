#![forbid(unsafe_code)]
//! `nomos_wasm_host` — Host-Inverted Linear Memory & Lossless `<0.5s` Hot-Reload Host.
//!
//! Architectural Laws Enforced:
//! 1. **Host-Inverted Linear SoA**: Shared POD SoA pages reside inside host-managed 32-bit
//!    `wasmtime::Memory` (with Guard Pages); components obey `align <= 8` (`PodComponent`).
//! 2. **Winch + Epoch Interruption**: Development hot-reload defaults to `Winch` baseline JIT
//!    (`<15ms` compile on ARM64) + `Epoch Interruption` (`<=16ms` circuit breaker, zero Fuel tax).
//! 3. **Columnar Schema Diff**: Automatic column projection preserves state when fields change.
//! 4. **Cross-Platform Parity Harness**: Executes `wasm_parity_guest.wasm` with zero imports to
//!    verify bit-exact Native vs `wasm32-unknown-unknown` BLAKE3 state digests.

pub mod arena;
pub mod hot_reload;
pub mod migration;

use nomos_core::WorldPos;
use nomos_ecs::ComponentSchemaId;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wasmtime::{Config, Engine, Instance, Module, Store, Strategy};

pub use arena::{
    InvertedSoaArena, SoaColumnLayout, HOST_MEMORY_MODULE, HOST_MEMORY_NAME,
    SOA_ARENA_BASE_OFFSET, SOA_COLUMN_ALIGN, WASM_PAGE_BYTES,
};
pub use hot_reload::{HotReloadCartridgeHost, HotReloadReport, TickExecutionReport};
pub use migration::{
    migrate_soa_column, plan_schema_migration, FieldCopyOp, SchemaMigrationPlan,
};

/// Cartridge execution & compilation strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CartridgeExecutionTier {
    /// Development `<0.5s` hot-reload via Wasmtime Winch baseline compiler + Epoch tripwire.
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

/// Errors produced by Wasmtime guest compilation, schema migration, or execution.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WasmHostError {
    #[error("NativeStaticLinked tier does not execute a WASM bytecode module")]
    UnsupportedNativeTier,
    #[error("Wasmtime engine/execution error: {0}")]
    Runtime(String),
    #[error("parity guest returned invalid digest byte {value} for digest {which}[{index}]")]
    InvalidDigestByte { which: u32, index: u32, value: u32 },
    #[error("parity guest failed (returned 0 ticks)")]
    GuestExecutionFailed,
    #[error(
        "incompatible field size for '{component}.{field_name}': old={old_size_bytes}B, new={new_size_bytes}B"
    )]
    IncompatibleFieldSize {
        component: String,
        field_name: String,
        old_size_bytes: u32,
        new_size_bytes: u32,
    },
    #[error("invalid component schema manifest: {0}")]
    InvalidSchemaManifest(String),
    #[error("SoA column '{0}' is already registered in InvertedSoaArena")]
    ColumnAlreadyRegistered(String),
    #[error("SoA column '{0}' is not registered in InvertedSoaArena")]
    ColumnNotFound(String),
    #[error("schema ID mismatch for '{component}': expected {expected:?}, actual {actual:?}")]
    SchemaMismatch {
        component: String,
        expected: ComponentSchemaId,
        actual: ComponentSchemaId,
    },
    #[error("slot {slot} out of bounds for '{component}' (capacity {capacity})")]
    SlotOutOfBounds {
        component: String,
        slot: u32,
        capacity: u32,
    },
    #[error(
        "column buffer too small for '{component}': required {required_bytes}B, actual {actual_bytes}B"
    )]
    ColumnBufferTooSmall {
        component: String,
        required_bytes: usize,
        actual_bytes: usize,
    },
    #[error("InvertedSoaArena capacity exceeded: required {required_bytes}B > max {max_bytes}B")]
    ArenaCapacityExceeded {
        required_bytes: usize,
        max_bytes: usize,
    },
    #[error("snapshot size {snapshot_bytes}B exceeds arena maximum {max_bytes}B")]
    SnapshotSizeExceeded {
        snapshot_bytes: usize,
        max_bytes: usize,
    },
    #[error("guest tick exceeded epoch deadline and was cleanly rolled back in {elapsed_ms}ms")]
    EpochTimeoutRecovered { elapsed_ms: u64 },
    #[error("guest tick trapped ('{reason}') and was cleanly rolled back in {elapsed_ms}ms")]
    GuestTrapRecovered { reason: String, elapsed_ms: u64 },
}

/// Decoded output of running `nomos_parity_run` inside Wasmtime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmParityExecution {
    pub ticks_simulated: u64,
    pub sim_world_blake3: [u8; 32],
    pub physics_world_blake3: [u8; 32],
    pub combined_trajectory_blake3: [u8; 32],
    pub capsule_final_pos: WorldPos,
    pub crate_final_pos: WorldPos,
    pub raycast_hits_total: u32,
}

/// Safe Wasmtime runner executing zero-import Nomos parity guest modules.
pub struct WasmParityRunner;

impl WasmParityRunner {
    /// Builds a Wasmtime [`Config`] with `epoch_interruption(true)` and requested compiler tier.
    pub fn build_config(tier: CartridgeExecutionTier) -> Result<Config, WasmHostError> {
        let mut config = Config::new();
        config.epoch_interruption(true);
        match tier {
            CartridgeExecutionTier::WasmWinchHotReload => {
                config.strategy(Strategy::Winch);
            }
            CartridgeExecutionTier::WasmCraneliftOptimized => {
                config.strategy(Strategy::Cranelift);
            }
            CartridgeExecutionTier::NativeStaticLinked => {
                return Err(WasmHostError::UnsupportedNativeTier);
            }
        }
        Ok(config)
    }

    /// Instantiates `wasm_bytes` with zero imports, invokes `nomos_parity_run(seed_offset_m)`,
    /// and extracts all three 32-byte BLAKE3 digests, final positions, and raycast hit counts.
    pub fn run_wasm_bytes(
        wasm_bytes: &[u8],
        tier: CartridgeExecutionTier,
        seed_offset_m: i32,
    ) -> Result<WasmParityExecution, WasmHostError> {
        let config = Self::build_config(tier)?;
        let engine = Engine::new(&config).map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let module =
            Module::new(&engine, wasm_bytes).map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let mut store = Store::new(&engine, ());
        store.set_epoch_deadline(1_000);

        let instance = Instance::new(&mut store, &module, &[])
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        let run_fn = instance
            .get_typed_func::<i32, u32>(&mut store, "nomos_parity_run")
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let byte_fn = instance
            .get_typed_func::<(u32, u32), u32>(&mut store, "nomos_parity_digest_byte")
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let pos_fn = instance
            .get_typed_func::<(u32, u32), i64>(&mut store, "nomos_parity_pos_um")
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let hits_fn = instance
            .get_typed_func::<(), u32>(&mut store, "nomos_parity_raycast_hits")
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        let ticks = run_fn
            .call(&mut store, seed_offset_m)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        if ticks == 0 {
            return Err(WasmHostError::GuestExecutionFailed);
        }

        let read_digest = |store: &mut Store<()>, which: u32| -> Result<[u8; 32], WasmHostError> {
            let mut out = [0u8; 32];
            for (idx, slot) in out.iter_mut().enumerate() {
                let value = byte_fn
                    .call(&mut *store, (which, idx as u32))
                    .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
                if value > 255 {
                    return Err(WasmHostError::InvalidDigestByte {
                        which,
                        index: idx as u32,
                        value,
                    });
                }
                *slot = value as u8;
            }
            Ok(out)
        };

        let read_pos = |store: &mut Store<()>, which: u32| -> Result<WorldPos, WasmHostError> {
            let x = pos_fn
                .call(&mut *store, (which, 0))
                .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
            let y = pos_fn
                .call(&mut *store, (which, 1))
                .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
            let z = pos_fn
                .call(&mut *store, (which, 2))
                .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
            Ok(WorldPos::from_micrometers(x, y, z))
        };

        let sim_world_blake3 = read_digest(&mut store, 0)?;
        let physics_world_blake3 = read_digest(&mut store, 1)?;
        let combined_trajectory_blake3 = read_digest(&mut store, 2)?;
        let capsule_final_pos = read_pos(&mut store, 0)?;
        let crate_final_pos = read_pos(&mut store, 1)?;
        let raycast_hits_total = hits_fn
            .call(&mut store, ())
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        Ok(WasmParityExecution {
            ticks_simulated: u64::from(ticks),
            sim_world_blake3,
            physics_world_blake3,
            combined_trajectory_blake3,
            capsule_final_pos,
            crate_final_pos,
            raycast_hits_total,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nomos_core::Tick;
    use nomos_ecs::define_pod_component;

    /// Hand-encoded minimal WebAssembly binary exporting `add(i32, i32) -> i32`.
    const TINY_ADD_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, // magic "\0asm"
        0x01, 0x00, 0x00, 0x00, // version 1
        // Type section (id=1, size=7): 1 func type (i32, i32) -> i32
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
        // Function section (id=3, size=2): 1 func of type 0
        0x03, 0x02, 0x01, 0x00,
        // Export section (id=7, size=7): export "add" = func 0
        0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00,
        // Code section (id=10, size=9): local.get 0; local.get 1; i32.add; end
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
    ];

    define_pod_component! {
        /// V1 tactical unit state (`16` bytes, `align(8)`).
        struct UnitStateV1 (name = "tactical::UnitState", version = 1) {
            hp: i32,
            ammo: u32,
            alert_level: u32,
            stamina: i32,
        }
    }

    define_pod_component! {
        /// V2 tactical unit state (`24` bytes, `align(8)`):
        /// - Reordered: `ammo` (4 -> 0), `hp` (0 -> 16), `alert_level` (8 -> 20)
        /// - Added (zero-init): `morale` (@4), `xp` (@8)
        /// - Removed (dropped): `stamina` (@12)
        struct UnitStateV2 (name = "tactical::UnitState", version = 2) {
            ammo: u32,
            morale: u32,
            xp: u64,
            hp: i32,
            alert_level: u32,
        }
    }

    define_pod_component! {
        /// Incompatible schema evolution: `hp` widens from `i32` (4B) to `i64` (8B).
        struct UnitStateBadHpSize (name = "tactical::UnitState", version = 3) {
            hp: i64,
            ammo: u32,
            alert_level: u32,
        }
    }

    define_pod_component! {
        /// Unrelated companion column proving multi-column compaction preserves untouched data.
        struct SquadBanner (name = "tactical::SquadBanner", version = 1) {
            squad_id: u32,
            flags: u32,
        }
    }

    // ---- Minimal WebAssembly 1.0 binary encoder for self-contained guest test modules ----

    fn push_uleb128(out: &mut Vec<u8>, mut val: u32) {
        loop {
            let mut byte = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if val == 0 {
                break;
            }
        }
    }

    fn push_sleb128_i32(out: &mut Vec<u8>, mut val: i32) {
        loop {
            let mut byte = (val & 0x7f) as u8;
            val >>= 7;
            let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            out.push(byte);
            if done {
                break;
            }
        }
    }

    fn push_sleb128_i64(out: &mut Vec<u8>, mut val: i64) {
        loop {
            let mut byte = (val & 0x7f) as u8;
            val >>= 7;
            let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            out.push(byte);
            if done {
                break;
            }
        }
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        push_uleb128(out, s.len() as u32);
        out.extend_from_slice(s.as_bytes());
    }

    fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
        wasm.push(id);
        push_uleb128(wasm, payload.len() as u32);
        wasm.extend_from_slice(payload);
    }

    struct GuestFuncSpec<'a> {
        name: &'a str,
        locals: Vec<(u32, u8)>,
        body: Vec<u8>,
    }

    /// Assembles a valid WASM 1.0 binary importing `"nomos_host" "soa_memory"` (min 1 page)
    /// and exporting functions of type `(i32, i32, i64) -> i32`.
    fn build_soa_guest_module(funcs: &[GuestFuncSpec<'_>]) -> Vec<u8> {
        let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

        // Type section (1): type 0 = (i32, i32, i64) -> i32
        let type_sec = vec![
            0x01, // 1 type
            0x60, // func
            0x03, 0x7f, 0x7f, 0x7e, // params: i32, i32, i64
            0x01, 0x7f, // result: i32
        ];
        push_section(&mut wasm, 1, &type_sec);

        // Import section (2): import memory "nomos_host" "soa_memory" (limits: min=1, no max)
        let mut import_sec = Vec::new();
        push_uleb128(&mut import_sec, 1);
        push_str(&mut import_sec, HOST_MEMORY_MODULE);
        push_str(&mut import_sec, HOST_MEMORY_NAME);
        import_sec.push(0x02); // import kind: memory
        import_sec.push(0x00); // limits flags: min only
        push_uleb128(&mut import_sec, 1); // min 1 page
        push_section(&mut wasm, 2, &import_sec);

        // Function section (3): all functions use type 0
        let mut func_sec = Vec::new();
        push_uleb128(&mut func_sec, funcs.len() as u32);
        for _ in funcs {
            push_uleb128(&mut func_sec, 0);
        }
        push_section(&mut wasm, 3, &func_sec);

        // Export section (7)
        let mut export_sec = Vec::new();
        push_uleb128(&mut export_sec, funcs.len() as u32);
        for (idx, func) in funcs.iter().enumerate() {
            push_str(&mut export_sec, func.name);
            export_sec.push(0x00); // func export
            push_uleb128(&mut export_sec, idx as u32);
        }
        push_section(&mut wasm, 7, &export_sec);

        // Code section (10)
        let mut code_sec = Vec::new();
        push_uleb128(&mut code_sec, funcs.len() as u32);
        for func in funcs {
            let mut func_body = Vec::new();
            push_uleb128(&mut func_body, func.locals.len() as u32);
            for &(count, valtype) in &func.locals {
                push_uleb128(&mut func_body, count);
                func_body.push(valtype);
            }
            func_body.extend_from_slice(&func.body);
            func_body.push(0x0b); // end function

            push_uleb128(&mut code_sec, func_body.len() as u32);
            code_sec.extend_from_slice(&func_body);
        }
        push_section(&mut wasm, 10, &code_sec);

        wasm
    }

    /// Emits `mem[ptr + offset] = mem[ptr + offset] + delta` (`i32`, align=2).
    fn emit_i32_add_field(code: &mut Vec<u8>, ptr_local: u32, offset: u32, delta: i32) {
        code.push(0x20); // local.get ptr
        push_uleb128(code, ptr_local);
        code.push(0x20); // local.get ptr
        push_uleb128(code, ptr_local);
        code.push(0x28); // i32.load
        push_uleb128(code, 2); // align=4 (2^2)
        push_uleb128(code, offset);
        code.push(0x41); // i32.const delta
        push_sleb128_i32(code, delta);
        code.push(0x6a); // i32.add
        code.push(0x36); // i32.store
        push_uleb128(code, 2);
        push_uleb128(code, offset);
    }

    /// Emits `mem[ptr + offset] = mem[ptr + offset] + (tick as i32)` (`i32`, align=2).
    fn emit_i32_add_tick_field(code: &mut Vec<u8>, ptr_local: u32, tick_local: u32, offset: u32) {
        code.push(0x20);
        push_uleb128(code, ptr_local);
        code.push(0x20);
        push_uleb128(code, ptr_local);
        code.push(0x28); // i32.load
        push_uleb128(code, 2);
        push_uleb128(code, offset);
        code.push(0x20); // local.get tick (i64)
        push_uleb128(code, tick_local);
        code.push(0xa7); // i32.wrap_i64
        code.push(0x6a); // i32.add
        code.push(0x36); // i32.store
        push_uleb128(code, 2);
        push_uleb128(code, offset);
    }

    /// Emits `mem[ptr + offset] = mem[ptr + offset] + delta` (`i64`, align=3).
    fn emit_i64_add_field(code: &mut Vec<u8>, ptr_local: u32, offset: u32, delta: i64) {
        code.push(0x20);
        push_uleb128(code, ptr_local);
        code.push(0x20);
        push_uleb128(code, ptr_local);
        code.push(0x29); // i64.load
        push_uleb128(code, 3); // align=8 (2^3)
        push_uleb128(code, offset);
        code.push(0x42); // i64.const delta
        push_sleb128_i64(code, delta);
        code.push(0x7c); // i64.add
        code.push(0x37); // i64.store
        push_uleb128(code, 3);
        push_uleb128(code, offset);
    }

    /// Guest V1 binary: mutates `UnitStateV1` (`stride=16`) in-place inside `"nomos_host" "soa_memory"`.
    /// Per slot: `hp += 10`, `ammo -= 1`, `alert_level += tick`, `stamina -= 5`.
    fn build_guest_v1_wasm() -> Vec<u8> {
        // Params: 0 = base_offset (i32), 1 = count (i32), 2 = tick (i64)
        // Locals: 3 = i (i32), 4 = ptr (i32)
        let mut body = Vec::new();
        // block $break
        body.extend_from_slice(&[0x02, 0x40]);
        // loop $cont
        body.extend_from_slice(&[0x03, 0x40]);
        // if i >= count -> br $break (depth 1)
        body.extend_from_slice(&[0x20, 0x03, 0x20, 0x01, 0x4f, 0x0d, 0x01]);
        // ptr = base_offset + i * 16
        body.extend_from_slice(&[0x20, 0x00, 0x20, 0x03, 0x41, 0x10, 0x6c, 0x6a, 0x21, 0x04]);
        emit_i32_add_field(&mut body, 4, 0, 10); // hp += 10
        emit_i32_add_field(&mut body, 4, 4, -1); // ammo -= 1
        emit_i32_add_tick_field(&mut body, 4, 2, 8); // alert_level += tick
        emit_i32_add_field(&mut body, 4, 12, -5); // stamina -= 5
        // i = i + 1
        body.extend_from_slice(&[0x20, 0x03, 0x41, 0x01, 0x6a, 0x21, 0x03]);
        // br $cont (depth 0)
        body.extend_from_slice(&[0x0c, 0x00]);
        // end loop, end block
        body.extend_from_slice(&[0x0b, 0x0b]);
        // return count
        body.extend_from_slice(&[0x20, 0x01]);

        build_soa_guest_module(&[GuestFuncSpec {
            name: "nomos_tick",
            locals: vec![(2, 0x7f)],
            body,
        }])
    }

    /// Guest V2 binary:
    /// - `"nomos_tick"`: mutates migrated `UnitStateV2` (`stride=24`) in-place:
    ///   `ammo -= 1` (@0), `morale += 7` (@4), `xp += 100` (@8), `hp += 1` (@16), `alert_level += tick` (@20).
    /// - `"nomos_hang"`: intentionally corrupts slot 0's `ammo` and `hp` inside `soa_memory`, then
    ///   enters an infinite loop to prove `Epoch Interruption` trips cleanly AND restores the pre-tick snapshot!
    fn build_guest_v2_wasm() -> Vec<u8> {
        // Function 0: nomos_tick
        let mut tick_body = Vec::new();
        tick_body.extend_from_slice(&[0x02, 0x40]); // block
        tick_body.extend_from_slice(&[0x03, 0x40]); // loop
        tick_body.extend_from_slice(&[0x20, 0x03, 0x20, 0x01, 0x4f, 0x0d, 0x01]); // i >= count => br 1
        // ptr = base_offset + i * 24
        tick_body.extend_from_slice(&[0x20, 0x00, 0x20, 0x03, 0x41, 0x18, 0x6c, 0x6a, 0x21, 0x04]);
        emit_i32_add_field(&mut tick_body, 4, 0, -1); // ammo (@0) -= 1
        emit_i32_add_field(&mut tick_body, 4, 4, 7); // morale (@4) += 7
        emit_i64_add_field(&mut tick_body, 4, 8, 100); // xp (@8) += 100
        emit_i32_add_field(&mut tick_body, 4, 16, 1); // hp (@16) += 1
        emit_i32_add_tick_field(&mut tick_body, 4, 2, 20); // alert_level (@20) += tick
        tick_body.extend_from_slice(&[0x20, 0x03, 0x41, 0x01, 0x6a, 0x21, 0x03]); // i += 1
        tick_body.extend_from_slice(&[0x0c, 0x00]); // br loop
        tick_body.extend_from_slice(&[0x0b, 0x0b]); // end loop, end block
        tick_body.extend_from_slice(&[0x20, 0x01]); // return count

        // Function 1: nomos_hang — corrupts slot 0 first, then infinite loops forever
        let mut hang_body = Vec::new();
        // mem[base_offset + 0] = 0x7FFF_FFFF (corrupt ammo)
        hang_body.push(0x20);
        push_uleb128(&mut hang_body, 0);
        hang_body.push(0x41);
        push_sleb128_i32(&mut hang_body, i32::MAX);
        hang_body.push(0x36);
        push_uleb128(&mut hang_body, 2);
        push_uleb128(&mut hang_body, 0);
        // mem[base_offset + 16] = -999999 (corrupt hp)
        hang_body.push(0x20);
        push_uleb128(&mut hang_body, 0);
        hang_body.push(0x41);
        push_sleb128_i32(&mut hang_body, -999_999);
        hang_body.push(0x36);
        push_uleb128(&mut hang_body, 2);
        push_uleb128(&mut hang_body, 16);
        // loop { br 0 }
        hang_body.extend_from_slice(&[0x03, 0x40, 0x0c, 0x00, 0x0b]);
        // unreachable return value (keeps WASM validator happy)
        hang_body.extend_from_slice(&[0x41, 0x00]);

        // Function 2: nomos_trap — corrupts slot 0 then hits `unreachable` trap
        let mut trap_body = Vec::new();
        trap_body.push(0x20);
        push_uleb128(&mut trap_body, 0);
        trap_body.push(0x41);
        push_sleb128_i32(&mut trap_body, 0x1234_5678);
        trap_body.push(0x36);
        push_uleb128(&mut trap_body, 2);
        push_uleb128(&mut trap_body, 0);
        trap_body.push(0x00); // unreachable

        build_soa_guest_module(&[
            GuestFuncSpec {
                name: "nomos_tick",
                locals: vec![(2, 0x7f)],
                body: tick_body,
            },
            GuestFuncSpec {
                name: "nomos_hang",
                locals: vec![],
                body: hang_body,
            },
            GuestFuncSpec {
                name: "nomos_trap",
                locals: vec![],
                body: trap_body,
            },
        ])
    }

    #[test]
    fn wasmtime_cranelift_and_winch_configs_execute_tiny_module() {
        for tier in [
            CartridgeExecutionTier::WasmCraneliftOptimized,
            CartridgeExecutionTier::WasmWinchHotReload,
        ] {
            let config = WasmParityRunner::build_config(tier).expect("build config");
            let engine = Engine::new(&config).expect("create engine");
            let module = Module::new(&engine, TINY_ADD_WASM).expect("compile tiny wasm");
            let mut store = Store::new(&engine, ());
            store.set_epoch_deadline(10);
            let instance = Instance::new(&mut store, &module, &[]).expect("instantiate");
            let add = instance
                .get_typed_func::<(i32, i32), i32>(&mut store, "add")
                .expect("lookup add");
            assert_eq!(add.call(&mut store, (19, 23)).expect("call add"), 42);
        }
        assert_eq!(
            WasmParityRunner::build_config(CartridgeExecutionTier::NativeStaticLinked).err(),
            Some(WasmHostError::UnsupportedNativeTier)
        );
    }

    #[test]
    fn schema_diff_migrator_handles_reorder_add_remove_and_rejects_size_change() {
        let old_manifest =
            ComponentSchemaManifest::from_descriptors::<UnitStateV1>(UnitStateV1::FIELD_DESCRIPTORS);
        let new_manifest =
            ComponentSchemaManifest::from_descriptors::<UnitStateV2>(UnitStateV2::FIELD_DESCRIPTORS);
        let bad_manifest = ComponentSchemaManifest::from_descriptors::<UnitStateBadHpSize>(
            UnitStateBadHpSize::FIELD_DESCRIPTORS,
        );

        let plan = plan_schema_migration(&old_manifest, &new_manifest)
            .expect("v1 -> v2 migration plan");
        assert!(!plan.is_identity());
        assert_eq!(plan.old_stride_bytes, 16);
        assert_eq!(plan.new_stride_bytes, 24);
        assert_eq!(plan.copy_ops.len(), 3);
        assert_eq!(plan.added_fields.len(), 2);
        assert_eq!(plan.removed_fields.len(), 1);
        assert_eq!(plan.removed_fields[0].field_name, "stamina");

        let v1_records = [
            UnitStateV1 {
                hp: 95,
                ammo: 18,
                alert_level: 3,
                stamina: 80,
            },
            UnitStateV1 {
                hp: 40,
                ammo: 2,
                alert_level: 9,
                stamina: 15,
            },
        ];
        let migrated_bytes =
            migrate_soa_column(bytemuck::cast_slice(&v1_records), 2, &plan).expect("migrate");
        let v2_records: &[UnitStateV2] = bytemuck::cast_slice(&migrated_bytes);

        assert_eq!(
            v2_records[0],
            UnitStateV2 {
                ammo: 18,
                morale: 0,
                xp: 0,
                hp: 95,
                alert_level: 3,
            }
        );
        assert_eq!(
            v2_records[1],
            UnitStateV2 {
                ammo: 2,
                morale: 0,
                xp: 0,
                hp: 40,
                alert_level: 9,
            }
        );

        // Same-name incompatible-size change MUST be rejected with IncompatibleFieldSize.
        let err = plan_schema_migration(&old_manifest, &bad_manifest)
            .expect_err("hp i32 -> i64 must fail");
        assert_eq!(
            err,
            WasmHostError::IncompatibleFieldSize {
                component: "tactical::UnitState".to_owned(),
                field_name: "hp".to_owned(),
                old_size_bytes: 4,
                new_size_bytes: 8,
            }
        );
    }

    #[test]
    fn inverted_soa_arena_zero_copy_digest_and_snapshot_restore() {
        let config = WasmParityRunner::build_config(CartridgeExecutionTier::WasmWinchHotReload)
            .expect("winch config");
        let engine = Engine::new(&config).expect("engine");
        let mut store = Store::new(&engine, ());

        let mut arena = InvertedSoaArena::new(&mut store, 1, 4).expect("create arena");
        let layout = arena
            .register_column::<(), UnitStateV1>(&mut store, 8, UnitStateV1::FIELD_DESCRIPTORS)
            .expect("register v1 column");
        assert_eq!(layout.base_offset, SOA_ARENA_BASE_OFFSET);
        assert_eq!(layout.base_offset % SOA_COLUMN_ALIGN, 0);

        let initial = UnitStateV1 {
            hp: 100,
            ammo: 24,
            alert_level: 1,
            stamina: 50,
        };
        arena
            .write_slot(&mut store, 2, &initial)
            .expect("write slot 2");
        assert_eq!(
            arena
                .read_slot::<(), UnitStateV1>(&store, 2)
                .expect("read slot 2"),
            initial
        );

        // Zero-copy slice points directly into wasmtime::Memory linear bytes.
        let slice_ptr = arena
            .column_slice::<(), UnitStateV1>(&store)
            .expect("zero-copy slice")
            .as_ptr() as usize;
        let mem_base_ptr = arena.memory().data(&store).as_ptr() as usize;
        assert_eq!(slice_ptr - mem_base_ptr, layout.base_offset as usize);

        let snap = arena.snapshot_bytes(&store);
        let pre_digest = arena.blake3_digest(&store);

        arena
            .write_slot(
                &mut store,
                2,
                &UnitStateV1 {
                    hp: -1,
                    ammo: 0,
                    alert_level: 99,
                    stamina: 0,
                },
            )
            .expect("mutate slot 2");
        assert_ne!(arena.blake3_digest(&store), pre_digest);

        arena
            .restore_bytes(&mut store, &snap)
            .expect("restore snapshot");
        assert_eq!(arena.blake3_digest(&store), pre_digest);
        assert_eq!(
            arena
                .read_slot::<(), UnitStateV1>(&store, 2)
                .expect("read restored slot 2"),
            initial
        );
    }

    #[test]
    fn winch_hot_reload_zero_copy_v1_to_v2_migration_and_epoch_circuit_breaker() {
        let v1_wasm = build_guest_v1_wasm();
        let v2_wasm = build_guest_v2_wasm();

        let mut host = HotReloadCartridgeHost::new(
            &v1_wasm,
            1,
            8,
            EpochInterruptionPolicy::default(),
        )
        .expect("init Winch HotReloadCartridgeHost");
        assert_eq!(host.tier(), CartridgeExecutionTier::WasmWinchHotReload);

        let unit_v1_layout = host
            .register_column::<UnitStateV1>(16, UnitStateV1::FIELD_DESCRIPTORS)
            .expect("register UnitStateV1");
        let banner_layout = host
            .register_column::<SquadBanner>(4, SquadBanner::FIELD_DESCRIPTORS)
            .expect("register SquadBanner");
        assert_eq!(unit_v1_layout.base_offset % SOA_COLUMN_ALIGN, 0);
        assert_eq!(banner_layout.base_offset % SOA_COLUMN_ALIGN, 0);

        // Seed 4 tactical units + 2 squad banners directly into host-inverted wasmtime::Memory.
        let initial_units = [
            UnitStateV1 { hp: 100, ammo: 30, alert_level: 0, stamina: 100 },
            UnitStateV1 { hp: 80, ammo: 15, alert_level: 2, stamina: 75 },
            UnitStateV1 { hp: 60, ammo: 8, alert_level: 5, stamina: 40 },
            UnitStateV1 { hp: 120, ammo: 50, alert_level: 1, stamina: 90 },
        ];
        for (i, u) in initial_units.iter().enumerate() {
            host.write_slot(i as u32, u).expect("seed unit");
        }
        host.write_slot(0, &SquadBanner { squad_id: 1122, flags: 0xA5 })
            .expect("seed banner 0");
        host.write_slot(1, &SquadBanner { squad_id: 2026, flags: 0x5A })
            .expect("seed banner 1");

        // (a) Guest v1 mutates POD SoA slots in-place inside host-inverted wasmtime::Memory.
        let tick1 = host
            .step_column_tick::<UnitStateV1>("nomos_tick", 4, Tick(1))
            .expect("guest v1 tick 1");
        assert_eq!(tick1.processed_slots, 4);

        // Verify zero-copy visibility directly via host Memory::data AND typed column_slice!
        let mem_slice = host.memory_data();
        let raw_slot0 = &mem_slice
            [unit_v1_layout.base_offset as usize..unit_v1_layout.base_offset as usize + 16];
        let slot0_from_raw: UnitStateV1 = *bytemuck::from_bytes(raw_slot0);
        assert_eq!(
            slot0_from_raw,
            UnitStateV1 {
                hp: 110,
                ammo: 29,
                alert_level: 1,
                stamina: 95,
            }
        );
        assert_eq!(host.column_slice::<UnitStateV1>().expect("v1 slice")[0], slot0_from_raw);
        assert_eq!(
            host.read_slot::<UnitStateV1>(3).expect("unit 3 after v1"),
            UnitStateV1 {
                hp: 130,
                ammo: 49,
                alert_level: 2,
                stamina: 85,
            }
        );

        // Verify incompatible schema hot-reload is rejected transactionally without losing state!
        let pre_bad_digest = host.arena_blake3_digest();
        let bad_manifest = ComponentSchemaManifest::from_descriptors::<UnitStateBadHpSize>(
            UnitStateBadHpSize::FIELD_DESCRIPTORS,
        );
        let bad_reload = host
            .hot_reload_module(&v2_wasm, &[bad_manifest])
            .expect_err("incompatible hp size must fail hot reload");
        assert_eq!(
            bad_reload,
            WasmHostError::IncompatibleFieldSize {
                component: "tactical::UnitState".to_owned(),
                field_name: "hp".to_owned(),
                old_size_bytes: 4,
                new_size_bytes: 8,
            }
        );
        assert_eq!(host.reload_generation(), 0);
        assert_eq!(host.arena_blake3_digest(), pre_bad_digest);

        // (b) Live hot-reload to Guest v2 with added + removed + reordered fields in <500ms!
        let v2_manifest =
            ComponentSchemaManifest::from_descriptors::<UnitStateV2>(UnitStateV2::FIELD_DESCRIPTORS);
        let reload_report = host
            .hot_reload_module(&v2_wasm, &[v2_manifest])
            .expect("v1 -> v2 lossless hot reload");
        assert_eq!(reload_report.reload_generation, 1);
        assert_eq!(reload_report.migration_plans.len(), 1);
        assert!(
            reload_report.reload_elapsed_ms < 500,
            "hot reload must complete in <500ms, got {}ms",
            reload_report.reload_elapsed_ms
        );

        // Reading as old V1 type must now fail with SchemaMismatch!
        assert!(matches!(
            host.read_slot::<UnitStateV1>(0),
            Err(WasmHostError::SchemaMismatch { .. })
        ));

        // Verify migrated UnitStateV2 slots preserved surviving fields and zero-initialized new fields.
        assert_eq!(
            host.read_slot::<UnitStateV2>(0).expect("migrated unit 0"),
            UnitStateV2 {
                ammo: 29,
                morale: 0,
                xp: 0,
                hp: 110,
                alert_level: 1,
            }
        );
        assert_eq!(
            host.read_slot::<UnitStateV2>(1).expect("migrated unit 1"),
            UnitStateV2 {
                ammo: 14,
                morale: 0,
                xp: 0,
                hp: 90,
                alert_level: 3,
            }
        );
        // Verify untouched companion column survived compaction intact!
        assert_eq!(
            host.read_slot::<SquadBanner>(0).expect("banner 0 intact"),
            SquadBanner { squad_id: 1122, flags: 0xA5 }
        );
        assert_eq!(
            host.read_slot::<SquadBanner>(1).expect("banner 1 intact"),
            SquadBanner { squad_id: 2026, flags: 0x5A }
        );

        // Guest v2 continues mutating the migrated slots cleanly in-place!
        let tick2 = host
            .step_column_tick::<UnitStateV2>("nomos_tick", 4, Tick(2))
            .expect("guest v2 tick 2");
        assert_eq!(tick2.processed_slots, 4);
        let expected_slot0_after_t2 = UnitStateV2 {
            ammo: 28,
            morale: 7,
            xp: 100,
            hp: 111,
            alert_level: 3,
        };
        assert_eq!(
            host.read_slot::<UnitStateV2>(0).expect("unit 0 after v2 tick 2"),
            expected_slot0_after_t2
        );
        let pre_hang_digest = host.arena_blake3_digest();

        // (c) Infinite-loop export corrupts slot 0 then hangs -> Epoch Interruption trips cleanly,
        // rolls back the corrupted pre-tick memory, and returns EpochTimeoutRecovered!
        let hang_err = host
            .step_column_tick::<UnitStateV2>("nomos_hang", 4, Tick(3))
            .expect_err("infinite loop must be tripped by epoch interruption");
        match hang_err {
            WasmHostError::EpochTimeoutRecovered { elapsed_ms } => {
                assert!(
                    elapsed_ms < 80,
                    "epoch circuit breaker should trip near 16ms (bound <80ms), got {elapsed_ms}ms"
                );
            }
            other => panic!("expected EpochTimeoutRecovered, got {other:?}"),
        }

        // Verify exact pre-tick snapshot rollback: neither ammo nor hp was corrupted!
        assert_eq!(host.arena_blake3_digest(), pre_hang_digest);
        assert_eq!(
            host.read_slot::<UnitStateV2>(0).expect("rolled back unit 0"),
            expected_slot0_after_t2
        );

        // Subsequent healthy ticks resume cleanly after recovery!
        let tick4 = host
            .step_column_tick::<UnitStateV2>("nomos_tick", 4, Tick(4))
            .expect("healthy tick 4 after epoch recovery");
        assert_eq!(tick4.processed_slots, 4);
        assert_eq!(
            host.read_slot::<UnitStateV2>(0).expect("unit 0 after tick 4"),
            UnitStateV2 {
                ammo: 27,
                morale: 14,
                xp: 200,
                hp: 112,
                alert_level: 7,
            }
        );

        // Non-epoch trap (`unreachable`) also rolls back partial corruption cleanly!
        let pre_trap_digest = host.arena_blake3_digest();
        let trap_err = host
            .step_column_tick::<UnitStateV2>("nomos_trap", 4, Tick(5))
            .expect_err("unreachable trap must roll back");
        assert!(matches!(trap_err, WasmHostError::GuestTrapRecovered { .. }));
        assert_eq!(host.arena_blake3_digest(), pre_trap_digest);
    }

    #[test]
    fn hot_reload_grows_wasm_linear_memory_across_pages_and_migrates_3000_entities() {
        let v1_wasm = build_guest_v1_wasm();
        let v2_wasm = build_guest_v2_wasm();

        // Start with 1 WASM page (64 KiB): 3000 * 16B = 48_000B fits in 1 page,
        // while migrated 3000 * 24B = 72_000B requires growing to 2 pages!
        let mut host = HotReloadCartridgeHost::new(
            &v1_wasm,
            1,
            8,
            EpochInterruptionPolicy::default(),
        )
        .expect("init host");

        let count: u32 = 3_000;
        host.register_column::<UnitStateV1>(count, UnitStateV1::FIELD_DESCRIPTORS)
            .expect("register 3000 v1 slots");
        assert_eq!(host.memory_data().len(), WASM_PAGE_BYTES as usize);

        {
            let slice = host
                .column_slice_mut::<UnitStateV1>()
                .expect("zero-copy mutable slice");
            for (idx, slot) in slice.iter_mut().enumerate() {
                *slot = UnitStateV1 {
                    hp: 50 + (idx as i32),
                    ammo: 100 + (idx as u32),
                    alert_level: (idx as u32) % 7,
                    stamina: 60,
                };
            }
        }

        host.step_column_tick::<UnitStateV1>("nomos_tick", count, Tick(1))
            .expect("v1 tick across 3000 entities");

        let v2_manifest =
            ComponentSchemaManifest::from_descriptors::<UnitStateV2>(UnitStateV2::FIELD_DESCRIPTORS);
        let report = host
            .hot_reload_module(&v2_wasm, &[v2_manifest])
            .expect("v1 -> v2 cross-page migration");
        assert!(
            report.reload_elapsed_ms < 500,
            "3000-entity cross-page migration took {}ms (must be <500ms)",
            report.reload_elapsed_ms
        );
        assert_eq!(host.memory_data().len(), (2 * WASM_PAGE_BYTES) as usize);

        // Verify tail entity (2999, located in WASM page #2) migrated losslessly!
        assert_eq!(
            host.read_slot::<UnitStateV2>(2_999).expect("read migrated slot 2999"),
            UnitStateV2 {
                ammo: 100 + 2_999 - 1,
                morale: 0,
                xp: 0,
                hp: 50 + 2_999 + 10,
                alert_level: (2_999 % 7) + 1,
            }
        );

        // Guest v2 mutates all 3000 entities across both pages in-place.
        let tick2 = host
            .step_column_tick::<UnitStateV2>("nomos_tick", count, Tick(2))
            .expect("v2 tick across 2 WASM pages");
        assert_eq!(tick2.processed_slots, count);
        assert_eq!(
            host.read_slot::<UnitStateV2>(2_999).expect("read slot 2999 after v2 tick"),
            UnitStateV2 {
                ammo: 100 + 2_999 - 2,
                morale: 7,
                xp: 100,
                hp: 50 + 2_999 + 11,
                alert_level: (2_999 % 7) + 3,
            }
        );

        // Verify multi-generation compaction: reload back to v1 without leaking offset space.
        let v1_manifest =
            ComponentSchemaManifest::from_descriptors::<UnitStateV1>(UnitStateV1::FIELD_DESCRIPTORS);
        let r2 = host
            .hot_reload_module(&v1_wasm, &[v1_manifest])
            .expect("v2 -> v1 rollback reload");
        assert_eq!(r2.reload_generation, 2);
        let back_layout = host.column_layout::<UnitStateV1>().expect("v1 layout");
        assert_eq!(back_layout.base_offset, SOA_ARENA_BASE_OFFSET);
        assert_eq!(
            host.read_slot::<UnitStateV1>(2_999).expect("slot 2999 back in v1"),
            UnitStateV1 {
                hp: 50 + 2_999 + 11,
                ammo: 100 + 2_999 - 2,
                alert_level: (2_999 % 7) + 3,
                stamina: 0, // re-added field zero-initialized
            }
        );
    }
}
