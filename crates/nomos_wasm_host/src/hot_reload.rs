//! Wasmtime 42 `Winch` + `Epoch Interruption` Hot-Reload Cartridge Host.
//!
//! Combines:
//! - Wasmtime `Strategy::Winch` baseline compiler (`<15ms` ARM64 hot-reload compilation),
//! - `epoch_interruption(true)` with a clean `Condvar`-driven background epoch-ticker thread
//!   enforcing `EpochInterruptionPolicy::default()` (`4ms × 4 = 16ms` circuit breaker),
//! - [`InvertedSoaArena`] host-inverted `"nomos_host" "soa_memory"` linear POD SoA tables,
//! - Transactional hot-reload with automatic Columnar Schema Diff migration, and
//! - Automatic pre-tick linear-memory snapshot rollback upon guest timeout/trap.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nomos_core::Tick;
use nomos_ecs::PodComponent;
use serde::{Deserialize, Serialize};
use wasmtime::{Engine, Instance, Linker, Module, Store, Trap};

use crate::arena::{InvertedSoaArena, SoaColumnLayout, HOST_MEMORY_MODULE, HOST_MEMORY_NAME};
use crate::migration::SchemaMigrationPlan;
use crate::{
    CartridgeExecutionTier, ComponentSchemaManifest, EpochInterruptionPolicy, WasmHostError,
    WasmParityRunner,
};

/// Result telemetry returned after a healthy guest tick execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TickExecutionReport {
    pub tick: Tick,
    pub processed_slots: u32,
    pub elapsed_ms: u64,
    pub arena_blake3: [u8; 32],
}

/// Telemetry returned after a successful transactional hot-reload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotReloadReport {
    pub reload_generation: u64,
    pub migration_plans: Vec<SchemaMigrationPlan>,
    pub reload_elapsed_ms: u64,
    pub post_reload_blake3: [u8; 32],
}

/// Host wall-clock stopwatch isolated behind local clippy allows (never enters `SimWorld`).
#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
struct HostStopwatch {
    start: std::time::Instant,
}

#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
impl HostStopwatch {
    #[inline]
    fn start() -> Self {
        Self {
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

struct TickerState {
    active_generation: u64,
    active: bool,
    shutdown: bool,
}

/// Persistent `Condvar`-driven epoch-ticker thread owned by [`HotReloadCartridgeHost`].
///
/// Sleeps idle with zero CPU usage between ticks; during a tick, increments the Wasmtime
/// `Engine` epoch every `epoch_tick_interval_ms` so infinite loops trap cleanly once
/// `max_epochs_per_sim_tick` epochs elapse (`<= 16ms` target).
struct EpochTickerThread {
    state: Arc<(Mutex<TickerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl EpochTickerThread {
    fn spawn(engine: Engine, interval_ms: u32) -> Result<Self, WasmHostError> {
        let state = Arc::new((
            Mutex::new(TickerState {
                active_generation: 0,
                active: false,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let thread_state = Arc::clone(&state);
        let interval = Duration::from_millis(u64::from(interval_ms.max(1)));

        let handle = thread::Builder::new()
            .name("nomos-wasm-epoch-ticker".to_owned())
            .spawn(move || Self::ticker_loop(engine, thread_state, interval))
            .map_err(|e| WasmHostError::Runtime(format!("failed to spawn epoch ticker: {e}")))?;

        Ok(Self {
            state,
            handle: Some(handle),
        })
    }

    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    fn ticker_loop(
        engine: Engine,
        state: Arc<(Mutex<TickerState>, Condvar)>,
        interval: Duration,
    ) {
        let (mutex, cvar) = &*state;
        let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            while !guard.active && !guard.shutdown {
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.shutdown {
                break;
            }

            let gen = guard.active_generation;
            let deadline = std::time::Instant::now() + interval;

            loop {
                if guard.shutdown || !guard.active || guard.active_generation != gen {
                    break;
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    // Holding the mutex here guarantees that once the RAII guard sets
                    // `active = false`, no trailing `increment_epoch()` can race with the
                    // next tick's `set_epoch_deadline(...)`.
                    engine.increment_epoch();
                    break;
                }
                let remaining = deadline - now;
                let (next_guard, _) = cvar
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
            }
        }
    }

    /// Activates the ticker for one guest call; automatically pauses when dropped.
    fn arm(&self) -> EpochTickerArmGuard<'_> {
        let (mutex, cvar) = &*self.state;
        {
            let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
            guard.active_generation = guard.active_generation.wrapping_add(1);
            guard.active = true;
            cvar.notify_one();
        }
        EpochTickerArmGuard { state: &self.state }
    }
}

struct EpochTickerArmGuard<'a> {
    state: &'a (Mutex<TickerState>, Condvar),
}

impl Drop for EpochTickerArmGuard<'_> {
    fn drop(&mut self) {
        let (mutex, cvar) = self.state;
        let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard.active = false;
        cvar.notify_one();
    }
}

impl Drop for EpochTickerThread {
    fn drop(&mut self) {
        let (mutex, cvar) = &*self.state;
        {
            let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
            guard.active = false;
            guard.shutdown = true;
            cvar.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Checks whether a Wasmtime execution error represents an `Epoch Interruption` trap.
fn is_epoch_interrupt(err: &wasmtime::Error) -> bool {
    err.downcast_ref::<Trap>() == Some(&Trap::Interrupt)
        || err.root_cause().downcast_ref::<Trap>() == Some(&Trap::Interrupt)
}

/// Stateful host managing a hot-reloadable WASM cartridge over a host-inverted [`InvertedSoaArena`].
pub struct HotReloadCartridgeHost {
    engine: Engine,
    tier: CartridgeExecutionTier,
    policy: EpochInterruptionPolicy,
    store: Store<()>,
    arena: InvertedSoaArena,
    instance: Instance,
    reload_generation: u64,
    ticker: EpochTickerThread,
}

impl HotReloadCartridgeHost {
    /// Creates a new [`HotReloadCartridgeHost`] running on Wasmtime `Strategy::Winch`
    /// (`CartridgeExecutionTier::WasmWinchHotReload`) with `epoch_interruption(true)`.
    pub fn new(
        initial_wasm_bytes: &[u8],
        initial_pages: u32,
        max_pages: u32,
        policy: EpochInterruptionPolicy,
    ) -> Result<Self, WasmHostError> {
        Self::new_with_tier(
            initial_wasm_bytes,
            CartridgeExecutionTier::WasmWinchHotReload,
            initial_pages,
            max_pages,
            policy,
        )
    }

    /// Creates a [`HotReloadCartridgeHost`] using an explicit WASM execution tier.
    pub fn new_with_tier(
        initial_wasm_bytes: &[u8],
        tier: CartridgeExecutionTier,
        initial_pages: u32,
        max_pages: u32,
        policy: EpochInterruptionPolicy,
    ) -> Result<Self, WasmHostError> {
        if policy.epoch_tick_interval_ms == 0 || policy.max_epochs_per_sim_tick == 0 {
            return Err(WasmHostError::InvalidSchemaManifest(
                "EpochInterruptionPolicy interval and max_epochs must both be > 0".to_owned(),
            ));
        }
        let config = WasmParityRunner::build_config(tier)?;
        let engine = Engine::new(&config).map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        let module = Module::new(&engine, initial_wasm_bytes)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        let mut store = Store::new(&engine, ());
        store.set_epoch_deadline(u64::from(policy.max_epochs_per_sim_tick.max(16)));

        let arena = InvertedSoaArena::new(&mut store, initial_pages, max_pages)?;
        let instance = Self::instantiate_module(&engine, &mut store, &arena, &module)?;
        let ticker = EpochTickerThread::spawn(engine.clone(), policy.epoch_tick_interval_ms)?;

        Ok(Self {
            engine,
            tier,
            policy,
            store,
            arena,
            instance,
            reload_generation: 0,
            ticker,
        })
    }

    fn instantiate_module(
        engine: &Engine,
        store: &mut Store<()>,
        arena: &InvertedSoaArena,
        module: &Module,
    ) -> Result<Instance, WasmHostError> {
        let mut linker = Linker::new(engine);
        linker
            .define(
                &*store,
                HOST_MEMORY_MODULE,
                HOST_MEMORY_NAME,
                arena.memory(),
            )
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;
        linker
            .instantiate(store, module)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))
    }

    /// Active Wasmtime execution tier (defaults to [`CartridgeExecutionTier::WasmWinchHotReload`]).
    #[inline]
    pub const fn tier(&self) -> CartridgeExecutionTier {
        self.tier
    }

    /// Configured epoch interruption policy.
    #[inline]
    pub const fn policy(&self) -> EpochInterruptionPolicy {
        self.policy
    }

    /// Monotonic count of successful hot-reloads completed by this host (`0` initially).
    #[inline]
    pub const fn reload_generation(&self) -> u64 {
        self.reload_generation
    }

    /// Registers a POD SoA column directly inside the host-inverted `wasmtime::Memory`.
    pub fn register_column<C: PodComponent>(
        &mut self,
        capacity: u32,
        fields: &[(&str, u32, u32)],
    ) -> Result<SoaColumnLayout, WasmHostError> {
        self.arena
            .register_column::<(), C>(&mut self.store, capacity, fields)
    }

    /// Looks up the layout of a registered [`PodComponent`] column (verifying schema ID).
    #[inline]
    pub fn column_layout<C: PodComponent>(&self) -> Option<&SoaColumnLayout> {
        self.arena.column_layout::<C>()
    }

    /// Looks up a registered column layout by stable component name.
    #[inline]
    pub fn column_layout_by_name(&self, component_name: &str) -> Option<&SoaColumnLayout> {
        self.arena.column_layout_by_name(component_name)
    }

    /// Zero-copy writes a POD component value directly into `slot` inside `wasmtime::Memory`.
    pub fn write_slot<C: PodComponent>(&mut self, slot: u32, value: &C) -> Result<(), WasmHostError> {
        self.arena.write_slot(&mut self.store, slot, value)
    }

    /// Zero-copy reads a POD component value directly from `slot` inside `wasmtime::Memory`.
    pub fn read_slot<C: PodComponent>(&self, slot: u32) -> Result<C, WasmHostError> {
        self.arena.read_slot(&self.store, slot)
    }

    /// Direct zero-copy slice `&[C]` into the host-inverted `wasmtime::Memory` column.
    pub fn column_slice<C: PodComponent>(&self) -> Result<&[C], WasmHostError> {
        self.arena.column_slice::<(), C>(&self.store)
    }

    /// Direct zero-copy mutable slice `&mut [C]` into the host-inverted `wasmtime::Memory` column.
    pub fn column_slice_mut<C: PodComponent>(&mut self) -> Result<&mut [C], WasmHostError> {
        self.arena.column_slice_mut::<(), C>(&mut self.store)
    }

    /// Direct read-only view of the entire host-owned `wasmtime::Memory` linear buffer.
    #[inline]
    pub fn memory_data(&self) -> &[u8] {
        self.arena.memory().data(&self.store)
    }

    /// Deterministic 32-byte BLAKE3 digest of all registered SoA columns in linear memory.
    #[inline]
    pub fn arena_blake3_digest(&self) -> [u8; 32] {
        self.arena.blake3_digest(&self.store)
    }

    /// Invokes guest export `export_name(col_base_offset: u32, entity_count: u32, tick: u64) -> u32`
    /// with full pre-tick snapshot rollback and `Epoch Interruption` circuit-breaker protection.
    ///
    /// On an infinite loop exceeding `EpochInterruptionPolicy`, restores the exact pre-tick
    /// [`InvertedSoaArena`] snapshot and returns [`WasmHostError::EpochTimeoutRecovered`].
    pub fn step_tick(
        &mut self,
        export_name: &str,
        col_base_offset: u32,
        entity_count: u32,
        tick: Tick,
    ) -> Result<TickExecutionReport, WasmHostError> {
        let func = self
            .instance
            .get_typed_func::<(u32, u32, u64), u32>(&mut self.store, export_name)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        // Snapshot linear memory before running untrusted guest tick logic.
        let pre_tick_snapshot = self.arena.snapshot_bytes(&self.store);

        // Ticker is paused here, so setting the relative epoch deadline is race-free.
        self.store
            .set_epoch_deadline(u64::from(self.policy.max_epochs_per_sim_tick));

        let stopwatch = HostStopwatch::start();
        let call_result = {
            let _arm = self.ticker.arm();
            func.call(&mut self.store, (col_base_offset, entity_count, tick.0))
        };
        let elapsed_ms = stopwatch.elapsed_ms();

        match call_result {
            Ok(processed_slots) => Ok(TickExecutionReport {
                tick,
                processed_slots,
                elapsed_ms,
                arena_blake3: self.arena.blake3_digest(&self.store),
            }),
            Err(err) => {
                // Roll back linear memory cleanly so partial mutations never leak out of a trapped tick.
                self.arena
                    .restore_bytes(&mut self.store, &pre_tick_snapshot)?;
                if is_epoch_interrupt(&err) {
                    Err(WasmHostError::EpochTimeoutRecovered { elapsed_ms })
                } else {
                    Err(WasmHostError::GuestTrapRecovered {
                        reason: err.to_string(),
                        elapsed_ms,
                    })
                }
            }
        }
    }

    /// Convenience wrapper resolving `C`'s `base_offset` from the arena and invoking [`Self::step_tick`].
    pub fn step_column_tick<C: PodComponent>(
        &mut self,
        export_name: &str,
        entity_count: u32,
        tick: Tick,
    ) -> Result<TickExecutionReport, WasmHostError> {
        let layout = self
            .arena
            .column_layout::<C>()
            .ok_or_else(|| WasmHostError::ColumnNotFound(C::NAME.to_owned()))?;
        let base_offset = layout.base_offset;
        self.step_tick(export_name, base_offset, entity_count, tick)
    }

    /// Transactionally hot-reloads the guest WASM module (compiled with `Strategy::Winch`) while
    /// migrating registered [`InvertedSoaArena`] columns according to `schema_migrations`.
    ///
    /// Guarantees atomicity: if compilation, schema migration (e.g. `IncompatibleFieldSize`), or
    /// instantiation fails, both the live linear memory and previous guest instance remain intact.
    pub fn hot_reload_module(
        &mut self,
        new_wasm_bytes: &[u8],
        schema_migrations: &[ComponentSchemaManifest],
    ) -> Result<HotReloadReport, WasmHostError> {
        let stopwatch = HostStopwatch::start();

        // 1. Compile the new module first (pure; zero mutation to live state on error).
        let new_module = Module::new(&self.engine, new_wasm_bytes)
            .map_err(|e| WasmHostError::Runtime(e.to_string()))?;

        // 2. Capture full checkpoint (metadata + linear memory bytes) for transactional rollback.
        let checkpoint = self.arena.checkpoint(&self.store);

        // 3. Validate and apply columnar Schema Diff migrations in-place inside wasmtime::Memory.
        let migration_plans = match self
            .arena
            .migrate_columns(&mut self.store, schema_migrations)
        {
            Ok(plans) => plans,
            Err(err) => {
                let _ = self.arena.rollback(&mut self.store, checkpoint);
                return Err(err);
            }
        };

        // 4. Refresh epoch deadline and instantiate new module against the SAME host-inverted Memory.
        self.store
            .set_epoch_deadline(u64::from(self.policy.max_epochs_per_sim_tick.max(16)));
        let new_instance =
            match Self::instantiate_module(&self.engine, &mut self.store, &self.arena, &new_module)
            {
                Ok(inst) => inst,
                Err(err) => {
                    self.arena.rollback(&mut self.store, checkpoint)?;
                    return Err(err);
                }
            };

        self.instance = new_instance;
        self.reload_generation += 1;

        Ok(HotReloadReport {
            reload_generation: self.reload_generation,
            migration_plans,
            reload_elapsed_ms: stopwatch.elapsed_ms(),
            post_reload_blake3: self.arena.blake3_digest(&self.store),
        })
    }
}
