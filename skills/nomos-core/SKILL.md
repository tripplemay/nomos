---
name: nomos-core
description: >-
  Architecture reference, crate responsibility lookup, cross-platform bit-exact
  determinism SOP, and anti-pattern guardrails for the Nomos (矩度) AI-Native 3D
  game engine (`crates/nomos_*`) and pluggable genre cartridges (`cartridges/*`).
  Use whenever implementing or reviewing spatial math, ECS components, RON scene
  IR, WASM hot-reload bridges, networking transactions, rendering passes, or
  cartridge gameplay in the Nomos repository.
---

# Nomos Core Engineering Skill (`nomos-core`)

Use this skill alongside [AGENTS.md](../../AGENTS.md) and [docs/ARCHITECTURE_v2.md](../../docs/ARCHITECTURE_v2.md) to keep every change aligned with Nomos v2.0 architectural invariants.

---

## 1. Workspace Crate Responsibility Matrix

**Strict Dependency Rule**: `cartridges/*` $\rightarrow$ `crates/nomos_*`. Engine crates (`nomos_*`) MUST NEVER depend on any crate under `cartridges/*`.

| Crate / Package | Path | Domain | `wasm32` Target | Core Responsibility & Key Types |
| :--- | :--- | :--- | :---: | :--- |
| **`nomos_core`** | `crates/nomos_core` | Authoritative Math / Time | Required | `WorldPos(pub I64Vec3)` (`1 unit = 1 μm`, right-handed `+Y` Up, `-Z` Forward), `CellId(pub IVec3)` via `div_euclid(64_000_000)`, `i128` camera-relative conversion to `glam::Vec3` (`f32`), deterministic `Tick(pub u64)`, software `libm` wrappers, `#[cfg(kani)]` harnesses. |
| **`nomos_ecs`** | `crates/nomos_ecs` | Dual-Domain ECS | Required | `SimWorld` (`#![forbid(unsafe_code)]` public API), generational `EntityId { index: u32, generation: u32 }`, `PodComponent` (`#[repr(C, align(8))] + bytemuck::Pod`, `align <= 8`), `DirtyBitset` incremental tracking, `SimWorldView<'a>(&'a SimWorld)` $\rightarrow$ `PresentationWorld::sync_from_sim` one-way read-only firewall. |
| **`nomos_world_ir`** | `crates/nomos_world_ir` | Relational Scene IR | Required | `PrefabRef("cas://...")` field-level differential overrides, `PlacementExpr` relational spatial constraints (`BevGrid`, `SnapToSocket`, `OnFloor`, `OnTopOf`, `FlushAgainst`, `Facing`, `KeepClearWalkway`), deterministic `<15ms` solver producing `.resolved.ron` (no raw quaternions). |
| **`nomos_wasm_host`** | `crates/nomos_wasm_host` | Host WASM Runtime | Host | Host-inverted `wasmtime::Memory` 32-bit linear POD SoA pages (with Guard Pages), Schema Hash column-projection auto-migrator, Wasmtime 35+ `Winch` + `Epoch Interruption` `<0.5s` stateless-lossless hot-reload. |
| **`nomos_physics`** | `crates/nomos_physics` | Deterministic Physics | Dual | `oxijolt` (Jolt Physics `JPH_CROSS_PLATFORM_DETERMINISTIC` + `JPH_DOUBLE_PRECISION`), deterministic `(HitFraction, BodyID)` query sorting, `parry3d` offline geometry checks. |
| **`nomos_character`** | `crates/nomos_character` | KCC & Cameras | Dual | `CharacterVirtual` kinematic character controller (KCC) and 4 universal camera rigs (FPS, over-the-shoulder, tactical top-down, free-flight) with spring-arm anti-clipping. |
| **`nomos_net`** | `crates/nomos_net` | Dual-Mode Networking | Dual | `NetMode::{ServerAuthoritative, DeterministicReplay}` over UDP + `WebTransport`, local prediction rollback, remote interpolation, 250ms hitbox lag compensation, LWC `CellId`/LOS anti-wallhack AOI, two-phase `WorldPatchTransaction { activate_at_tick: Tick, .. }`. |
| **`nomos_rhi`** | `crates/nomos_rhi` | Unified Shader & RHI | Host / WebGPU | Slang `Compute + Inline RayQuery` & `IMaterialFetch` pipeline, `<8,000` LoC Global-Barrier RenderGraph (macOS Metal 4/3 & Windows Vulkan 1.4 native tracks + `wgpu` WebGPU distillation track), `TemporalReconstructionBridge`. |
| **`nomos_anim`** | `crates/nomos_anim` | Skeletal Animation | Dual | `ozz-animation-rs` blending / Root Motion / IK + CPU deterministic Motion Matching (`.animgraph.ron`) + presentation-domain spring-bones. |
| **`nomos_sequencer`** | `crates/nomos_sequencer` | Timeline & Cutscenes | Dual | Deterministic multi-track timeline and cutscene orchestrator (`.timeline.ron`). |
| **`nomos_ui`** | `crates/nomos_ui` | Game UI | Dual | `taffy` Flexbox/Grid layout + `parley`/`swash`/`etagere` dynamic incremental CJK SDF glyph atlas + gamepad/keyboard focus navigation tree (`.ui.ron`). |
| **`nomos_audio`** | `crates/nomos_audio` | Spatial Audio | Host / Web | `firewheel` audio graph (`.audio_bus.ron`) + `Steam Audio` (`audionimbus`) Jolt BVH acoustic occlusion & diffraction. |
| **`nomos_input`** | `crates/nomos_input` | Deterministic Input | Dual | `.input.ron` `ActionMap` bindings and `120ms` pre-buffered quantized input frames for deterministic simulation/networking. |
| **`nomos_nav`** | `crates/nomos_nav` | NavMesh & Crowd | Dual | Pure Rust `rerecast` voxel navmesh generation, `navmesh-rs` (`DetourTileCache` `<2ms` dynamic obstacles), and `landmass` local crowd steering. |
| **`nomos_save`** | `crates/nomos_save` | Streaming & Save | Dual | Streaming chunk `Physics Readiness Gate` anti-fall state machine, deterministic snapshot serialization, and save Schema migrator. |
| **`nomos_mcp`** | `crates/nomos_mcp` | Build-Time AI Grounding | Host Tool | 4-in-1 `3D-SoM` (`inspect_scene`: top-down orthographic metric grid, `[#ID]` badges, collision/floating/blocking heatmaps, side-elevation ruler) + `UI-SoM` (`inspect_ui`) + spacebar pause raycast selection bridge. |
| **`nomos_cli`** | `crates/nomos_cli` | Engine CLI (`nomos`) | Host Binary | Unified CLI binary `nomos`: `nomos doctor` (architecture & determinism self-check), `nomos info` (topology summary), and future `nomos dev` / `nomos cook`. |
| **`cartridge_tactical_stealth`** | `cartridges/tactical_stealth` | Genre Cartridge #1 | Required | First-party benchmark cartridge *《清河寨：1122》*: tactical vision-interlock graph, roof cutaway masks, generative defense slots, and L2 domain conservation contracts (e.g., monotonic ammo depletion). |

---

## 2. Development & Cross-Platform Determinism SOP

Follow this 5-step procedure whenever adding or modifying engine subsystems or cartridge gameplay:

### Step 1: Classify Domain Ownership Before Writing Types
1. **Is it genre-specific?** Put it in `cartridges/<genre>` (never in `crates/nomos_*`). If the engine needs an extension point, define a genre-agnostic trait or `GenerativeSlot` contract in `nomos_*`.
2. **Does gameplay outcome, physics, AI, or network state depend on it?** It belongs in `SimWorld` (strictly L1 deterministic).
3. **Is it purely visual/auditory secondary polish (particles, debris, cloth/hair spring-bones, camera interpolation, reverb)?** It belongs in `PresentationWorld`, consuming `&SimWorldView<'_>` read-only.

### Step 2: Define Cross-WASM Components as Strict `PodComponent`
Every component stored in `SimWorld` / shared `wasmtime::Memory` SoA tables must have identical layout on 64-bit Native (`aarch64`/`x86_64`) and 32-bit `wasm32`:

```rust
use bytemuck::{Pod, Zeroable};

#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct AmmoStock {
    pub current_rounds: u32,
    pub max_rounds: u32,
}

// Compile-time ABI guard (enforced automatically by `PodComponent`)
const _: () = {
    assert!(core::mem::align_of::<AmmoStock>() <= 8);
    assert!(core::mem::size_of::<AmmoStock>() == 8);
};
```

- Use fixed-width primitives (`i64`, `u64`, `i32`, `u32`, `i16`, `u16`, `u8`).
- Add explicit `_pad: [u8; N]` fields so there are **zero implicit compiler padding bytes** (`bytemuck::Pod` rejects uninitialized padding).
- Replace `bool` with `u8` (`0` / `1`) and Rust `enum` with explicit integer newtypes/constants inside POD components.

### Step 3: Perform Spatial Math in `WorldPos` & Author Scenes with `PlacementExpr`
- Keep all simulation positions in `WorldPos(glam::I64Vec3)` (`1_000_000` units = `1.0 m`).
- Convert to `f32` **only** when producing camera-relative render vectors via `nomos_core`'s `i128` camera-relative helper.
- When creating or editing `.ron` entities, reference prefabs via `PrefabRef("cas://...")` and constrain placement via `PlacementExpr` (`BevGrid`, `SnapToSocket`, `OnFloor`, `Facing`, etc.) — never emit raw quaternions.

### Step 4: Guard Formal Verification & Property Testing Budgets
- **L0 `Kani` (`--timeout 20s`)**: Restrict `#[cfg(kani)]` proofs strictly to the **4 pure integer / finite-state kernels**:
  1. `WorldPos` / `CellId` integer arithmetic & overflow bounds
  2. `nomos_ecs` generational `EntityId` allocator & slot recycling
  3. `nomos_rhi` RenderGraph barrier state machine
  4. Binary / snapshot frame header decoders
  *(Never pass `f32` view/projection matrices into `Kani`; cover floating-point matrix math with `proptest`.)*
- **L2 Domain Conservation**: Add deterministic invariant assertions and `proptest` suites for cartridge state transitions (e.g., firing weapon `N` times strictly decreases `current_rounds` without underflow or unauthorized creation).

### Step 5: Run the Full Mandatory Verification Gate
Before finishing any task, execute all commands below and verify zero errors and zero warnings:

```bash
# Clean external APFS/exFAT AppleDouble metadata files on macOS if applicable
dot_clean -m /Volumes/ORICO/project/nomos

# 1. Unit & contract tests across all 17+1 workspace members
cargo test --workspace

# 2. L1 static lint gate (checks disallowed HashMap/Instant/unsafe & all clippy warnings)
cargo clippy --workspace --all-targets -- -D warnings

# 3. Cross-compile core deterministic crates & cartridge to 32-bit WASM
cargo check -p nomos_core -p nomos_ecs -p nomos_world_ir -p cartridge_tactical_stealth --target wasm32-unknown-unknown

# 4. Run CLI self-diagnostic check
cargo run -p nomos_cli -- doctor
```

---

## 3. Common Anti-Patterns vs. Nomos Canonical Patterns

| # | Anti-Pattern (FORBIDDEN) | Why It Fails | Nomos Canonical Pattern |
| :-: | :--- | :--- | :--- |
| 1 | `Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32)` on absolute `WorldPos` | Catastrophic precision jitter beyond a few kilometers (`f32` has only 24-bit mantissa) | Subtract `camera_origin` in `i128` micrometers first, then scale relative delta to `f32` meters |
| 2 | Hand-writing `rotation: (0.0, 0.7071, 0.0, 0.7071)` or arbitrary mid-air coords in `entities.ron` | Unnormalized quaternion bugs, floating/intersecting props, `<45%` first-pass LLM placement accuracy | Use `PrefabRef("cas://...")` overrides + `PlacementExpr` (`OnFloor`, `SnapToSocket`, `FlushAgainst`, `Facing`) solved to `.resolved.ron` |
| 3 | `PresentationWorld` taking `&mut SimWorld` or writing ragdoll/particle results back into gameplay | Destroys Native vs WASM bit-exact replay & causes multiplayer desyncs | Pass read-only `&SimWorldView<'_>` into `PresentationWorld::sync_from_sim` |
| 4 | Importing `cartridge_tactical_stealth::*` inside any `crates/nomos_*` crate | Pollutes universal engine kernel with single-game logic and creates cyclic coupling | Keep `crates/nomos_*` 100% genre-agnostic; cartridges depend one-way on `nomos_*` |
| 5 | `std::collections::HashMap` or `HashSet` in `SimWorld` or cartridges | Per-process random SipHash seeds randomize iteration order and break BLAKE3 state hash parity | Use `std::collections::{BTreeMap, BTreeSet}`, sorted `Vec`, or generational arena indices |
| 6 | `Instant::now()` or `SystemTime::now()` in gameplay/simulation systems | Non-deterministic wall-clock jitter across machines and replays | Drive all simulation timing from `nomos_core::Tick(pub u64)` fixed-timestep deltas |
| 7 | Raw `f32::sin()`, `f32::cos()`, `f32::atan2()` or enabling hardware FMA contraction | CPU/OS/WASM ULP drift diverges simulation trajectories within hundreds of frames | Use `nomos_core` deterministic software math (`libm`) and keep `-fp-contract=off` in `.cargo/config.toml` |
| 8 | Putting `usize`, `&T`, `bool`, `Vec<T>`, or `String` inside a `PodComponent` | Pointer size mismatch (64-bit host vs 32-bit WASM), heap aliasing UB, and hot-reload crashes | Use fixed-width POD scalars (`u64`, `u32`, `i32`, `u8`) + explicit padding under `#[repr(C, align(8))]` |
| 9 | Feeding `f32` camera/transform matrices into `Kani` symbolic proofs | SAT/CBMC floating-point bit-blasting stalls and times out | Restrict `Kani` (`--timeout 20s`) to the 4 integer/FSM cores; verify float matrices with `proptest` |
| 10 | Passing raw player chat/text into the privileged Runtime AI Director | Prompt injection exploits spawning items, breaking quests, or soft-locking levels | Enforce DeepMind `CaMeL` 4 gates: typed ECS telemetry only, `CapabilityMask` `llguidance` grammar, `<15ms` CoW sandbox |
