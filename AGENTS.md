# AGENTS.md — Nomos Engine Constitutional Rules

Authoritative engineering rules for all AI coding agents (AGY, Claude Code, Codex) working in `nomos`.
Read [docs/ARCHITECTURE_v2.md](./docs/ARCHITECTURE_v2.md) for architectural rationale and [skills/nomos-core/SKILL.md](./skills/nomos-core/SKILL.md) for crate workflows and anti-patterns.

## 1. Spatial & Coordinate Invariants

- **Single Authoritative Position**: `nomos_core::WorldPos(pub glam::I64Vec3)` — 64-bit signed integer micrometers (`1 unit = 1 μm`, `1_000_000 units = 1 m`). Never store authoritative world coordinates in `f32` or `f64`.
- **Coordinate System**: Right-handed, **`+Y` Up, `-Z` Forward, `+X` Right**.
- **Partitioning & Camera-Relative Rendering**:
  - Derive spatial `CellId(IVec3)` solely via `div_euclid(64_000_000)` (`64 m` cells).
  - Compute render-space `glam::Vec3` (`f32`) strictly via `i128` camera-relative subtraction (`(pos - camera_origin)` in `i128`, clamped/checked, then converted to meters in `f32`). Never cast absolute `WorldPos` directly to `f32`.
- **Relational `.ron` Authoring (No Raw Quaternions)**:
  - In `entities.ron` and scene definitions, **NEVER** hand-write raw quaternions (`Quat::from_xyzw(...)`) or unconstrained floating-point coordinates.
  - Always compose `PrefabRef("cas://...")` differential field overrides + `PlacementExpr` relational spatial constraints (`BevGrid`, `SnapToSocket`, `OnFloor`, `OnTopOf`, `FlushAgainst`, `Facing`, `KeepClearWalkway`), solved deterministically into `.resolved.ron`.

## 2. Dual-Domain Firewall & Dependency Direction

- **`SimWorld` vs `PresentationWorld` Hard Split (`nomos_ecs`)**:
  - `SimWorld` is the cross-platform bit-exact authoritative simulation kernel.
  - `PresentationWorld` (GPU particles, spring-bones, debris, acoustic reverb, frame interpolation) is strictly downstream and read-only: synchronization MUST flow one-way through `SimWorldView<'a>(&'a SimWorld)` (`PresentationWorld::sync_from_sim(&mut self, sim: &SimWorldView<'_>)`). Presentation systems MUST NEVER mutate or feed state back into `SimWorld`.
- **Zero Reverse Dependencies**:
  - Allowed DAG: `cartridges/*` (e.g. `cartridges/tactical_stealth`, package `cartridge_tactical_stealth`) $\rightarrow$ `crates/nomos_*`.
  - **STRICTLY FORBIDDEN**: Any `crates/nomos_*` crate depending on `cartridges/*` or embedding genre-specific gameplay rules.

## 3. L1 Cross-Platform Bit-Exact Determinism Bans

Across `SimWorld`, `nomos_core`, `nomos_ecs` simulation paths, `nomos_world_ir`, and all `cartridges/*`:

- **NO `unsafe`**: Enforced via `#![forbid(unsafe_code)]` in `SimWorld` and cartridges. Low-level SoA/WASM memory `unsafe` blocks are permitted only inside isolated storage/host internals audited under `Miri`.
- **NO `std::collections::{HashMap, HashSet}`**: Randomized hash seeds break cross-run iteration order. Use `BTreeMap`, `BTreeSet`, or deterministic fixed-index/fixed-seed storage (`clippy::disallowed_types`).
- **NO System Clocks**: `std::time::Instant::now` and `std::time::SystemTime::now` are banned in simulation logic (`clippy::disallowed_methods`). Advance logic exclusively via `nomos_core::Tick(pub u64)`. Host-only CLI/MCP tooling (`nomos_cli`, `nomos_mcp`) must scope any host clock access behind explicit local `#[allow(...)]`.
- **NO Raw Hardware Transcendentals**: Do not call platform-dependent `f32`/`f64` transcendental intrinsics (`sin`, `cos`, `tan`, `atan2`, `exp`, `log`, `powf`) directly in simulation code; use deterministic software math wrappers in `nomos_core` (`libm`).
- **NO Implicit FMA Contraction**: `.cargo/config.toml` enforces `-fp-contract=off` across Native and `wasm32-unknown-unknown`. Never enable `fast-math` or FMA contraction flags.
- **POD Component ABI (`PodComponent`)**: Every component shared across ECS / `wasmtime::Memory` SoA tables MUST satisfy `#[repr(C, align(8))] + Copy + Clone + bytemuck::Pod + bytemuck::Zeroable` (`align_of::<Self>() <= 8`, explicit zeroed padding, **NO** `usize`, pointers, references, `bool`, Rust `enum`, `Vec`, or `String`).

## 4. Verification Loop (Mandatory Before Declaring Done)

Every code change MUST pass all commands below cleanly from `/Volumes/ORICO/project/nomos` (or symlink `/Users/yixingzhou/project/nomos`):

```bash
# 0. Clean macOS external-volume AppleDouble (._*) metadata files if present
dot_clean -m /Volumes/ORICO/project/nomos

# 1. All workspace unit & determinism tests
cargo test --workspace

# 2. L1 static lint gate (zero warnings permitted)
cargo clippy --workspace --all-targets -- -D warnings

# 3. WASM32 cross-compilation gate for core simulation & cartridge crates
cargo check -p nomos_core -p nomos_ecs -p nomos_world_ir -p cartridge_tactical_stealth --target wasm32-unknown-unknown

# 4. Engine self-diagnostic CLI verification
cargo run -p nomos_cli -- doctor
```
