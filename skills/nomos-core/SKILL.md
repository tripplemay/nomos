---
name: nomos-core
description: >-
  Architecture reference, 17+2 crate/cartridge responsibility lookup, Phase 2-5
  production contracts (asset_spec.ron, StudioQcGate, RayQuery GI, Vulkan 1.4,
  WebGPU <25MB distiller, weak-net & CaMeL AI Director, TimeTravelRecorder,
  Relightable 2DGS/NTC), cross-platform bit-exact determinism SOP, and
  anti-pattern guardrails for the Nomos (矩度) AI-Native 3D game engine.
  Use whenever implementing or reviewing spatial math, ECS components, RON scene
  IR, WASM hot-reload bridges, rendering passes, networking, save/streaming, or
  cartridge gameplay in the Nomos repository.
---

# Nomos Core Engineering Skill (`nomos-core`)

Use this skill alongside [AGENTS.md](../../AGENTS.md) and [docs/ARCHITECTURE_v2.md](../../docs/ARCHITECTURE_v2.md) to keep every change aligned with Nomos v2.0 (Phases 0–5, M1–M15) architectural invariants.

---

## 1. Workspace `17 + 2` Crate & Cartridge Responsibility Matrix

**Strict Dependency Rule**: `cartridges/*` $\rightarrow$ `crates/nomos_*`. Engine crates (`crates/nomos_*`) MUST NEVER depend on any crate under `cartridges/*` or `tools/*`.

| Crate / Package | Path | Domain | `wasm32` Target | Core Responsibility & Key Types |
| :--- | :--- | :--- | :---: | :--- |
| **`nomos_core`** | `crates/nomos_core` | Authoritative Math / Time | Required | `WorldPos(pub I64Vec3)` (`1 unit = 1 μm`, right-handed `+Y` Up, `-Z` Forward), `CellId(pub IVec3)` via `div_euclid(64_000_000)`, `i128` camera-relative conversion to `glam::Vec3`/`Mat4` (`f32`), deterministic `Tick(pub u64)`, software `DetMath` (`libm`), `#[cfg(kani)]` harnesses. |
| **`nomos_ecs`** | `crates/nomos_ecs` | Dual-Domain ECS | Required | `SimWorld` (`#![forbid(unsafe_code)]`), generational `EntityId`, `PodComponent` (`#[repr(C, align(8))] + bytemuck::Pod`, `align <= 8`), `DirtyBitset` incremental tracking, `SimWorldView<'a>(&'a SimWorld)` $\rightarrow$ `PresentationWorld::sync_from_sim` one-way read-only firewall. |
| **`nomos_world_ir`** | `crates/nomos_world_ir` | Relational Scene & Asset IR | Required | `PrefabRef("cas://...")` differential overrides, `PlacementExpr` relational solver (`BevGrid`, `SnapToSocket`, `OnFloor`, `OnTopOf`, `FlushAgainst`, `Facing`, `KeepClearWalkway`) $\rightarrow$ `.resolved.ron`, plus 2026 Neuro-Symbolic `asset_spec.ron` contracts (`AssetSpecDocument`, `AssetPipelineRoute`, `RiggingProfile`, `MicroSurfaceTier`, `StyleBibleProfile`, `validate_asset_spec`). |
| **`nomos_wasm_host`** | `crates/nomos_wasm_host` | Host WASM Runtime | Host | Host-inverted `wasmtime::Memory` 32-bit linear POD SoA pages (with Guard Pages), `plan_schema_migration` / `migrate_soa_column` zero-crash column auto-migrator, `Winch` + `EpochInterruptionPolicy` `<0.5s` lossless hot-reload, `WasmParityRunner`. |
| **`nomos_physics`** | `crates/nomos_physics` | Deterministic Physics | Required | `oxijolt` (`JPH_CROSS_PLATFORM_DETERMINISTIC` + `JPH_DOUBLE_PRECISION`), deterministic `(HitFraction, BodyID)` query sorting, bit-exact `save_rollback_state` / `restore_rollback_state`, `parity::run_1000_tick_parity_scenario`. |
| **`nomos_character`** | `crates/nomos_character` | KCC & Cameras | Required | `JoltKccWorld` (`CharacterVirtual` kinematic character controller with slope/step-up), 4 universal camera rigs (`FirstPersonRig`, `OverTheShoulderRig` spring-arm anti-clipping, tactical top-down, free-flight). |
| **`nomos_net`** | `crates/nomos_net` | Dual-Mode Net & CaMeL AI | Required | `NetMode::{ServerAuthoritative, DeterministicReplay}`, `WeakNetSimulator` (`120ms RTT + 3% loss`), Jolt prediction rollback, remote interpolation, 250ms hitbox lag compensation, anti-DMA-wallhack `AntiWallhackAoiFilter`, `udp_transport` (`NMN2 v2` binary `<=1400B` MTU codec + live OS `UdpSocket` loopback co-op runner), `MidMatchSnapshot`, `T+30` `WorldPatchTransaction`, plus `RuntimeAiDirector` (DeepMind `CaMeL` 4 gates, `<15MB` `CausalMemoryLedger`, `<15ms` `nomos_nav` CoW poison check + `0ms` fallback, `VramBudgetArbiter`, `TokenFrameThrottler`, `run_camel_director_security_audit`). |
| **`nomos_rhi`** | `crates/nomos_rhi` | Unified Shader & `<8k` RHI | Host / WebGPU | Slang `Compute + Inline RayQuery` & `IMaterialFetch` tri-track compiler (MSL / WGSL / SPIR-V `0x07230203`), Global-Barrier `RenderGraphBuilder`, macOS Metal 4/3 + Windows/Linux **Vulkan 1.4** (`VulkanRayTracingBackend`, 6 concrete frontier modes: `rayquery`/`clas`/`mesh-hybrid`/`mesh-clas`/`ser`/`ser-clas`, Multi-Cluster BLAS, `VK_NV_cooperative_matrix2`/`VK_NV_cooperative_vector`/`VK_NV_ray_tracing_linear_swept_spheres` probing, `StreamlineDlss4Rr`, `NrdReblurFsr4`) + `wgpu` WebGPU track, `64v/124t` Meshlets + **2D Hilbert-continuous `generate_morton_subdivided_grid_mesh`** (`6.84x` tighter CLAS AABB) + `30m` `ClusterBlasPool` + `AstcSvtRingPool`, `RayQueryGiSolver` + roof-cutaway `0.0` sun-leak proof, `<25MB` `distill_scene_to_webgpu_bundle`, and Phase 5 gain plugins. |
| **`nomos_anim`** | `crates/nomos_anim` | Skeletal & Facial Anim | Required | Skeletal blending, IK, deterministic CPU `MotionMatchingDatabase` (`.animgraph.ron`), 52-channel `FacialBlendshapeWeights` (ARKit / Audio2Face-3D), and Presentation-domain `SpringBoneChain`. |
| **`nomos_sequencer`** | `crates/nomos_sequencer` | Timeline & Cutscenes | Required | Deterministic multi-track cutscene/dialogue orchestrator (`TimelineDocument`, `TimelinePlayer`, `.timeline.ron`) with exact tick cues and lossless scrub/rewind. |
| **`nomos_ui`** | `crates/nomos_ui` | Game UI | Required | `taffy` Flexbox/Grid layout + incremental CJK SDF glyph atlas + gamepad/keyboard focus navigation tree (`.ui.ron`) + `evaluate_ui_som` overflow/focus checks. |
| **`nomos_audio`** | `crates/nomos_audio` | Spatial Audio | Required | Deterministic audio bus graph (`.audio_bus.ron`) + Jolt BVH acoustic occlusion & diffraction / Steam Audio (`audionimbus`) integration contracts. |
| **`nomos_input`** | `crates/nomos_input` | Deterministic Input | Required | `.input.ron` `ActionMap` bindings and `120ms` pre-buffered quantized input frames for deterministic simulation/networking. |
| **`nomos_nav`** | `crates/nomos_nav` | NavMesh & Crowd | Required | Pure-Rust voxel navmesh, `DynamicTileCache` (`<2ms` dynamic obstacles), crowd steering, and `<15ms` page-level CoW corridor poison verification for Runtime AI Director curtain checks. |
| **`nomos_save`** | `crates/nomos_save` | Streaming, Save & TimeTravel | Required | `StreamingChunkManager` anti-fallthrough `PhysicsReadinessGate`, `SaveMigrationRegistry` (BLAKE3-verified chained `v1 -> v3` RON migrations), and `TimeTravelRecorder` bounded keyframe + bit-exact tick scrubber + `truncate_after` branched replay. |
| **`nomos_mcp`** | `crates/nomos_mcp` | AI Visual Grounding & QC | Host Tool | 4-in-1 `3D-SoM` (`inspect_scene`), `UI-SoM` (`inspect_ui`), Spacebar pause raycast selection anchor bridge, and 3-stage headless `StudioQcGate` (`evaluate_studio_qc`, `run_builtin_studio_qc_self_test`, `studio_qc_turntable.png`). |
| **`nomos_cli`** | `crates/nomos_cli` | Unified Engine CLI (`nomos`) | Host Binary | `nomos doctor` (**13/13** self-checks incl. live Metal 4 / Vulkan 1.4 RT), `info`, `resolve`, `parity`, `dev`, `inspect`, `play`, `rt-probe`, `cook`, `serve`, `qc`, `net-range`, `net-probe`. Zero Cargo dependency on `cartridges/*`. |
| **`cartridge_tactical_stealth`** | `cartridges/tactical_stealth` | Genre Cartridge #1 | Required | First-party benchmark *《清河寨：1122》* **3-mission campaign** (`m01_qinghe_relay`, `m02_watchtower_ambush`, `m03_granary_extraction`): relational `.ron` scenes, `CampaignState` cross-mission L2 ammo conservation (`30->29->28->27`), tactical vision-interlock graph, roof-cutaway dual masks, 4D Space-Time A*, and 64x Monte Carlo calibration. |
| **`cartridge_fps_showcase`** | `cartridges/fps_showcase` | Genre Cartridge #2 | Required | Cross-perspective generalization proof: 5,000km LWC 10cm close-up firearm inspection (`m16_carbine.asset_spec.ron` + `FirstPersonRig`), 52-blendshape `.timeline.ron` dialogue cutscene, quadruped warhorse gallop (`song_warhorse.asset_spec.ron` + `MotionMatchingDatabase` + `JoltKccWorld` + `OverTheShoulderRig` + Presentation `SpringBoneChain`), and `fps_hud.ui.ron` UI-SoM check. |

---

## 2. Phase 2–5 Production Contracts & Subsystems Quick Reference

### A. 2026 Neuro-Symbolic Asset Compiler (`asset_spec.ron` & `StudioQcGate`)
- **`nomos_world_ir::asset_spec`**: Every industrial 3D asset declares an `AssetSpecDocument` (`AssetPipelineRoute`, `RiggingProfile`, `MicroSurfaceTier` including `CloseUp10Cm8K`, `JointAxisConstraint`, `SemanticSocket`s, `StyleBibleProfile`) validated deterministically via `validate_asset_spec` before CAS admission.
- **`nomos_mcp::studio_qc` (`nomos qc`)**: Headless 3-stage `StudioQcGate`:
  1. **Stage 1 (`MetricCollisionContractReport`)**: Micrometer AABB deviation, closed 2-manifold watertight edge pairing, socket hull containment, and walkway clearance.
  2. **Stage 2 (`ExtremePoseDeformationReport`)**: 8 azimuthal camera angles (`0°..315°` via `DetMath`) across extreme poses verifying skinning weights, edge stretch/compression bounds, and zero degenerate triangles.
  3. **Stage 3 (`TurntableGrazingPbrReport`)**: De-lighted albedo luminance bounds, Style Bible roughness/metallic compliance, 3-lighting grazing turntable (`OvercastNeutral`, `TwilightRim`, `HarshNoonGrazing`), emitting `studio_qc_turntable.png` and deterministic `report_blake3`.

### B. Tri-Track RHI: RayQuery GI, Vulkan 1.4, WebGPU `<25MB` Distiller & Phase 5 Gain Plugins
- **Compute + Inline RayQuery GI (`nomos_rhi::rayquery_gi`, `shaders/rayquery_gi.slang`)**:
  - `SlangCompiler::compile_compute_tri_track` compiles `cs_restir_gi` to MSL, WGSL, and validated SPIR-V (`SPIRV_MAGIC == 0x0723_0203`).
  - Roof cutaways MUST use `GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK` (`0b0010`): invisible to primary camera rays (`PRIMARY_VISIBLE`), solid to GI/shadow rays (`0.0` indoor direct sun light leak).
  - Tier-A L2 `WorldSpaceSpatialHashSh` + Tier-S `NeuralRadianceCacheConfig` (`<= 64 MiB` hard cap) + 6-buffer `TemporalReconstructionBridgeFrame` (`MetalFxUnifiedDenoiser`, `StreamlineDlss4Rr`, `NrdReblurFsr4`).
- **Windows Vulkan 1.4 Flagship Track (`nomos_rhi::backend_vulkan`)**:
  - `Vulkan14BackendDescriptor` binds `VK_KHR_ray_query`, `VK_EXT_descriptor_buffer`, `VK_EXT_mesh_shader`, `VK_NV_cluster_acceleration_structure` (`ClasBuildBatch`), `VK_KHR_synchronization2` (`VulkanGlobalBarrierRecorder`), and verified SPIR-V modules.
- **WebGPU `<25 MiB` Instant-Play Distiller (`nomos_rhi::distill`, `nomos cook`)**:
  - `distill_scene_to_webgpu_bundle` bakes `probes.sh.bin` (L2 SH), `meshlets.bin` (`64v/124t` + `LockBorder` + normal cones), `atlas.ktx2` (Khronos KTX2 BasisLZ header), `scene.resolved.ron`, optional `.wasm` guest, `index.html`, and `manifest.json`, rejecting any bundle exceeding `WEBGPU_MAX_BUNDLE_BYTES` (`25 MiB`).
- **Phase 5 Optional Non-Blocking Gain Plugins (`nomos_rhi::plugins`)**:
  - **`Relightable2dgsHorizonSpec` + `ProxyHorizonMeshDescriptor`**: Strictly horizon-only (`min_splat_distance_m >= MIN_HORIZON_DISTANCE_M = 100.0 m`) backed by a proxy horizon mesh, L2 SH dynamic relighting coefficients, hard VRAM cap (`<= 128 MiB`), and deterministic `descriptor_blake3`. Near-field (`< 100 m`) splats are rejected.
  - **`NeuralTextureCompressionPlugin` (`NTC` / `Neural Materials`)**: Tier-S opt-in ONLY on `RhiVramTier::Pc16GbPlusDgpu` (`>= 16GB dGPU`) and `RhiVramTier::Mac24GbPlusUma` (`>= 24GB UMA`). Strictly locked to `0 MB` (`RhiError::BudgetExceeded { limit_bytes: 0 }`, non-blocking fallback to standard BC7/ASTC) on 8GB PC, WebGPU, Mobile, 12GB dGPU, and 16GB UMA.

### C. Dual-Mode Weak-Net Co-op (`nomos net-range`) & DeepMind `CaMeL` Runtime AI Director
- **Weak-Net Co-op Range (`nomos_net::weak_net`)**: `run_weak_net_coop_range_scenario` verifies `120ms RTT + 3% packet loss` 2-player co-op (`Udp` + `WebTransport`) with `JoltPhysicsWorld` prediction rollback, `RemoteInterpolationBuffer`, `250ms` hitbox lag compensation, zero occluded-enemy coordinate leaks (`AntiWallhackAoiFilter`), `MidMatchSnapshot` late join, frame-aligned `T+30` `WorldPatchTransaction`, and bit-exact `NetMode::DeterministicReplay`.
- **DeepMind `CaMeL` 4-Gate Runtime AI Director (`nomos_net::director`)**:
  1. **Gate 1 (Control/Data Firewall)**: Privileged planner accepts ONLY strongly typed ECS telemetry (`PrivilegedDirectorTelemetry`), never raw player text.
  2. **Gate 2 (`CapabilityMask -> ConstrainedGrammarMask`)**: Masks forbidden action logits to `-inf` at decode time; blocks prompt-injection escalations (`GRANT_AMMO`, `SET_INVINCIBLE`, `SPAWN_BOSS`).
  3. **Gate 3 (`CausalMemoryLedger`)**: Sanitized 3-layer causal fact store strictly capped at `<= 15 MiB` (`MAX_CAUSAL_MEMORY_BYTES`), rejecting raw player chat strings.
  4. **Gate 4 (`<15ms` CoW Poison Check & `0ms` Fallback)**: Validates candidate patches against L2 conservation rules, room anti-DoS token buckets, and `<15ms` `nomos_nav::DynamicTileCache` page-level CoW corridor checks without mutating base navigation state.
  - **5-Tier `VramBudgetArbiter` + `TokenFrameThrottler`**: Locks 8GB dGPU / WebGPU / Mobile to `0 MB` local LLM, caps 12GB dGPU / 16GB UMA at `2200 MB`, caps 16GB+ dGPU / 24GB+ UMA at `6144 MB` with `MicroChunkedPrefill`, and enforces `1 Token/Frame <= 1.5ms` (`MAX_FRAME_DECODE_BUDGET_US = 1500`).

### D. Streaming Anti-Fallthrough Gate, Chained Save Migrations & Time-Travel Debugging (`nomos_save`)
- **`StreamingChunkManager`**: Advances 64m `CellId` chunks through `Unloaded -> StreamingCollisionPayload -> ColliderArmedReady -> ActiveSimulation`; holds entities crossing into unloaded/unarmed cells in kinematic stasis (`!allows_gravity_step()`) to prevent fall-through.
- **`SaveMigrationRegistry`**: Verifies `SaveSnapshotHeader` BLAKE3 prior to deserialization, executes deterministic single-hop (`v -> v + 1`) upgrades (e.g. `v1 -> v2 -> v3`) over `BTreeMap`-ordered RON payloads, and re-stamps upgraded BLAKE3 digests.
- **`TimeTravelRecorder`**: Records bounded `SimWorld` keyframes + per-tick input streams and reconstructs any prior tick via `scrub_to_tick`, asserting bit-exact `SimWorld::state_hash_blake3()` parity.

---

## 3. Development & Cross-Platform Determinism SOP

Follow this 5-step procedure whenever adding or modifying engine subsystems or cartridge gameplay:

### Step 1: Classify Domain Ownership Before Writing Types
1. **Is it genre-specific?** Put it in `cartridges/<genre>` (never in `crates/nomos_*`). If the engine needs an extension point, define a genre-agnostic trait or `GenerativeSlot` contract in `crates/nomos_*`.
2. **Does gameplay outcome, physics, AI, or network state depend on it?** It belongs in `SimWorld` (strictly L1 deterministic).
3. **Is it purely visual/auditory secondary polish (particles, debris, cloth/mane/tail `SpringBoneChain`, camera interpolation, reverb)?** It belongs in `PresentationWorld`, consuming `&SimWorldView<'_>` read-only.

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

- Use fixed-width primitives (`i64`, `u64`, `i32`, `u32`, `i16`, `u16`, `u8`) with explicit `_pad: [u8; N]` bytes (zero implicit padding).
- Replace `bool` with `u8` (`0`/`1`) and Rust `enum` with explicit integer newtypes inside POD components.

### Step 3: Perform Spatial Math in `WorldPos` & Author Scenes with `PlacementExpr`
- Keep all simulation positions in `WorldPos(glam::I64Vec3)` (`1_000_000` units = `1.0 m`).
- Convert to `f32` **only** via `WorldPos::camera_relative_meters_f32` / `camera_relative_transform_f32` (`i128` camera-relative subtraction first — proven `<0.1 mm` jitter-free at `5,000 km` in `cartridge_fps_showcase`).
- Author `.ron` entities using `PrefabRef("cas://...")` + `PlacementExpr` constraints (never raw quaternions).

### Step 4: Guard Formal Verification & Property Testing Budgets
- **L0 `Kani` (`--timeout 20s`)**: Restrict `#[cfg(kani)]` proofs strictly to the **4 pure integer / finite-state kernels**:
  1. `WorldPos` / `CellId` integer arithmetic & overflow bounds
  2. `nomos_ecs` generational `EntityId` allocator & slot recycling
  3. `nomos_rhi` RenderGraph barrier state machine
  4. Binary / snapshot frame header decoders
  *(Never pass `f32` matrices into `Kani`; cover float math with `proptest`.)*
- **L2 Domain Conservation**: Add deterministic invariant assertions and `proptest` suites for cartridge state transitions (e.g., monotonic ammo depletion).

### Step 5: Run the Full Mandatory Verification Gate
Before finishing any task, execute all commands below and verify zero errors and zero warnings:

```bash
# Clean external APFS/exFAT AppleDouble metadata files on macOS if applicable
dot_clean -m /Volumes/ORICO/project/nomos

# 1. Unit & contract tests across all 17+2 workspace members (+ tools)
cargo test --workspace

# 2. L1 static lint gate (checks disallowed HashMap/Instant/unsafe/raw trig & all clippy warnings)
cargo clippy --workspace --all-targets -- -D warnings

# 3. Cross-compile all 13 deterministic crates & BOTH pluggable cartridges to 32-bit WASM
cargo check \
  -p nomos_core -p nomos_ecs -p nomos_world_ir -p nomos_physics \
  -p nomos_character -p nomos_net -p nomos_input -p nomos_ui \
  -p nomos_audio -p nomos_nav -p nomos_anim -p nomos_sequencer -p nomos_save \
  -p cartridge_tactical_stealth -p cartridge_fps_showcase \
  --target wasm32-unknown-unknown

# 4. Run full CLI diagnostics & Phase 2-5 end-to-end gates
cargo run -p nomos_cli -- doctor      # Verify ALL 13/13 SELF-CHECKS PASSED
cargo run -p nomos_cli -- cook        # Verify <25 MiB WebGPU bundle
cargo run -p nomos_cli -- serve       # Serve WebGPU bundle on http://127.0.0.1:8080
cargo run -p nomos_cli -- qc          # Verify 3/3 Studio QC stages & studio_qc_turntable.png
cargo run -p nomos_cli -- rt-probe    # Verify Metal 4 / Vulkan 1.4 HW RT & zero light-leak cutaway
cargo run -p nomos_cli -- net-range   # Verify 120ms/3% weak-net + CaMeL 4-gate security audit
cargo run -p nomos_cli -- net-probe   # Verify live OS loopback UDP NMN2 v2 & wire/RAM anti-wallhack
cargo run -p nomos_player -- --smoke-living-world  # F6/F7 v1->v3, F8 rewind, F9 CaMeL T+30
cargo run -p nomos_player -- --smoke-campaign      # M01->M02->M03 campaign + ammo conservation + cutaway
```

---

## 4. Common Anti-Patterns vs. Nomos Canonical Patterns

| # | Anti-Pattern (FORBIDDEN) | Why It Fails | Nomos Canonical Pattern |
| :-: | :--- | :--- | :--- |
| 1 | `Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32)` on absolute `WorldPos` | Catastrophic precision jitter beyond a few kilometers (`f32` has only 24-bit mantissa) | Subtract `camera_origin` in `i128` micrometers first via `camera_relative_*_f32` (`<0.1 mm` precision even at `5,000 km`) |
| 2 | Hand-writing `rotation: (0.0, 0.7071, 0.0, 0.7071)` or arbitrary mid-air coords in `entities.ron` | Unnormalized quaternion bugs, floating/intersecting props, `<45%` first-pass LLM placement accuracy | Use `PrefabRef("cas://...")` overrides + `PlacementExpr` (`OnFloor`, `SnapToSocket`, `FlushAgainst`, `Facing`) solved to `.resolved.ron` |
| 3 | `PresentationWorld` taking `&mut SimWorld` or writing spring-bone/ragdoll results back into gameplay | Destroys Native vs WASM bit-exact replay & causes multiplayer desyncs | Pass read-only `&SimWorldView<'_>` into `PresentationWorld::sync_from_sim` |
| 4 | Importing `cartridge_tactical_stealth` or `cartridge_fps_showcase` inside any `crates/nomos_*` crate | Pollutes universal engine kernel with genre logic and creates cyclic coupling | Keep `crates/nomos_*` 100% genre-agnostic; CLI default paths are runtime strings only, never Cargo deps |
| 5 | `std::collections::HashMap` or `HashSet` in `SimWorld` or cartridges | Per-process random SipHash seeds randomize iteration order and break BLAKE3 state hash parity | Use `std::collections::{BTreeMap, BTreeSet}`, sorted `Vec`, or generational arena indices |
| 6 | `Instant::now()` or `SystemTime::now()` in gameplay/simulation systems | Non-deterministic wall-clock jitter across machines and replays | Drive all simulation timing from `nomos_core::Tick(pub u64)` fixed-timestep deltas |
| 7 | Raw `f32::sin()`, `f32::cos()`, `f32::atan2()` or enabling hardware FMA contraction | CPU/OS/WASM ULP drift diverges simulation trajectories within hundreds of frames | Use `nomos_core::math::DetMath` (`libm`) and keep `-fp-contract=off` in `.cargo/config.toml` |
| 8 | Putting `usize`, `&T`, `bool`, `Vec<T>`, or `String` inside a `PodComponent` | Pointer size mismatch (64-bit host vs 32-bit WASM), heap aliasing UB, and hot-reload crashes | Use fixed-width POD scalars (`u64`, `u32`, `i32`, `u8`) + explicit padding under `#[repr(C, align(8))]` |
| 9 | Feeding `f32` camera/transform matrices into `Kani` symbolic proofs | SAT/CBMC floating-point bit-blasting stalls and times out | Restrict `Kani` (`--timeout 20s`) to the 4 integer/FSM cores; verify float matrices with `proptest` |
| 10 | Passing raw player chat/text into the privileged Runtime AI Director | Prompt injection exploits spawning items, breaking quests, or soft-locking levels | Enforce DeepMind `CaMeL` 4 gates: typed ECS telemetry only, `CapabilityMask` grammar masking, `<15MB` sanitized causal memory, `<15ms` CoW `nomos_nav` check |
| 11 | Placing `Relightable 2DGS` splats `< 100 m` from the player or enabling `NTC`/local LLM on 8GB/WebGPU/Mobile | Near-field pop-in/ghosting, RT/SVT OOM crashes, or breaking the `<25 MiB` WebGPU budget | Restrict `Relightable2dgsHorizonSpec` strictly to `>= 100 m` skyline with `ProxyHorizonMeshDescriptor`; gate `NeuralTextureCompressionPlugin` & local LLM via tier arbiters (`0 MB` on 8GB/WebGPU/Mobile) |
| 12 | Stepping entity gravity across a 64m `CellId` boundary before target cell collision is armed | Entities fall through unloaded terrain chunks during streaming transitions | Query `StreamingChunkManager::evaluate_entity_gravity_gate` and hold entity in kinematic stasis until `ActiveSimulation` |
