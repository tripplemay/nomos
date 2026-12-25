# Nomos（矩度引擎）

[![Open In Colab — Free NVIDIA T4/L4 Vulkan 1.4 HW RT](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb)

> *“不以规矩，不能成方圆；先立天律，而后万物生。”*

**一键免费实机体验 NVIDIA T4/L4 硬件 Vulkan 1.4 光追**：点击上方 **Open In Colab** 徽章或直接打开 <https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb>（选择 `Runtime -> Change runtime type -> T4 GPU (免费) / L4 GPU (Pro)`，**勿选无光追核心的 A100/H100**）。

**Nomos（矩度）** 是一款基于 **Rust + Slang** 构建的通用次世代 **AI-Native 3D 游戏引擎**。引擎以**微米定点大世界坐标**与**双域比特级确定性微内核**为基石，原生支持任意镜头视角（10cm 贴脸 FPS、越肩 3A 动作、俯仰立体战术、自由飞行）、单机与服务器权威多人联机同源运行，并完成 **macOS (Metal 4/3)**、**Windows (Vulkan 1.4)** 旗舰光追双端与 **WebGPU（`<25MB` 即点即玩同源蒸馏）** 三端交付闭环。

仓库内置 **17 个通用微内核 Crates + 2 个可插拔跨品类试金石卡带**：
1. **《清河寨：1122》**（`cartridges/tactical_stealth`，包名 `cartridge_tactical_stealth`）：写实立体箱庭实时战术潜行、视野互锁图、屋顶剖面无漏光与军工经营卡带；
2. **FPS / 越肩跨视角技术验证切片**（`cartridges/fps_showcase`，包名 `cartridge_fps_showcase`）：5,000km LWC 10cm 贴脸枪械检视、52-Blendshape `.timeline.ron` 对话过场与四足战马 `MotionMatching + KCC` 奔跑切片。

两张卡带严格单向依赖 `crates/nomos_*`，确保引擎微内核保持 **100% 零品类耦合与零反向依赖**。

---

## v2.0 全阶段里程碑交付总览（Phases 0–5, M1–M15 已全部达成）

| 阶段 | 里程碑 | 状态 | 核心交付与实证成果 |
| :---: | :---: | :---: | :--- |
| **Phase 0** | Week 1 点火 | **DELIVERED** | `WorldPos(I64Vec3)` + `i128` LWC 转换、`SimWorld -> PresentationWorld` 单向防火墙、L0/L1 确定性门禁、Slang `IMaterialFetch` Metal+WebGPU 双轨首帧、宿主 `wasmtime::Memory` 倒置 SoA + Schema Diff + `Winch/Epoch`、4 合 1 `3D-SoM` / `UI-SoM` 与射线框选桥。 |
| **Phase 1** | M1–M3 | **DELIVERED** | 17 微内核运行底座全面贯通（`oxijolt` 双精度确定性物理、`CharacterVirtual` KCC 与四类相机、`nomos_anim`/`nomos_sequencer`/`nomos_ui`/`nomos_audio`/`nomos_input`/`nomos_nav`）、Native ARM64 vs `wasm32` 千帧 BLAKE3 100% 对拍（`nomos parity`）、`<500ms` 热重载（`nomos dev`）及 1 号卡带《清河寨：1122》白盒与 L2 64x 蒙特卡洛定级。 |
| **Phase 2** | M4–M6 | **DELIVERED** | macOS Metal 4/3 微多边形与内联光追管线（`64v/124t` Meshlets + `LockBorder` + `30m` 簇 BLAS + `ASTC SVT` 环形池 + `MTLResidencySet` + `Compute + Inline RayQuery` `ReSTIR DI / 1–2 跳 PT` + `WorldSpaceSpatialHashSh` + `<=64MB` Tier-S `NRC` + 屋顶剖面 `0.0` 日光漏光 + 6-Buffer `TemporalReconstructionBridge` / `MetalFX Unified Denoiser`）及 `<25MB` 同源 WebGPU 蒸馏器（`nomos cook`）。 |
| **Phase 3** | M7–M9 | **DELIVERED** | Windows **Vulkan 1.4** 旗舰轨道（`VK_KHR_ray_query`、`VK_EXT_descriptor_buffer`、`VK_EXT_mesh_shader`、`VK_NV_cluster_acceleration_structure` `CLAS`、`VK_KHR_synchronization2`、SPIR-V `0x07230203` 校验、`DLSS 4 RR + MFG` / `NRD ReBLUR + FSR 4`）、Steam Audio 声学遮挡衍射接口、以及 `120ms RTT + 3% 丢包` 弱网双人联机靶场（Jolt 回滚、250ms 延迟补偿、隔墙 `0` 坐标泄露防 DMA 透视 AOI、中途秒进快照、`T+30` 原子补丁与 `DeterministicReplay` 比特级回放，`nomos net-range`）。 |
| **Phase 4** | M10–M12 | **DELIVERED** | 2026 神经符号 3D 资产契约 `asset_spec.ron`（`validate_asset_spec`）、3 阶段无头审片室质检门禁 `StudioQcGate`（微米水密/Socket 合约、8 方位极端姿态蒙皮拉伸检查、3 光照掠射角 PBR 转盘与 `studio_qc_turntable.png` 输出，`nomos qc`），以及 2 号跨视角标杆卡带 `cartridge_fps_showcase`。 |
| **Phase 5** | M13–M15 | **DELIVERED** | 服务端权威运行期 AI 导演（DeepMind `CaMeL` 四闸防注入、`<15MB` 三层因果记忆账本、`<15ms` `nomos_nav` 页式 CoW 验毒 + `0ms` 离线降级、五档显存仲裁 `1 Token/帧 <= 1.5ms`）、非阻塞可选增益插件（`>=100m` 天际线 `Relightable 2DGS` + 代理底网、Tier-S `NTC` / `Neural Materials` 在 8GB/WebGPU/移动端硬锁 `0 MB`）、流式防坠落 `StreamingChunkManager`、存档 `v1 -> v3` 链式迁移器、`TimeTravelRecorder` 比特级回溯、**实时 Living-World (`F6–F9`) + 三关《清河寨：1122》战役 (`M01–M03`) + 真实 OS Loopback UDP 联机 (`nomos net-probe`) + `13/13` `nomos doctor` 全栈自检与开源 `SKILL.md` 开发者生态**。 |

---

## `17 + 2` 微内核与可插拔卡带架构表

**依赖铁律**：`cartridges/*` $\rightarrow$ `crates/nomos_*`（严格单向 DAG，`crates/nomos_*` 绝对禁止反向依赖任何卡带或 `tools/*`）。

| # | 包名 / Crate | 路径 | 层次 | WASM32 | 核心职责与标志性契约 |
| :-: | :--- | :--- | :--- | :-: | :--- |
| 01 | **`nomos_core`** | `crates/nomos_core` | 微内核 | 必过 | `WorldPos(I64Vec3)`（1 μm 右手系 `+Y` Up, `-Z` Forward）、`CellId`（`div_euclid(64m)`）、`i128` 相机相对矩阵、`Tick(u64)`、`DetMath`（`libm`）、`Kani` 整数证明。 |
| 02 | **`nomos_ecs`** | `crates/nomos_ecs` | 微内核 | 必过 | `SimWorld`（`#![forbid(unsafe_code)]`）、世代 `EntityId`、`PodComponent`（`#[repr(C, align(8))]`）、`DirtyBitset`、`SimWorldView` $\rightarrow$ `PresentationWorld` 单向只读防火墙。 |
| 03 | **`nomos_world_ir`** | `crates/nomos_world_ir` | 微内核 | 必过 | `PrefabRef("cas://...")` 差分覆写、`PlacementExpr` 关系空间约束 `<15ms` 求解 $\rightarrow$ `.resolved.ron`、`asset_spec.ron` 资产编译契约校验（`validate_asset_spec`）。 |
| 04 | **`nomos_physics`** | `crates/nomos_physics` | 微内核 | 必过 | `oxijolt`（`JPH_CROSS_PLATFORM_DETERMINISTIC` + `JPH_DOUBLE_PRECISION`）刚体/胶囊体/射线确定性排序、回滚状态快照与千帧 Native vs WASM32 对拍场景。 |
| 05 | **`nomos_character`** | `crates/nomos_character` | 微内核 | 必过 | `JoltKccWorld`（`CharacterVirtual` KCC 上坡/越障）及 4 类通用相机（`FirstPersonRig`、`OverTheShoulderRig` 弹簧臂防穿墙、战术俯仰、自由飞行）。 |
| 06 | **`nomos_net`** | `crates/nomos_net` | 微内核 | 必过 | `NetMode::{ServerAuthoritative, DeterministicReplay}`、弱网仿真（`120ms/3%`）、预测回滚、250ms 延迟补偿、防 DMA 透视 AOI、`T+30` `WorldPatchTransaction`、DeepMind `CaMeL` 四闸运行期 AI 导演与五档显存仲裁。 |
| 07 | **`nomos_rhi`** | `crates/nomos_rhi` | 图形内核 | Host/Web | `<8,000` LoC 极薄 Global-Barrier RHI：Slang `IMaterialFetch` 三端编译（MSL/WGSL/SPIR-V `0x07230203`）、Metal 4/3 + Vulkan 1.4 (`CLAS`/`DLSS 4 RR`/`NRD`) + WebGPU `<25MB` 蒸馏器、`64v/124t` Meshlets、`RayQueryGiSolver` + 屋顶剖面零漏光、`Relightable 2DGS` 与 Tier-S `NTC` 插件契约。 |
| 08 | **`nomos_wasm_host`** | `crates/nomos_wasm_host` | 宿主运行时 | Host | 宿主倒置 `wasmtime::Memory` 32 位线性 POD SoA 页表、Schema Hash 列投影自动迁移、`Winch + Epoch Interruption` `<0.5s` 保状态热更与 `WasmParityRunner`。 |
| 09 | **`nomos_anim`** | `crates/nomos_anim` | 运行支柱 | 必过 | 骨骼分层混合、IK、CPU 确定性 `MotionMatchingDatabase`、52 通道 `FacialBlendshapeWeights`（ARKit / Audio2Face-3D）与表现域 `SpringBoneChain`。 |
| 10 | **`nomos_sequencer`** | `crates/nomos_sequencer` | 运行支柱 | 必过 | 多轨确定性过场与时间轴编排器（`.timeline.ron`、`TimelineDocument` / `TimelinePlayer`），支持任意 Tick 精确触发与无损回溯。 |
| 11 | **`nomos_ui`** | `crates/nomos_ui` | 运行支柱 | 必过 | `taffy` Flexbox/Grid 布局、增量 CJK SDF 字形图集、手柄/键盘焦点导航树（`.ui.ron`）与 `UI-SoM` 溢出/焦点可达性校验。 |
| 12 | **`nomos_audio`** | `crates/nomos_audio` | 运行支柱 | 必过 | 确定性音频总线（`.audio_bus.ron`）、物理声学遮挡/衍射与 Steam Audio (`audionimbus`) 路由契约。 |
| 13 | **`nomos_input`** | `crates/nomos_input` | 运行支柱 | 必过 | `.input.ron` `ActionMap` 映射与 `120ms` 预缓冲量化确定性输入帧队列。 |
| 14 | **`nomos_nav`** | `crates/nomos_nav` | 运行支柱 | 必过 | 确定性体素导航网格、`DynamicTileCache`（`<2ms` 动态障碍）、人群避障及 `<15ms` 页式 CoW 走廊连通性验毒沙箱。 |
| 15 | **`nomos_save`** | `crates/nomos_save` | 运行支柱 | 必过 | `StreamingChunkManager` 防坠落 `PhysicsReadinessGate`、`SaveMigrationRegistry`（BLAKE3 校验 + `v1 -> v3` 链式迁移）与 `TimeTravelRecorder` 比特级时间旅行调试器。 |
| 16 | **`nomos_mcp`** | `crates/nomos_mcp` | AI 视觉接地 | Host | 4 合 1 `3D-SoM`（`inspect_scene`）、`UI-SoM`（`inspect_ui`）、空格暂停射线框选锚点桥与 3 阶段无头审片室 `StudioQcGate`（`studio_qc_turntable.png`）。 |
| 17 | **`nomos_cli`** | `crates/nomos_cli` | 统一 CLI | Host | 二进制 `nomos`：整合 `doctor`（13 项自检）、`info`、`resolve`、`parity`、`dev`、`inspect`、`play`（原生 Metal/Vulkan 交互沙盒，支持 `--rt` / `T` 实时光追切换）、`rt-probe`（Metal 4 / Vulkan 1.4 六模式硬件光追与降噪基准）、`cook`、`serve`（本地 WebGPU 静态服务器）、`qc`、`net-range`、`net-probe`（真实 OS Loopback UDP 联机验证）。 |
| C1 | **`cartridge_tactical_stealth`** | `cartridges/tactical_stealth` | 标杆卡带 #1 | 必过 | 《清河寨：1122》完整三关战役（`m01_qinghe_relay` / `m02_watchtower_ambush` / `m03_granary_extraction`）：宋代飞檐/斗拱/正脊/石柱关系空间场景、视野互锁图、屋顶剖面双掩码、`CampaignState` 跨关 L2 弹药守恒（`30->29->28->27`）、4D 时空 A* 与 64x 蒙特卡洛定级。 |
| C2 | **`cartridge_fps_showcase`** | `cartridges/fps_showcase` | 标杆卡带 #2 | 必过 | 跨视角通用性切片：5,000km LWC 10cm 贴脸枪械检视（`asset_spec.ron`）、52 表情 `.timeline.ron` 对话过场、四足战马奔跑（`MotionMatching` + KCC + 弹簧臂 + 表现域 `SpringBoneChain`）与 `.ui.ron` HUD。 |

> 另含独立交叉编译 WASM32 访客模块 `tools/wasm_web_guest`（零宿主导入浏览器可玩运行时：清河寨 M01 + 5,000km FPS + 千帧对拍，供 `nomos cook` 优先自动挂载）与 `tools/wasm_parity_guest`（千帧对拍探针，供 `nomos parity` 与 `nomos cook` 兜底挂载）。

---

## `nomos` 统一命令行矩阵

| 命令 | 用法与默认参数 | 核心功能与输出产物 |
| :--- | :--- | :--- |
| **`nomos doctor`** | `cargo run -p nomos_cli -- doctor` | 执行全部 **13/13** 引擎微内核确定性、物理回滚、双轨渲染、WASM SoA、3D-SoM、RayQuery GI/Vulkan 1.4/2DGS/NTC、WebGPU `<25MB` 蒸馏、弱网/CaMeL AI、流式门禁/存档 v1->v3/时间旅行/Studio QC 与 **跨平台硬件光追 (`Hardware RT (Metal 4 / Vulkan 1.4) & Denoiser`)** 全栈自检。 |
| **`nomos info`** | `cargo run -p nomos_cli -- info` | 输出 Nomos v2.0 架构版本、微米坐标定律、双域防火墙、三端图形契约、Phase 5 增益插件与 17 微内核拓扑清单。 |
| **`nomos resolve`** | `cargo run -p nomos_cli -- resolve <scene_dir>` | 对目录式 `.ron` 场景执行关系空间约束确定性求解，写出并哈希校验 `scene.resolved.ron`。 |
| **`nomos parity`** | `cargo run -p nomos_cli -- parity [--wasm <p>] [--seed <n>]` | 运行 1,000-Tick Native ARM64 vs `wasm32`（Wasmtime Cranelift）双端物理+ECS BLAKE3 状态树逐比特对拍。 |
| **`nomos dev`** | `cargo run -p nomos_cli -- dev [--once \| --smoke-hot-reload]` | 启动 `<500ms` 实时 `.slang` / `.ron` 热重载 Metal + WebGPU 双轨渲染预览循环及自动化热更冒烟校验。 |
| **`nomos inspect`** | `cargo run -p nomos_cli -- inspect [--scene <dir>] [--out <dir>] [--size <WxH>]` | 生成 4 合 1 `3D-SoM` 诊断拼图（默认 `target/nomos_preview/som/som_4in1_panel.png`）与 `spatial_hypergraph.json`。 |
| **`nomos play`** | `cargo run -p nomos_cli -- play [--scene <dir>] [--size <WxH>] [--rt] [--smoke-window] [--capture-dir <dir>]` | 启动原生 Metal / Vulkan 通用零品类交互沙盒窗口：支持任意已求解 `.ron` 场景、`oxijolt` `CharacterVirtual` KCC、4 类通用相机（含越肩 Jolt 弹簧臂防穿墙）、`--rt`/`T` 实时切换硬件光追（macOS `RT:METAL-HW+FX` / Windows & Linux `RT:VK1.4-HW`）、屋顶剖面无漏光（硬件 TLAS BVH）、空格暂停 3D-SoM 射线锚点与 `<500ms` `.ron`/`.slang` 在线热重载。 |
| **`nomos rt-probe`** | `cargo run -p nomos_cli -- rt-probe [--scene <dir>] [--out <dir>] [--size <WxH>] [--frames <N>] [--allow-no-gpu]` | 在 macOS Apple Silicon (Metal 4 + `MTLFXTemporalDenoisedScaler`) 或 Windows/Linux GPU (真实 `ash` Vulkan 1.4 `VK_KHR_ray_query` + `VK_KHR_acceleration_structure` + Streamline/FSR 遥测) 上运行硬件光追与屋顶剖面零漏光探针，输出 `rt_noisy_1spp.png`、`rt_metalfx_denoised.png` / `rt_denoised.png` 与 `rt_cutaway_zero_leak.png`。 |
| **`nomos cook`** | `cargo run -p nomos_cli -- cook [--scene <dir>] [--out <dir>] [--wasm <path>]` | 运行同源 WebGPU `<25 MiB` 蒸馏管线（默认输出 `target/nomos_web_dist/`：`index.html`、`nomos_webgpu.js`、`pbr_basic.wgsl`、`scene.json`、`scene.resolved.ron`、`probes.sh.bin`、`meshlets.bin`、`atlas.ktx2`、`manifest.json` 及按优先级自动挂载的 `wasm_web_guest.wasm` / `wasm_parity_guest.wasm`），打印逐文件字节占比与 `bundle_blake3`。 |
| **`nomos serve`** | `cargo run -p nomos_cli -- serve [--dir <dir>] [--host <addr>] [--port <port>] [--open]` | 启动纯 Rust 零 `unsafe` 本地静态 WebGPU 服务器（默认 `http://127.0.0.1:8080/` 服务 `target/nomos_web_dist`），自动输出 `application/wasm` MIME 与 `COOP`/`COEP` 响应头，支持 Chrome/Safari 并行拉取及 `--open` 一键打开浏览器。 |
| **`nomos qc`** | `cargo run -p nomos_cli -- qc [--out <dir>]` | 运行 3 阶段无头审片室 `StudioQcGate` 自测，输出 Stage 1 水密/微米/Socket、Stage 2 8 相机极端姿态拉伸、Stage 3 3 光照掠射角 PBR 与 `target/nomos_preview/studio_qc/studio_qc_turntable.png`。 |
| **`nomos net-range`** | `cargo run -p nomos_cli -- net-range` | 同步运行 `120ms RTT + 3% 丢包` 双人联机靶场（回滚/250ms 延迟补偿/零隔墙泄露/`T+30`/回放）与 DeepMind `CaMeL` 四闸安全+五档显存审计。 |
| **`nomos net-probe`** | `cargo run -p nomos_cli -- net-probe` | 运行真实 OS Loopback `UdpSocket` `NMN2 v2` 二进制分帧（`<=1400B` MTU、4B BLAKE3 防篡改）、防透视电报级/内存级零坐标泄露（扫描 ASCII 与 8B LE 微米字节）、中途分片秒进与 `T+30` 权威激活验证。 |

---

## macOS 原生 Metal 可玩交互窗口（Native Interactive Window）

Nomos 提供两条零 `unsafe`（`winit 0.30` + `wgpu` Metal 交换链 + GPU Alpha 合成 2D HUD）的 macOS 原生实时渲染与交互入口，均支持实时 `<500ms` `.ron` / `.slang` 在线热重载与空格暂停 `3D-SoM` 导演射线框选桥（写出 `target/nomos_preview/director_anchor.json`）：

### 1. 完整可玩卡带窗口：`nomos_player`（`tools/nomos_player`）

```bash
# 默认启动《清河寨：1122》Mission 01 实时战术潜行（20Hz 权威步进 + 60fps Metal + 墙体裁剪 3D 视野锥）
cargo run -p nomos_player

# 指定战役关卡（M01 清河驿夜袭 / M02 望楼伏击 / M03 粮仓撤离，每关 <2.1 MiB WebGPU 可蒸馏且 3D-SoM 0 异常）
cargo run -p nomos_player -- --mission 2
cargo run -p nomos_player -- --mission 3

# 启动 5,000 km LWC 跨视角技术切片（10cm 贴脸枪械检视 + Tab 切换四足战马奔跑）
cargo run -p nomos_player -- --cartridge fps

# 可选窗口分辨率与三大无头/实窗自动化冒烟验收
cargo run -p nomos_player -- --size 1280x720
cargo run -p nomos_player -- --smoke-window [--capture-dir target/nomos_preview/window_smoke]
cargo run -p nomos_player -- --smoke-living-world   # 验证 F6/F7 v1->v3 存档、F8 回溯、F9 CaMeL T+30 动态掩体（4 PNG）
cargo run -p nomos_player -- --smoke-campaign       # 验证 M01->M02->M03 连贯通关与弹药守恒 30->27 + 剖面（4 PNG）
```

### 2. 通用引擎交互沙盒：`nomos play`（`crates/nomos_cli`，零卡带反向依赖）

```bash
# 加载任意已求解 .ron 场景（默认清河驿夜袭场景），在原生 Metal 窗口中实时漫游与审查
cargo run -p nomos_cli -- play
cargo run -p nomos_cli -- play --scene cartridges/tactical_stealth/scenes/m01_qinghe_relay --size 1280x720

# 原生实窗自动化冒烟验收（驱动 KCC + 4 相机 + 屋顶剖面 + 空格射线锚点，输出 nomos_play_smoke.png）
cargo run -p nomos_cli -- play --smoke-window [--capture-dir target/nomos_preview/play_smoke]
```

### 3. 原生交互窗口键位对照表

| 按键 / 鼠标 | 适用模式 | 功能说明 |
| :--- | :---: | :--- |
| **`W` / `A` / `S` / `D`** | 通用 | 沿当前相机朝向移动角色（`nomos play` 驱动真实 `oxijolt` `CharacterVirtual` KCC；`nomos_player` 驱动《清河寨》侦察兵或 6-DoF 自由飞行） |
| **`Shift`** | `nomos play` | 按住冲刺（自由飞行模式中加速飞行） |
| **`C`** | 通用 | 切换蹲伏潜行姿态（降低角色轮廓高度与移动速度） |
| **`E`** | `nomos_player` / 自由飞行 | 《清河寨》：`<= 2.2m` 静默近战制服（消耗 `0` 弹药）；自由飞行模式：上升（`Q` 下降） |
| **`F`（与 `G` / `Tab` / `H`）** | `nomos_player` | 《清河寨》：`F` 发射消音步枪（严格守恒 L2 弹药并绘制弹道曳光）、`H` 重置任务；FPS 切片：`F`/`G` 拉动枪械拉机柄（`0..78mm`）、`Tab` 切换枪械检视与四足战马奔跑 |
| **`R`** | 通用 | 实时切换**屋顶剖面无漏光模式（`ROOF_CUTAWAY_NO_LEAK`）**，隐藏屋顶层并将高建筑剖切至 `2.6m` 琥珀色剖面边沿；在硬件光追模式下自动注入硬件 TLAS `0b10` 屋顶遮挡体确保室内零漏光 |
| **`T`** | 通用（macOS / Win / Linux） | 实时切换 **Raster PBR** 与硬件光追（macOS：`RT:METAL-HW+FX`；Windows/Linux：`RT:VK1.4-HW` / `RT:VK1.4-NV` / `RT:VK1.4-AMD`），切换时自动重置时域历史缓冲 |
| **`1` / `2` / `3` / `4`** | 通用 | 即时切换全部 4 类通用相机：`1` 战术俯仰、`2` 越肩第三人称（含 Jolt 弹簧臂防穿墙）、`3` 第一人称（`5cm` 近裁剪面）、`4` 自由飞行 |
| **右键拖拽 / 方向键 / 滚轮（`=`/`-`）** | 通用 | 旋转相机偏航与俯仰角、平滑缩放战术/越肩臂长距离 |
| **`Space` + 左键点击** | 通用 | **暂停仿真并进入 Director `3D-SoM` 射线框选模式**：左键点击任意 3D 实体即金色高亮 + 悬浮棱标，并写入 `target/nomos_preview/director_anchor.json` |
| **`I`** | 通用 | 运行期一键捕获当前视角 4 合 1 `3D-SoM` 诊断包至 `target/nomos_preview/som/` |
| **`F6` / `F7`** | `nomos_player` | **BLAKE3 存档与跨版本迁移**：`F6` 封装并保存 v3 存档；`F7` 验证摘要并透明执行 `v1 -> v2 -> v3` 链式迁移与比特级状态恢复 |
| **`F8`** | `nomos_player` | **Time-Travel 确定性时间回溯**：从 `TimeTravelRecorder` 关键帧+输入流精确回溯 60 Tick（3.0s），通过逐帧 BLAKE3 校验并支持立即分支续玩 |
| **`F9`** | `nomos_player` | **CaMeL 四闸运行期 AI 导演**：通过 `<15ms` `nomos_nav` CoW 验毒提案 `T+30` 动态掩体（显示 cyan 预告框与 `AI:T-xx` 倒计时），于 `T+30` 原子生效并实时裁剪视野锥 |
| **`[` / `]` / `N`** | `nomos_player` | **三关战役切换与推进**：`[`/`]` 切换 `M01 -> M02 -> M03`；目标完成后按 `N` 携带守恒弹药（`30->29->28->27`）进入下一关 |
| **`F12`** | 通用 | 保存当前 3D + HUD 合成帧 PNG 截图 |
| **`Esc`** | 通用 | 干净退出原生交互窗口 |

---

## Direction B — Apple Metal 4 Hardware Ray Tracing & MetalFX Denoiser

在 macOS Apple Silicon（如 Apple M4）上，Nomos 通过 `shaders/metal_hw_raytrace.slang` + `crates/nomos_rhi/src/metal_rt.rs` 打通了**零动态 SBT 的 Compute + Inline `RayQuery` 硬件光追闭环**：构建真实 `MTLAccelerationStructure`（`BLAS` + `TLAS` 实例掩码），单 Pass 产出软日光阴影、1-Bounce 间接 GI 与镜面反射 9-Buffer G-Buffer，并直连原生 Apple **`MTLFXTemporalDenoisedScaler`** 时域降噪与硬件 BVH `ROOF_CUTAWAY_NO_LEAK`（`0b10`）无漏光屋顶剖面。

### 1. 硬件光追与 MetalFX 诊断 CLI：`nomos rt-probe`

```bash
# 默认在《清河寨：1122》场景运行 8 帧 640x360 时域累积 + 封闭房间硬件 BVH 零漏光对比
cargo run -p nomos_cli -- rt-probe
cargo run -p nomos_cli -- rt-probe --scene cartridges/tactical_stealth/scenes/m01_qinghe_relay --out target/nomos_preview/metal_rt --size 640x360 --frames 8
```

- 默认输出 3 张原生 GPU 实测对比 PNG 至 `target/nomos_preview/metal_rt/`：
  1. **`rt_noisy_1spp.png`**：1-spp 硬件 `RayQuery` 原始未降噪辐射度（ACES 色调映射）；
  2. **`rt_metalfx_denoised.png`**：经真实 Apple `MTLFXTemporalDenoisedScaler` 时域累积降噪后的成片；
  3. **`rt_cutaway_zero_leak.png`**：封闭房间在硬件 Metal TLAS 中挂载 `ROOF_CUTAWAY_NO_LEAK`（`0b10`）屋顶 vs 无屋顶的左右对比图与室内地面亮度比实证。
- 同步打印结构化硬件遥测：GPU 设备名、`supportsRaytracing`、`supportsMetalFXTemporalDenoiser`、`supportsMetal4FX`、激活的 `MetalFxDenoiserMode`、`TLAS` 实例数与 `BLAS` 数、3×3 局部亮度方差降噪幅度（`noisy -> denoised` 及 `%` 降幅）以及屋顶剖面遮光率。

### 2. 原生实窗实时 `T` 热键、`--rt` 启动与 `--smoke-rt` 验收

```bash
# 完整可玩卡带窗口（nomos-player）：直接以硬件光追 + MetalFX 启动，或在运行期按 T 键实时切换
cargo run -p nomos_player -- --rt
# 实窗硬件光追自动化冒烟验收（输出 05_qinghe_metal_hw_rt_metalfx.png 与 06_qinghe_metal_hw_rt_cutaway.png）
cargo run -p nomos_player -- --smoke-rt

# 通用零品类交互沙盒（nomos play）：同样支持 --rt 启动与运行期 T 键切换（顶栏显示 RT:METAL-HW+FX，底栏显示 T:RT-GI）
cargo run -p nomos_cli -- play --rt
```

- 开启屋顶剖面（`R` 键）时，`nomos_player` 与 `nomos play` 均会自动将隐藏屋顶层与 `2.6m` 以上剖切体作为 `MetalRtCutawayRoof`（`GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK = 0b10`）注入 Metal 硬件 TLAS：主相机射线（`0b01`）无障碍透视室内，而日光阴影与 1-Bounce GI 射线（`0b02`）仍被真实屋顶 BVH 遮挡，彻底消除室内漏光。
- 经 `WindowSurfaceBackend::present_rgba8_with_hud` 全屏上屏并叠加 GPU Alpha 合成 2D HUD。

### 3. `13/13` `nomos doctor` 全栈自检升级

- `cargo run -p nomos_cli -- doctor` 现已升级为 **13/13** 项确定性与硬件自检；**Check 13 (`Hardware RT (Metal 4 / Vulkan 1.4) & Denoiser`)** 在 macOS 上编译 `shaders/metal_hw_raytrace.slang`、初始化 `MetalRayTracingBackend`、渲染 4 帧 `160x90` 探针场景并硬校验 `supportsRaytracing`、`supportsMetalFXTemporalDenoiser`、`tlas_instance_count >= 2`、`non_background_pixels > 1_000` 与 `denoised_luma_variance <= noisy_luma_variance`；在 Windows/Linux 上则校验全部 3 份 SPIR-V 1.6 二进制并在检测到硬件光追 GPU 时执行真实 4 帧 Vulkan 1.4 RT + 时域降噪验证（无 GPU 的 CI CPU Runner 自动输出 `spirv3=ok (28KB+10KB+2KB), vk_rt_gpu=none (CPU runner)` 并平稳通过 13/13）。

---

## Windows Vulkan 1.4 + NVIDIA/AMD Hardware Ray Tracing & GCP GPU Verification

在 Windows 与 Linux 旗舰显卡（NVIDIA RTX Ada/Blackwell、AMD RDNA 3/4）上，Nomos 通过 `shaders/vulkan_hw_raytrace.slang`（编译为 3 份经 `0x07230203` 校验的 **SPIR-V 1.6** 模块：`cs_hw_raytrace`、`cs_vk_temporal_denoise`、`cs_tonemap_to_rgba8`）与真实 **`ash` Vulkan 1.4** 后端（`crates/nomos_rhi/src/vulkan_rt.rs`）落地了完整的 **Compute + Inline `VK_KHR_ray_query`** 硬件光追管线：

- **真实硬件加速结构与零漏光屋顶剖面**：动态构建 `VK_KHR_acceleration_structure` BLAS/TLAS 并通过 `VK_KHR_synchronization2` 全局屏障调度 9-Buffer G-Buffer 光追、时域累积降噪与 ACES 色调映射；支持与 macOS 完全同源的硬件 TLAS `ROOF_CUTAWAY_NO_LEAK`（`0b10`）零漏光屋顶剖面验证。
- **前沿扩展探针与厂商加速器动态加载（`crates/nomos_rhi/src/vendor_upscaler.rs`）**：实时检测 PCI 厂商（`NVIDIA` / `AMD` / `Intel`）、Vulkan API 版本（`1.4.x`）及前沿硬件扩展 **`VK_NV_cluster_acceleration_structure (CLAS)`**、**`VK_EXT_mesh_shader`**、**`VK_KHR_cooperative_matrix`**、**`VK_EXT_descriptor_indexing`** 与 **`VK_KHR_synchronization2`**；通过 `NOMOS_STREAMLINE_DIR` / `NOMOS_VENDOR_SDK_DIR` / `./sdk/streamline` 动态发现并加载 **NVIDIA Streamline (`sl.interposer.dll` + 7 项核心 C-ABI 符号 + `sl.dlss_d.dll` DLSS 4 RR / `sl.dlss.dll` SR / `sl.dlss_g.dll` MFG)**、**NVIDIA `NRD`** 及 **AMD FidelityFX `FSR 4`**，并始终保留确定性内置 Vulkan 时域降噪（`BuiltinVulkanTemporalCompute`）作为零崩溃兜底路径。

### 1. Windows / Linux 本地硬件光追 CLI 与实窗体验

```bash
# 1. 13/13 自检（Check 13 自动校验 3 份 SPIR-V 1.6；若检测到 RTX/RDNA 显卡则直接运行真实 4 帧硬件 RT）
cargo run -p nomos_cli -- doctor

# 2. Vulkan 1.4 硬件光追 + 前沿扩展/Streamline 遥测与封闭房间零漏光探针
#    输出 rt_noisy_1spp.png、rt_denoised.png 与 rt_cutaway_zero_leak.png（无 GPU Runner 可加 --allow-no-gpu）
cargo run -p nomos_cli -- rt-probe --out target/nomos_preview/vulkan_rt

# 3. 通用零品类沙盒 / 可玩卡带实窗（按 T 或 --rt 实时切换 Vulkan 1.4 HW RT；顶栏显示 RT:VK1.4-HW / RT:VK1.4-NV）
cargo run -p nomos_cli -- play --rt
cargo run -p nomos_player -- --rt
cargo run -p nomos_player -- --smoke-rt   # 输出 05_qinghe_vulkan_hw_rt.png 与 06_qinghe_vulkan_hw_rt_cutaway.png
```

### 2. GitHub Actions 多平台 CI（`.github/workflows/ci.yml`）

仓库内置 **`windows-latest` (`windows-x86_64`)** 与 **`ubuntu-latest` (`linux-x86_64`)** 双平台高速推送 CI（单次 push 约 ~7 分钟同时验证 Windows MSVC + Linux `ash` Vulkan 构建），并提供手动触发（`workflow_dispatch`）的 **`macos-latest` (`macos-arm64`)** 轨道；自动执行全工作区 `cargo test`、`cargo clippy --all-targets -- -D warnings`、15 Crate `wasm32-unknown-unknown` 交叉编译门禁、**`Linux x86_64 == Windows x86_64 == WASM32 == macOS ARM64` 1,000-Tick 黄金哈希（`46a045403b2a0132...`）跨架构对拍**、`nomos doctor`（13/13）及 `nomos cook`。

### 3. 一键免费 Google Colab NVIDIA T4 / L4 硬件 Vulkan 1.4 光追实测（零 GCP 配额 / 零费用）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb)

直接打开链接：<https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb>

- **零本地独显 / 零 GCP 配额**：在 Google Colab 中选择 **`Runtime -> Change runtime type -> T4 GPU (Free)`** 或 **`L4 GPU (Pro)`**（**切勿选择 A100/H100**，数据中心算力卡无物理 RT Core），点击 **`Run all`** 即可自动修复 Colab NVIDIA Vulkan ICD、编译 Nomos 并在真实 NVIDIA RT Core 上执行 `vulkan_hw_rt`、`nomos doctor`（13/13 实机 GPU）、`nomos parity`（`46a045403b2a0132...`）、`nomos rt-probe` 与 `nomos_player --smoke-rt --headless-rt`，并直接在网页内联展示全部 5 张硬件光追对比成片（详见 [`tools/gcp_windows_gpu/README.md`](./tools/gcp_windows_gpu/README.md)）。

### 3.5 多平台物理 GPU 实测基准（Apple M4 / NVIDIA T4 / Linux & Windows NVIDIA L4）

以下全部数据均在真实物理 GPU 硬件上实测采集（`nomos rt-probe --pipeline compare-heavy` / `nomos doctor`），零模拟器伪造：

| 物理 GPU 硬件 | OS / 架构 / 驱动 / API | 关键硬件特性探针 | 640×360 3-Pass 总耗时 / 降噪幅度 |
| :--- | :--- | :--- | :--- |
| **Apple M4** | macOS ARM64 / Metal 4 | `supportsRaytracing=true`, `MTLFXTemporalDenoisedScaler`, `Metal4FX=true` | `160x90` 探针方差 `-91.4%` (`0.000442 -> 0.000038`) |
| **NVIDIA Tesla T4** | Linux x86_64 / Turing / Vulkan 1.4 | `RayQuery=true`, `AS=true`, `SER hint=0`（无硬件 SER） | 6/6 基础探针 PASS，`cut=0.00%` |
| **NVIDIA L4** (`0x27B8`, 22.5 GB) | Linux x86_64 / Driver `580.82.07` / Vulkan `1.4.312` | **`CLAS=true` (`256v/256t`), `Mesh=true` (`256v/256p`), `SER=true` (`hint=1`), `OMM=true`, `MotionBlur=true`, `CoopMat=true`, `CoopMat2=true`, `CoopVec=true`** | **`rayquery` `0.153ms` / `clas` `0.153ms` / `mesh-hybrid` `0.159ms` / `mesh-clas` `0.158ms` / `ser` `0.195ms` / `ser-clas` `0.195ms`（方差 `-94.1%`，`MAD <= 0.05/255`）** |
| **NVIDIA L4** (`0x27B8`, `23034 MiB`) | **Windows Server 2022 (`10.0.20348`)** / Driver `596.86` GRID DCH / Vulkan **`1.4.329`** | **12/13 前沿扩展 `true`（仅 LSS `false`）+ NVIDIA Streamline `v2.14.16` 实机加载 `sl.interposer.dll`（`slInit=true, core7=true, DLSS_RR/SR/FG=true/true/true`, 16 DLLs）** | **`rayquery` `0.147ms` / `clas` `0.148ms` / `mesh-hybrid` `0.193ms` / `mesh-clas` `0.636ms` / `ser` `1.483ms` / `ser-clas` `1.498ms`（方差 `-94.1%`，`MAD <= 0.05/255`，`cut=0.81–0.82%`）** |

**NVIDIA L4 — Suite C `2560×1440 (1440p)` 重负载交叉基准（`32,768t` 起伏地形 + `256` 材质柱 / `16` 材质，`de3639d` / `57af558`）**：

| 管线模式 | 单簇 BLAS (`77ae1cc`) | Multi-Cluster BLAS (`1e0aef1`) | **Linux 2D Hilbert CLAS (`de3639d`)** | **Windows 2022 `596.86` Hilbert CLAS (`57af558`)** | 较单簇总提速 | `MAD` vs RQ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rayquery`** (基线) | — | `7.276 / 14.789 ms` (68 fps) | **`8.510 / 14.411 ms` (69 fps)** | `12.719 / 22.125 ms` (45 fps) | — | `0.00/255` |
| **`clas`** (`85t/255v`) | `26.035 / 35.815 ms` (28 fps) | `18.245 / 27.800 ms` (36 fps) | **`14.966 / 24.521 ms` (41 fps)** | **`15.013 / 24.436 ms` (41 fps)** | **Pass-1 `-42.5%` / FPS `+46%`**（双端一致） | `0.00/255` |
| **`ser`** (HitObject 重排) | `16.03 ms` | `16.392 / 25.481 ms` (39 fps) | `16.357 / 25.434 ms` (39 fps) | **`15.811 / 25.275 ms` (40 fps)** | — | `0.00/255` |
| **`ser-clas`** (SER + CLAS) | `29.445 / 39.252 ms` (25 fps) | `21.593 / 30.635 ms` (33 fps) | **`18.135 / 27.223 ms` (37 fps)** | **`17.931 / 27.405 ms` (36 fps)** | **Pass-1 `-38.4%` / FPS `+48%`** | `0.00/255` |
| **`mesh-clas`** (Mesh + CLAS) | `27.266 / 37.364 ms` (27 fps) | `21.800 / 31.695 ms` (32 fps) | **`19.924 / 29.780 ms` (34 fps)** | **`20.026 / 29.775 ms` (34 fps)** | **Pass-1 `-26.9%` / FPS `+26%`**（追平 `mesh-hybrid`） | `0.09/255` |
| **`mesh-hybrid`** (Mesh + RQ) | `19.98 ms` | `19.981 ms` (34 fps) | `19.990 / 29.837 ms` (34 fps) | `20.043 / 29.785 ms` (34 fps) | — | `0.09/255` |

> **关键几何与跨端实证**：
> - 将 `128×128`（`0.36m` 格距）地形由行优先扫描线升级为 **连续 2D Hilbert 空间填充曲线（`generate_morton_subdivided_grid_mesh`）** 后，85 三角形 CLAS 簇的最大 AABB XZ 周长从 **`46.80m -> 6.84m`（缩小 `6.84×`）**、平均周长从 **`25.93m -> 5.82m`（缩小 `4.46×`）**，TLAS 实例数从 `642 -> 257`。
> - **Windows Server 2022 真机全栈闭环（`57af558`）**：`11/11` 项步骤全通，**`nomos parity` 与 macOS ARM64 / Linux x86_64 / WASM32 比特级一致（`46a045403b2a01321a963cdd8059826a5298e790245510e7d40b8f83cdc6c708`）**、**Winsock Loopback UDP `net-probe` 比特级一致（`sim_blake3=28ab2ff1f0d48930`, `wire=0 ram=0`）**、`nomos doctor` **`13/13 PASS`**、`nomos cook` **`2.538 MiB`**、且 **`nomos_player --smoke-rt --headless-rt`** 与 **`rt-probe`** 均实机加载 **`C:\nomos_sdk\streamline\sl.interposer.dll` (`v2.14.16`, `core7=true, DLSS_RR/SR/FG=true/true/true`)**；1440p `clas`/`ser`/`ser-clas`/`mesh-clas`/`mesh-hybrid` 在 Linux 与 Windows 双端耗时几乎完全重合（偏差 `<0.6ms`）。

### 4. 一键 GCP Windows NVIDIA RTX GPU 自动化真机验收（自动销毁零泄露）

无本地 Windows 独显时，可直接运行 `tools/gcp_windows_gpu/provision_and_verify.sh` 在 GCP 上拉起临时 Windows Server 2022 + NVIDIA RTX 实例（默认 **`g2-standard-4` NVIDIA L4 24GB**，亦支持 **`g4-standard-6` NVIDIA RTX PRO 6000 Blackwell**），由 `tools/gcp_windows_gpu/win_verify.ps1` 自动安装 NVIDIA GRID/vWS 驱动、LunarG Vulkan SDK、Visual Studio Build Tools / Rustup 与官方 NVIDIA Streamline SDK，执行全套测试、对拍、`doctor`、`rt-probe` 与 `--smoke-rt`，回传全部 PNG 与 `windows_nvidia_report.json`，并在 `EXIT`/`INT`/`TERM` 时无条件销毁虚拟机与临时防火墙规则：

```bash
# 干跑预览 gcloud 命令（零计费资源）
./tools/gcp_windows_gpu/provision_and_verify.sh --dry-run

# 全自动在 NVIDIA L4 (24GB) 上真机实测并回传至 target/nomos_preview/gcp_windows_nvidia/（结束后自动销毁 VM）
./tools/gcp_windows_gpu/provision_and_verify.sh

# 可选：在 NVIDIA RTX PRO 6000 Blackwell (g4-standard-6) 上验证 VK_NV_cluster_acceleration_structure (CLAS)
./tools/gcp_windows_gpu/provision_and_verify.sh --machine g4-standard-6
```

---

## Chrome / Safari WebGPU `<25MB` 即点即玩（Instant-Play WebGPU）

Nomos 支持将同一份 `.ron` 场景、Slang `pbr_basic.wgsl` 着色器与零宿主导入（zero-import）的 Rust `wasm32-unknown-unknown` 仿真核心同源蒸馏为 **`<25 MiB` 即点即玩 WebGPU 包**，无需任何第三方前端打包工具即可直接在 **Chrome 113+** 与 **Safari 18+** 中 60fps 实时游玩并运行 1,000-Tick 浏览器端 WASM 确定性对拍。

### 1. 三步一键启动（Build → Cook → Serve）

```bash
# 1. 编译可玩 Rust WASM32 运行时模块（内含《清河寨：1122》M01 + 5,000km FPS 枪械检视 + 千帧对拍）
cargo build -p wasm_web_guest --target wasm32-unknown-unknown --release

# 2. 同源蒸馏 <25 MiB WebGPU 包（默认输出至 target/nomos_web_dist/，自动按 release -> debug -> parity 优先级挂载 WASM）
cargo run -p nomos_cli -- cook

# 3. 启动内置本地静态 WebGPU 服务器（自动附带 COOP/COEP + application/wasm 响应头）
cargo run -p nomos_cli -- serve
# 可选：自定义目录/端口，或在 macOS 下使用 --open 自动打开浏览器
cargo run -p nomos_cli -- serve --dir target/nomos_web_dist --host 127.0.0.1 --port 8080 --open
```

随后在 **Chrome** 或 **Safari** 中打开 **`http://127.0.0.1:8080`** 即可即点即玩。

> **浏览器与 Safari WebGPU 兼容提示**：
> - **Chrome / Edge（113+）**：开箱默认启用原生 WebGPU，加载 `index.html` 后直接调用硬件 GPU 渲染 Slang `pbr_basic.wgsl`（GGX PBR + ACES Filmic）并流式实例化 `wasm_web_guest.wasm`。
> - **Safari（macOS 15 Sequoia / Safari 18+）**：现代 Safari 18+ 默认开启 WebGPU（兼容 `navigator.gpu.getPreferredCanvasFormat()` 与 256B 对齐动态 Uniform 缓冲区）。若使用旧版 Safari（如 Safari 17）提示 WebGPU 不可用，请在 **Safari → 设置（Settings）→ 高级（Advanced）** 勾选 **“显示网页开发者功能（Show features for web developers）”**，并在 **功能标志（Feature Flags）** 中启用 **WebGPU** 后刷新页面。
> - **为何使用 `nomos serve` 而非直接双击 `index.html`**：`WebAssembly.instantiateStreaming` 要求 HTTP 响应提供精确的 `Content-Type: application/wasm`，且安全上下文隔离依赖 `Cross-Origin-Opener-Policy: same-origin` 与 `Cross-Origin-Embedder-Policy: require-corp`；`nomos serve` 内置多线程并行 HTTP/1.1 静态服务与严格路径穿越防护，开箱即用。

### 2. 浏览器端交互键位与实机功能

| 按键 / 控件 | 功能说明 |
| :--- | :--- |
| **`W` / `A` / `S` / `D`** | 沿相机朝向移动侦察兵（固定 20 Hz 量化输入驱动浏览器内原生 Rust `wasm_web_guest.wasm` 仿真） |
| **`C`** | 切换蹲伏潜行姿态 |
| **`E`** | 《清河寨》：近距离静默近战制服（消耗 `0` 弹药） |
| **`F` / `G`** | 《清河寨》：`F` 发射消音步枪（严格守恒 L2 弹药并绘制 3D 弹道曳光）；5,000 km FPS 枪械检视：`F` 拉动拉机柄（`0..78mm`）、`G` 释放枪机 |
| **`R`** | 实时切换**屋顶剖面无漏光模式（`ROOF_CUTAWAY_NO_LEAK`）**（亦可点击顶部 HUD 按钮） |
| **`1` / `2` / `3` / `4`** | 切换 4 类相机（战术俯仰 / 越肩第三人称 / 第一人称 / 自由飞行）；支持鼠标拖拽旋转、滚轮缩放与方向键微调 |
| **`Space` + 左键点击** | 暂停仿真并触发 **3D-SoM Director 射线框选**：左键点击任意 3D 实体即金色高亮并打开锚点面板，支持一键复制或下载 `director_anchor.json` |
| **`Tab`** | 一键切换 **《清河寨：1122》Mission 01（含墙体实时裁剪 3D 视野锥）** 与 **5,000 km LWC 10cm 贴脸枪械检视（实时对比 `i128` 亚毫米精度与裸 `f32` ~209mm 抖动）** |
| **`H`** | 重置当前任务状态 |
| **顶部「Verify 1,000-Tick WASM Parity」按钮** | 直接在浏览器 WebAssembly 引擎中运行完整 1,000-Tick `oxijolt` 物理 + ECS 轨迹对拍，实时比对 `combined_trajectory_blake3` 并展示 `[MATCH NATIVE ARM64]` 校验结果 |

---

## 可复现全栈验证指南

### 1. 工具链准备

```bash
rustup target add wasm32-unknown-unknown
rustup component add clippy rustfmt
```

> **macOS 外置磁盘提示**：若工作区位于外置卷（如 `/Volumes/ORICO/project/nomos`），构建或验证前请先清理 macOS AppleDouble 元数据文件：
> `dot_clean -m /Volumes/ORICO/project/nomos`

### 2. 一键全量测试、L1 静态门禁与 WASM32 跨端编译

```bash
# 1. 全工作区单元测试、确定性不变量测试与两张卡带验证
cargo test --workspace

# 2. L1 静态确定性门禁（零警告、零 HashMap/Instant/裸硬件三角函数）
cargo clippy --workspace --all-targets -- -D warnings

# 3. 13 个跨端微内核 Crate + 2 张可插拔卡带的 WASM32 交叉编译门禁
cargo check \
  -p nomos_core -p nomos_ecs -p nomos_world_ir -p nomos_physics \
  -p nomos_character -p nomos_net -p nomos_input -p nomos_ui \
  -p nomos_audio -p nomos_nav -p nomos_anim -p nomos_sequencer -p nomos_save \
  -p cartridge_tactical_stealth -p cartridge_fps_showcase \
  --target wasm32-unknown-unknown

# 4. 编译 32 位 WASM 浏览器运行时与千帧对拍访客模块
cargo build -p wasm_web_guest --target wasm32-unknown-unknown --release
cargo build -p wasm_parity_guest --target wasm32-unknown-unknown
```

### 3. 全量 CLI 端到端交付验收

```bash
# 13/13 微内核全栈确定性与 Apple Metal 4 HW RT/MetalFX 自检
cargo run -p nomos_cli -- doctor

# Apple Metal 4 硬件光追 (BLAS/TLAS) + MetalFX 降噪与零漏光剖面诊断探针
cargo run -p nomos_cli -- rt-probe

# 1,000-Tick Native ARM64 vs WASM32 BLAKE3 比特级一致对拍
cargo run -p nomos_cli -- parity

# Metal + WebGPU 双轨首帧与 <500ms 热重载冒烟测试
cargo run -p nomos_cli -- dev --once
cargo run -p nomos_cli -- dev --smoke-hot-reload

# 4 合 1 3D-SoM 视觉接地诊断面板（输出 target/nomos_preview/som/som_4in1_panel.png）
cargo run -p nomos_cli -- inspect

# WebGPU <25 MiB 即点即玩同源蒸馏包（输出 target/nomos_web_dist/manifest.json & index.html）
cargo run -p nomos_cli -- cook

# 启动本地 WebGPU 静态服务器（在 Chrome / Safari 中打开 http://127.0.0.1:8080）
cargo run -p nomos_cli -- serve

# 3 阶段无头审片室质检门禁（输出 target/nomos_preview/studio_qc/studio_qc_turntable.png）
cargo run -p nomos_cli -- qc

# 120ms/3% 弱网双人联机靶场 + DeepMind CaMeL 运行期 AI 导演安全审计
cargo run -p nomos_cli -- net-range

# 真实 OS Loopback UDP NMN2 v2 分帧联机与 Wire/RAM 防透视审计
cargo run -p nomos_cli -- net-probe

# 原生实窗 / 无头自动化冒烟验收（光栅 + 硬件光追 + Living-World F6-F9 + 三关战役 M01-M03）
cargo run -p nomos_cli -- play --smoke-window
cargo run -p nomos_player -- --smoke-window
cargo run -p nomos_player -- --smoke-rt
cargo run -p nomos_player -- --smoke-living-world
cargo run -p nomos_player -- --smoke-campaign
```

---

## 核心文档导航

- **[架构宪章 (`docs/ARCHITECTURE_v2.md`)](./docs/ARCHITECTURE_v2.md)**：完整的双态闭环架构图、9 大核心架构铁律与 M1–M15 五阶段演进设计。
- **[AI Agent 军规 (`AGENTS.md`)](./AGENTS.md)**：进入本仓库协作的 AI Coding Agent 必须遵守的空间坐标、双域防火墙、L1 确定性禁令与验证闭环。
- **[引擎核心技能包 (`skills/nomos-core/SKILL.md`)](./skills/nomos-core/SKILL.md)**：`17 + 2` Crate 职责速查表、Phase 2–5 生产级契约手册、跨端确定性 SOP 与常见反模式对照表。
