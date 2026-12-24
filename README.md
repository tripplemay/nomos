# Nomos（矩度引擎）

> *“不以规矩，不能成方圆；先立天律，而后万物生。”*

**Nomos（矩度）** 是一款基于 **Rust + Slang** 构建的通用次世代 **AI-Native 3D 游戏引擎**。引擎以**微米定点大世界坐标**与**双域比特级确定性微内核**为基石，原生支持任意镜头视角（10cm 贴脸 FPS、越肩 3A 动作、俯仰立体战术、自由飞行）、单机与服务器权威多人联机同源运行，并面向 **macOS (Metal 4/3)**、**Windows (Vulkan 1.4)** 旗舰光追双端与 **WebGPU（`<25MB` 即点即玩同源蒸馏）** 三端交付。

仓库内置第一方试金石标杆卡带 **《清河寨：1122》**（`cartridges/tactical_stealth`，包名 `cartridge_tactical_stealth`），以可插拔品类卡带形态验证写实立体箱庭实时战术潜行与军工经营玩法，确保 `crates/nomos_*` 引擎内核保持 **100% 零品类耦合与零反向依赖**。

---

## 五大核心护城河

1. **微米定点大世界与双域确定性防火墙 (`nomos_core` / `nomos_ecs`)**
   - 全引擎统一权威坐标 `WorldPos(I64Vec3)`（64 位有符号整数微米定点，`1 unit = 1 μm`，右手系 `+Y` Up, `-Z` Forward），覆盖 $\pm 92$ 亿公里恒定 $1\,\mu\text{m}$ 精度，渲染端经 `i128` 相机相对减法彻底消除浮点抖动。
   - 编译期严格隔离 **`SimWorld`（跨端比特级确定性权威逻辑核）** 与 **`PresentationWorld`（单向只读视图 `SimWorldView` 驱动的表现层特效/插帧）**，并通过 SoA `DirtyBitset` 实现零帧延迟增量同步。
2. **Slang 统一光追与 `<8,000` 行极薄双轨 RHI (`nomos_rhi`)**
   - 全引擎光追锁定 `Compute + Inline RayQuery` 与 `IMaterialFetch` 接口，基于 Global-Barrier RenderGraph 驱动硬件 Mesh Shader 64-bit VisBuffer + `ReSTIR DI / 1–2 跳 ReSTIR PT`（直通 `MetalFX Unified Denoiser` 与 `DLSS 4 RR`），并支持一键烘焙蒸馏为 `<25MB` WebGPU 网页包。
3. **语义关系空间 `RON` IR、倒置 WASM `<0.5s` 热更与 `3D-SoM` 视觉接地 (`nomos_world_ir` / `nomos_wasm_host` / `nomos_mcp`)**
   - 摒弃手写裸四元数，采用 `PrefabRef("cas://...")` 差分覆写 + `PlacementExpr` 关系空间约束（`<15ms` 确定性求解生成 `.resolved.ron`）；
   - 共享 SoA 页表倒置分配于宿主 `wasmtime::Memory` 线性空间，配合 `PodComponent` (`#[repr(C, align(8))]`)、Schema Diff 列迁移与 Wasmtime `Winch + Epoch Interruption` 实现 `<0.5s` 改字段不崩热重载；
   - 提供 4 合 1 `3D-SoM`（去顶正交米制俯视图、`[#ID]` 徽章、穿模/悬空/堵路热力图、侧剖面标尺）与 `UI-SoM` 空间视觉闭环。
4. **双模服务器权威网络与七大工业级底座 (`nomos_net` & Runtime Pillars)**
   - `nomos_net` 同源封装 UDP + `WebTransport`，原生支持 **`ServerAuthoritative`（客户端贴身预测回滚、远端插值、250ms 延迟补偿、LWC/视线遮挡防 DMA 透视 AOI）** 与 **`DeterministicReplay`（单机确定性输入流回放）**。
   - 直接集成工业界成熟开源底座：`oxijolt` (Jolt 确定性双精度物理与 `CharacterVirtual` KCC)、`ozz-animation-rs`、`taffy` + CJK SDF UI、`firewheel` + `Steam Audio` (`audionimbus`)、`rerecast` + `navmesh-rs` + `landmass`。
5. **三层确定性验证门禁与 `CaMeL` 安全运行期 AI 导演**
   - **L0** (`Kani` 纯整数/状态机形式化证明 + `Miri` 别名校验)、**L1**（禁 `unsafe`/禁 `HashMap`/禁系统时钟/禁隐式 FMA 收缩 + Native ARM64 vs WASM32 千帧 BLAKE3 哈希对拍）、**L2**（`proptest` 领域守恒律与研发期 64x 蒙特卡洛关卡定级）。
   - 运行期 AI 导演遵循 DeepMind `CaMeL` 四闸防提示词注入隔离、五档显存硬封顶（`1 Token/帧` 限流 `<=1.5ms`）与幕前 `<15ms` 页式 CoW 轻验毒沙箱。

---

## Workspace 目录拓扑结构

```text
nomos/
├── Cargo.toml                      # Workspace 根清单与全局确定性 Lints
├── Nomos.toml                      # 引擎工程与运行目标配置清单
├── clippy.toml                     # L1 确定性静态门禁（禁随机 HashMap / 系统时钟等）
├── .cargo/config.toml              # Native & WASM32 确定性编译标志（禁硬件隐式 FMA 收缩）
├── AGENTS.md                       # AI Coding Agent 核心工程宪章（必读硬性军规）
├── CLAUDE.md                       # Claude Code 宪章入口指引
├── docs/
│   └── ARCHITECTURE_v2.md          # Nomos v2.0 正式架构宪章与 15 个月演进路线图
├── skills/
│   └── nomos-core/SKILL.md         # Agent 技能包：Crate 职责速查、确定性 SOP 与反模式表
├── crates/                         # 通用次世代引擎微内核（17 Crates，零品类耦合）
│   ├── nomos_core/                 # WorldPos(I64Vec3) 微米定点、CellId、Tick 与确定性数学核
│   ├── nomos_ecs/                  # SimWorld -> PresentationWorld 单向防火墙、EntityId、PodComponent、DirtyBitset
│   ├── nomos_world_ir/             # PrefabRef 差分覆写、PlacementExpr 关系空间约束与 .resolved.ron
│   ├── nomos_wasm_host/            # 宿主倒置 wasmtime::Memory POD SoA、Schema Diff 与 Winch/Epoch 热更
│   ├── nomos_physics/              # 确定性双精度物理抽象（对接 oxijolt / parry3d）
│   ├── nomos_character/            # CharacterVirtual KCC 角色控制器与四类通用防穿墙相机
│   ├── nomos_net/                  # 双模网络内核（ServerAuthoritative / DeterministicReplay）与 WorldPatchTransaction
│   ├── nomos_rhi/                  # Slang 统一着色器契约与 <8k 行 Global-Barrier 双轨 RenderGraph
│   ├── nomos_anim/                 # 骨骼分层混合、IK 与 CPU 确定性 Motion Matching (.animgraph.ron)
│   ├── nomos_sequencer/            # 多轨过场与时间轴确定性编排器 (.timeline.ron)
│   ├── nomos_ui/                   # taffy Flexbox/Grid + CJK 动态 SDF 字形图集与焦点导航 (.ui.ron)
│   ├── nomos_audio/                # firewheel 音频总线 (.audio_bus.ron) 与物理声学遮挡接口
│   ├── nomos_input/                # ActionMap (.input.ron) 与 120ms 预缓冲量化确定性输入
│   ├── nomos_nav/                  # 动态体素导航网格 (rerecast / navmesh-rs) 与人群避障 (landmass)
│   ├── nomos_save/                 # 流式区块 Physics Readiness Gate 防坠落状态机与存档 Schema 迁移器
│   ├── nomos_mcp/                  # 研发期 4合1 3D-SoM / UI-SoM 空间视觉接地与性能剖析服务
│   └── nomos_cli/                  # 引擎命令行入口（二进制 `nomos`：doctor / info / dev / cook）
└── cartridges/                     # 可插拔品类卡带层（单向依赖 crates/nomos_*）
    └── tactical_stealth/           # 1号标杆卡带 `cartridge_tactical_stealth`：《清河寨：1122》
```

---

## macOS 快速构建与自检

### 1. 工具链准备

确保已安装最新 `stable` Rust 工具链及 `wasm32-unknown-unknown` 交叉编译目标：

```bash
rustup target add wasm32-unknown-unknown
rustup component add clippy rustfmt
```

> **外置固态盘提示**：若工作区挂载于 macOS 外置磁盘（如 `/Volumes/ORICO/project/nomos`），构建或提交前可执行 `dot_clean -m /Volumes/ORICO/project/nomos` 清理 macOS 生成的 `._*` AppleDouble 元数据文件。

### 2. 引擎自检与全量验证闭环

```bash
# 运行引擎环境、确定性契约与子系统健康度自检
cargo run -p nomos_cli -- doctor

# 查看引擎版本与架构模块拓扑摘要
cargo run -p nomos_cli -- info

# 运行全工作区单元测试与确定性不变量测试
cargo test --workspace

# 执行 L1 静态确定性门禁检查（零警告通过）
cargo clippy --workspace --all-targets -- -D warnings

# 验证核心逻辑核与品类卡带的 WASM32 跨端同源编译
cargo check -p nomos_core -p nomos_ecs -p nomos_world_ir -p cartridge_tactical_stealth --target wasm32-unknown-unknown
```

---

## 核心文档导航

- **[架构宪章 (`docs/ARCHITECTURE_v2.md`)](./docs/ARCHITECTURE_v2.md)**：完整的双态闭环架构图、9 大核心架构铁律、15 个月演进路线图与首周点火清单。
- **[AI Agent 军规 (`AGENTS.md`)](./AGENTS.md)**：进入本仓库协作的 AI Coding Agent 必须遵守的空间坐标、双域防火墙、L1 确定性禁令与验证闭环。
- **[引擎核心技能包 (`skills/nomos-core/SKILL.md`)](./skills/nomos-core/SKILL.md)**：17+1 Crate 职责速查表、跨端确定性开发 SOP 与常见反模式对照表。
