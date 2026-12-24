# Nomos（矩度）通用次世代 AI-Native 3D 游戏引擎架构宪章（v2.0）

> [!IMPORTANT]
> **引擎代号与工程哲学**：**`NOMOS`（中文名：矩度引擎）** —— *“不以规矩，不能成方圆；先立天律，而后万物生。”*
> * **跨视角画质与通用定位**：支持任意视角（10cm 贴脸 FPS、越肩 3A 动作、俯仰立体战术、自由飞行）、任意品类玩法与大尺度开放世界。**15 个月首期聚焦 macOS (Metal 4/3) + Windows (Vulkan 1.4) 旗舰光追双端与 WebGPU 网页版（`<25MB` 即点即玩）同源蒸馏三端交付**；底层 `wgpu` 蒸馏管线与输入/UI 抽象预留移动端接口，iOS / Android 原生发行与百公里极限流式压测规划于 v2.0 M16+ 阶段演进。
> * **双域确定性与单机/网游同源架构**：以 **“权威逻辑核 `SimWorld` 跨端比特级确定性 + 表现层 `PresentationWorld` 单向只读解耦”** 为基石，原生内置 **“服务器权威预测回滚（主流 3D 射击/动作/大世界网游）+ 确定性输入流回放（单机录像/战术推演）”** 双模网络架构（`nomos_net`）与七大工业级运行时底座，保障单机与多人联机下零死局、零坏档、硬件级防 DMA 透视外挂与防提示词注入。
> * **双态 AI-Native 生产力体系**：以 **1–3 名核心架构师 + 全程驱动编码/美术 Agent（AGY / Claude Code / Codex）自举** 为工程基准——研发期通过**语义关系空间 IR + `3D-SoM` 视觉接地 + 2026 去幻觉神经符号 3D 资产编译工厂**产出 10cm 贴脸级工业资产；运行期通过**端云受控 AI 导演 + DeepMind `CaMeL` 四闸防注入 + `<15ms` 幕前轻验毒沙箱**驱动动态关卡机关与自适应演化叙事。
> * **1 号第一方试金石卡带（First-Party Dogfooding Cartridge）**：打造写实立体箱庭实时战术潜行与寨堡军工经营标杆——**《清河寨：1122》**，作为挂载在 `Nomos` 通用微内核之上的第 1 张可插拔品类卡带（目录 `cartridges/tactical_stealth`，包名 `cartridge_tactical_stealth`）。所有 `crates/nomos_*` 内核模块保持零品类耦合与零反向依赖。

---

## 一、Nomos 五大核心护城河与双态闭环架构

Nomos 引擎围绕五大核心技术护城河构建完整的“研发期—内核态—运行期—卡带层”闭环：

1. **微米定点大世界与双域单向防火墙**：`WorldPos(I64Vec3)` 64 位整数微米坐标消除开放世界浮点抖动，`SimWorld` 与 `PresentationWorld` 在 Rust 类型系统层实现编译期单向只读物理隔离。
2. **Slang 统一光追与 `<8,000` 行极薄双轨 RHI**：全引擎统一 `Compute + Inline RayQuery` 与 Global-Barrier RenderGraph，兼顾桌面旗舰硬件 Mesh Shader + `ReSTIR DI/PT` 原生光追与 WebGPU `<25MB` 同源烘焙蒸馏。
3. **关系空间 `RON` IR、倒置 WASM 无损热更与 `3D-SoM` 视觉接地**：`PrefabRef` 差分覆写 + `PlacementExpr` 关系空间约束消除裸四元数幻觉，宿主 `wasmtime::Memory` 倒置 POD SoA 实现 `<0.5s` 改字段不崩热重载，配合 4 合 1 `3D-SoM`/`UI-SoM` 形成多模态空间闭环。
4. **双模服务器权威网络与七大工业底座直插**：`nomos_net` 同源覆盖 3D 网游客户端预测回滚/防透视 AOI 与单机确定性回放，直接集成 Jolt (`oxijolt`)、`ozz-animation-rs`、`taffy` CJK SDF UI、`firewheel`/`Steam Audio`、`rerecast`/`navmesh-rs`/`landmass` 等工业级开源组件。
5. **三层确定性契约与 `CaMeL` 安全运行期 AI 导演**：L0 (`Kani` + `Miri`) + L1 (禁 FMA 收缩 + Native/WASM 千帧 BLAKE3 哈希对拍) + L2 (`proptest` 守恒律与蒙特卡洛定级) 三层验证护航，运行期通过 `CaMeL` 四闸隔离、五档显存硬封顶与 `<15ms` 幕前轻验毒确保零注入作弊与零掉帧。

```mermaid
flowchart TD
    subgraph BuildTime["研发期闭环 (Build-Time AI-Native: 人类导演 + AI Agent 造工业级游戏)"]
        Director["人类架构师 / 导演 (macOS 试玩 + 空格暂停 3D-SoM / UI-SoM 空间框选)"]
        AGY["研发期编码与美术 Agent (AGY / Claude Code / Codex)"]
        AssetCompiler["神经符号 3D 资产编译工厂 (无头 Blender 硬表面 + TRELLIS.2/PartCrafter 有机分件 + QuadWild 四边面 + UniRig/Audio2Face-3D v3)"]
        StudioGate["无头资产审片室 (米制碰撞契约 + 极限体操 8 机位防拉丝 + 三光境掠射转台评审)"]
        Director <-->|"自然语言 + 空间锚点桥"| AGY
        AGY -->|"编写 asset_spec.ron (含 SemanticSocket 与通行净空)"| AssetCompiler
        AssetCompiler --> StudioGate
    end

    subgraph UniversalCore["Nomos 通用次世代引擎内核 (nomos_* Crates - 零品类耦合)"]
        WorldIR["nomos_world_ir: PrefabRef 差分覆写 + PlacementExpr 关系约束 (<15ms 求解 -> .resolved.ron) + cas/"]
        DualECS["nomos_ecs & nomos_wasm_host: WorldPos(I64Vec3) 微米定点 + 宿主内存倒置 POD SoA + Schema Diff 迁移 + Winch/Epoch <0.5s 热更"]
        DomainSplit["双域单向防火墙: SimWorld (跨端比特级确定性逻辑核) ---> PresentationWorld (非确定性 GPU 粒子/弹簧链/飞溅碎块)"]
        Pillars["七大通用底座: nomos_net 双模服务器权威预测回滚/防透视 AOI + oxijolt (Jolt 物理与 KCC) + ozz 骨骼/Motion Matching + taffy CJK UI + firewheel/Steam Audio"]
        DualRHI["nomos_rhi: Slang (Compute + Inline RayQuery) + <8k 行 Global-Barrier RHI (Metal 4/3 & Vulkan 1.4 直通 MetalFX/DLSS 4 RR | Web 走 wgpu 蒸馏)"]
        Verify["三层验证门禁: L0 Kani (<20s 4大纯整数/状态机核) + Miri | L1 禁 FMA 收缩 + Native/WASM 千帧 BLAKE3 对拍 | L2 研发期 100x Fuzz & 64x 蒙特卡洛"]
        ProbeMCP["nomos_mcp: 4合1 3D-SoM 正交去顶米制网格与穿模热力图 + UI-SoM + 帧耗时剖析"]
    end

    subgraph RuntimeAI["运行期闭环 (Run-Time AI-Native: 活体世界动态演化剧情与自适应关卡机关)"]
        InGameAgent["运行期 AI 导演 (服务端/权威端唯一托管 + CaMeL 四闸防注入 + 五档显存硬仲裁 + llguidance & 1 Token/帧限流 <=1.5ms)"]
        Memory["嵌入式三层记忆账本 (滑窗 + ECS 确定性因果事实三元组图 + 幕间摘要卡 <15MB)"]
        CoWSandbox["提前一幕异步预演 (Lookahead Curtain-Buffer) + 页式 CoW + navmesh-rs (DetourTileCache <2ms) 视线包络管 <15ms 轻验毒"]
        DynSpace["两阶段帧对齐预分发 WorldPatchTransaction (activate_at_tick = T + 30) 写入确定性输入/网络流 + 局部 GI 快速收敛"]
    end

    subgraph Cartridges["可插拔品类卡带层 (Genre Cartridges & Gameplay Logic)"]
        Cart1["1号标杆卡带 (cartridge_tactical_stealth): 清河寨 1122 (视野互锁图 / 4D 时空 A* 离线防逃课 / 剖面双掩码 / 动态布防插槽)"]
        Cart2["跨视角验证与扩展: FPS/越肩 3A 动作 RPG 卡带 (10cm 贴脸枪械与 52 表情对话 / 打击帧校验 / 动态叙事幕间生成)"]
        Cart3["多人网游与大世界扩展: 联机战术靶场 / 生存合作卡带 (120ms 弱网预测回滚 / 防透视 AOI / 区块流式防坠落门禁)"]
    end

    StudioGate -->|"达标入库"| WorldIR
    AGY <-->|"读写 .ron (禁裸四元数)"| WorldIR
    WorldIR --> DualECS
    Verify --> DualECS
    DualECS --> DomainSplit
    DomainSplit --> Pillars
    Pillars --> DualRHI
    DualRHI --> ProbeMCP
    ProbeMCP -->|"多模态视觉接地闭环"| AGY

    DualECS --> Memory
    Memory --> InGameAgent
    Cartridges -->|"注册 GenerativeSlot 白名单与验收契约"| CoWSandbox
    InGameAgent -->|"提议动态机关/剧情补丁"| CoWSandbox
    CoWSandbox -->|"轻验毒通过 (超时 0ms 切保底种子)"| DynSpace
    DynSpace -->|"确定性事务帧原子写回"| DualECS
```

---

## 二、九大核心架构铁律（Architecture Invariants v2.0）

| 决策域 | 架构规范与技术契约（Nomos v2.0 铁律） | 设计动机与量化工程收益 |
| :--- | :--- | :--- |
| **1. 微米定点大世界与逻辑/表现双域硬隔离** | • **唯一权威坐标**：全引擎锁定 **`WorldPos(I64Vec3)`（64 位有符号整数微米定点，`1 unit = 1 μm`，右手系 Y-Up `-Z` Forward）**；空间分区 `CellId` 由 `div_euclid(64_000_000)` $O(1)$ 纯整数导出；渲染空间经 `i128` 相机相对减法无溢出转 `f32`；物理模拟按大区原点无损喂入 Jolt `RVec3(f64)`。<br>• **双域单向防火墙**：严格切分 **`SimWorld`（跨端比特级确定性权威逻辑核）** 与 **`PresentationWorld`（非确定性 GPU 粒子/Spring-Bone 弹簧链/Voronoi 飞溅碎块/声学混响/渲染插帧，编译期强制仅接受单向只读视图 `&SimWorldView<'_>`）**。<br>• **零延迟增量同步**：摒弃双 World 全量 `Extract` 的 1 帧延迟，采用 **SoA `DirtyBitset` $\rightarrow$ 无锁 Staging Ring-Buffer 增量推送 GPU Persistent Scene Buffer** + 树深度拓扑排序变换池。 | 覆盖 $\pm 92$ 亿公里恒定 $1\mu\text{m}$ 精度，彻底消除大世界浮点抖动；避免形式化验证对 `f32` 矩阵的位爆破超时（`Kani` 纯整数核 `<2.5s` 完成验证）；完全释放多核 SIMD 与 GPU 次级特效表现力。 |
| **2. Slang 统一着色器与 `<8,000` 行极薄双轨 RHI** | • **Slang 四大跨端铁律**：① 全引擎光追统一锁定 **`Compute + Inline RayQuery`**（规避跨端脆弱的动态 SBT 着色器绑定表）；② 分离 `Texture2D` 与静态 `SamplerState[8]`，以 `IMaterialFetch` 接口在编译期分流桌面真 Bindless（Vulkan 1.4 `DescriptorHandle` / Metal 4 `Argument Buffers Tier 2 + MTLResidencySet`）与 WebGPU 图集；③ WebGPU 同源复用 Meshlet 缓冲执行 Compute Indirect 剔除；④ 内置 **`TemporalReconstructionBridge`**（统一输出 `SpecularHitDistance` + `ReactiveMask` 等 6 缓冲），直通 **Metal 4 `MetalFX Unified Denoiser + FI`**、**Streamline `DLSS 4 Transformer RR + MFG`** 与 **`NRD ReBLUR + FSR 4 / XeSS 2`**。<br>• **极薄 RHI 与微多边形光追 GI**：借鉴 `blade-graphics` 采用 **RenderGraph Global Pass Barriers**（Metal/Vulkan 双原生后端严格控制在 `<8,000` 行）；摒弃纯软件光栅，采用 **`meshoptimizer` + `METIS` + `LockBorder` (64v/124t) + 硬件 Mesh Shader 64-bit VisBuffer + `ClusterBLAS` 双轨同步**（RTX 走 `CLAS`；Metal 4 走 30m 流式簇 BLAS 池 + 远景 Proxy BLAS）；全局光照采用 **`ReSTIR DI` + `1–2 跳 ReSTIR PT` + 双档辐射缓存（Tier-S 在线 `NRC` `<64MB` / Tier-A `World-Space Spatial Hash SH` `<0.6ms`）**，屋顶剖面固化 `PRIMARY_HIDDEN \| GI_SHADOW_VISIBLE` 双掩码实现物理零漏光。 | 以传统大型引擎约 1/10 的渲染代码规模，在室内多次反弹溢色、战术剖面零漏光与墙体破坏 2 帧重收敛上达到旗舰实时光追水准，根除微多边形光追自遮挡黑斑且无需自研降噪器。 |
| **3. 语义关系空间 `RON` IR 与无损 WASM 热重载** | • **防膨胀与防空间盲区 IR**：`nomos_world_ir` 原生内置 **`PrefabRef("cas://...") + 字段级差分覆写`（节省 80%+ 上下文 Token）**；`entities.ron` **严禁手写裸四元数**，全面采用 **`PlacementExpr` 关系空间约束（`SnapToSocket` / `BevGrid` / `OnFloor` / `OnTopOf` / `FlushAgainst` / `Facing` / `KeepClearWalkway`）+ `<15ms` 双阶段确定性求解器 $\rightarrow$ `.resolved.ron` 锁文件**。<br>• **倒置内存无损热更**：共享 SoA 页表反向分配在宿主托管的 **`wasmtime::Memory` 32 位线性空间（带 Guard Pages）** 内，跨边界组件强制符合 `#[repr(C, align(8))] + bytemuck::Pod`（禁用 `usize`/指针/`Vec`/`String`）；内置 **Schema Hash 列级投影自动迁移器**；开发期默认启用 **`Wasmtime 35+` `Winch` (ARM64 `<15ms` 编译) + `Epoch Interruption` (`<2%` 开销)**，发布期一键切换全平台原生静态链接。 | AI Agent 单次摆场合法率提升至 **`>95%`**；从根源消除 32/64 位指针撕裂与修改组件结构体字段后热重载崩溃问题，并规避字节码 `Fuel` 计步的稳态性能损耗。 |
| **4. 研发期 4 合 1 `3D-SoM` / `UI-SoM` MCP 与离线重验证** | • **空间视觉接地**：`nomos_mcp` 的 `inspect_scene` 标准输出 **去顶正交米制网格俯视图（含罗盘与 `-Z` 朝向箭头）+ 透视 `[#ID]` 徽章图 + 穿模(红)/悬空(橙)/堵路(紫)自动热力图 + 正交侧剖面高度标尺 + 空间超图 JSON**；同步提供 `inspect_ui` 控件贴标与文字溢出红框检测；内置试玩空格暂停鼠标射线框选桥。<br>• **重验证归位研发期**：四维关卡验证器（视野互锁图、4D 时空 A\* 防逃课、红队防卡门刷怪、64x 人类误差蒙特卡洛难度定级）严格锁定为**研发期 L2 多核无头门禁**，零侵占运行期帧预算。 | 多模态 Agent 摆场与 UI 纠错迭代从 5–8 轮压缩至 **1–2 轮**，在研发期量化保障关卡可解性与难度曲线。 |
| **5. 三层确定性契约与双编译一致性门禁** | • **L0（`Kani` + `Miri` 核心不变量证明）**：将高维护成本的全量定理证明移出关键路径，L0 精准聚焦 **`Kani`（`--timeout 20s`，专验 `WorldPos` 整数核、ECS 世代句柄、RenderGraph 屏障状态机、二进制解码器 4 个纯整数/状态机核）+ `Miri`（校验底层 SoA `unsafe` 内存别名合法性）**。<br>• **L1（双编译比特一致性门禁）**：`SimWorld` 与卡带层禁用 `unsafe`、禁用随机种子 `HashMap`/`HashSet`、禁用系统时钟、禁用平台差异裸浮点超越函数（强制走确定性软件数学库 `libm`）、**编译标志显式禁止硬件 FMA 隐式收缩**；CI/PR 自动执行 **macOS ARM64 Native vs `wasm32` 千帧状态树 BLAKE3 哈希对拍（`<3s`）**。<br>• **L2（双速领域契约）**：开发态热更保持 `<0.5s` 响应，合入/交付前强制执行 `<25s` 100x 无头 `proptest` Fuzz 与领域守恒律（如弹药库存单调递减契约）。 | 高效兼顾研发迭代速度与底层安全，100% 封堵 Native ARM64 与 Web WASM 同源双编译的浮点与容器遍历漂移漏洞。 |
| **6. 2026 去幻觉神经符号 3D 资产与确定性动画工厂** | • **开源工业级资产编译链（零自研重拓扑/绑骨算法）**：`asset_spec.ron`（定义物理尺寸/关节轴/`SemanticSocket`/通行净空）$\rightarrow$ 硬表面 **无头 Blender 4.x Geometry Nodes** + 有机体 **`TRELLIS.2` (MIT) / `Hunyuan3D 3.0` + `PartCrafter`/`HoloPart` 水密分件**（预留 `Rodin Gen-2.5` 商业回退通道）$\rightarrow$ 变形网格 **`QuadWild` 纯四边面重拓扑**（静态件免重拓扑直进 `meshoptimizer`）$\rightarrow$ **`Hunyuan3D-Paint` + `MaterialAnything` 去光影掩码 $\times$ `Style Bible` 8K 微表面层（OpenPBR）** $\rightarrow$ **`Make-It-Animatable`（人形）+ MIT `UniRig`（四足战马/异兽）+ `MagicArticulate`（机械）** 自动绑骨重定向至标准母版骨架 + 开源 **`Audio2Face-3D v3.0`**（52 Blendshapes）+ **`GVHMR`/`AnyTop`/`DART` 离线动作扩库**（运行期强制走纯 CPU 确定性 Motion Matching + Spring-Bone 弹簧链）$\rightarrow$ 无头审片室三道质检门禁。 | 规避低面数自回归网格瑕疵与运行期动作扩散非确定性，支撑小团队稳定产出 10cm 贴脸级、全生物谱系自然形变的工业级 3D 资产，节约 12+ 个月算法自研周期。 |
| **7. 运行期 `CaMeL` 安全 AI 导演、`<15ms` 轻验毒与五档显存封顶** | • **DeepMind `CaMeL` 四闸防提示词注入**：① 特权关卡/剧情导演**物理零接触玩家原始文本**（仅消费 ECS 强类型数值遥测）；② 对话 NPC 绑定最小权限 `CapabilityMask` 动态生成 `llguidance` 受限语法（词表层物理剥离刷物品/无敌等特权符号）；③ 嵌入式三层记忆账本（滑窗 + ECS 因果事实三元组图 + 幕间摘要卡，`<15MB`）拒绝写入未清洗自由文本；④ L2 领域守恒断言兜底。<br>• **幕前 `<15ms` 轻验毒**：强制 **提前一幕异步预演（Lookahead Curtain-Buffer）** + 页式 CoW 快照 + **`navmesh-rs` (`DetourTileCache` `<2ms`) + 门户连通图 + 预烘焙视线包络管区间检查（`<15ms`）**（超时 0ms 无缝切换离线保底种子）。<br>• **五档显存与 `1 Token/帧` UMA 带宽铁律**：常规 `BC7/ASTC SVT` 基线下，**8GB 独显 PC、WebGPU 网页端（禁绑 WebLLM 保 `<25MB` 秒开）与移动端硬锁 `0 MB` 本地 GPU LLM**；**12GB PC 与 16GB Mac（`~10.8GB` Wired 上限）限驻 `1.5B–3B` 4-bit (`<=2.2GB`)**；**24GB+ Mac / 16GB+ PC 开放 `4B–8B`**。macOS CoreML `ANE` 专职承载固定形状 `Audio2Face-3D`/TTS/VAD；自回归 LLM 统一开启 **`Micro-Chunked Prefill` + 每渲染帧限流 1 Token 步进解码**（带宽 `~6.5GB/s`，单帧耗时波动 **`<=1.5ms`**）。 | 物理级免疫玩家提示词注入作弊，消除 8GB PC / 16GB Mac 光追 OOM 与统一内存总线争抢掉帧，确保运行期动态生成零卡顿、零死局。 |
| **8. 双模服务器权威网络内核 (`nomos_net`)** | • **双模同源架构**：基于确定性 `SimWorld` + Jolt `StateRecorder` 回滚核，统一封装 **UDP + `WebTransport`**，原生支持 **模式 A（`ServerAuthoritative`，主流 3D 网游默认：固定步长服务器权威 + 客户端贴身实体局部预测回滚 `<0.4ms` + 远端双快照插值 + 服务端 `250ms` Hitbox 延迟补偿 + LWC `CellId`/视线遮挡防 DMA 透视 AOI + `Iris` 式脏位图增量复制 + `0.5s` 快照中途秒进房间）** 与 **模式 B（`DeterministicReplay`，单机录像/战术回放）**。<br>• **联机运行期 AI 同步**：多人模式下运行期 AI 导演**仅在权威服务端唯一托管执行**（配房间级令牌桶冷却防 DoS），经 **两阶段帧对齐预分发 `WorldPatchTransaction`（`activate_at_tick = T + 30`，`2–16 KB` 可靠补丁）** 全端原子生效并原样写入确定性回放流。 | 一次性完备支撑主流 3D FPS/TPS/动作/生存网游的低延迟预测手感、中途加入与硬件级防透视能力，并与运行期动态 AI 补丁无缝协同。 |
| **9. 七大通用工业底座直插（拒绝重复造轮子）** | 1. **物理与角色控制（`nomos_physics` / `nomos_character`）**：**`oxijolt` (Jolt Physics)** 开启 `JPH_CROSS_PLATFORM_DETERMINISTIC` + `JPH_DOUBLE_PRECISION`（保留 SIMD 加速、原生支持 `wasm32`、3A 级 `CharacterVirtual` KCC 与载具/布娃娃；并发查询强制按 `(HitFraction, BodyID)` 确定性排序；保留 `parry3d` 作离线几何快检）+ 弹簧臂防穿墙通用相机。<br>2. **骨骼动画与过场（`nomos_anim` / `nomos_sequencer`）**：**`ozz-animation-rs`** 分层混合/Root Motion/IK + CPU 确定性 Motion Matching（`.animgraph.ron`）+ 多轨过场时间轴编排器（`.timeline.ron`）。<br>3. **正式游戏 UI（`nomos_ui`）**：**`taffy`** (Flexbox/Grid 布局) + **`parley`/`swash`/`etagere`** 动态增量 CJK SDF 字形图集 + 手柄焦点导航树（`.ui.ron`，`egui` 仅限研发调试叠加层）。<br>4. **空间音频（`nomos_audio`）**：**`firewheel`**（`.audio_bus.ron`）+ Apache 2.0 开源 **`Steam Audio` (`audionimbus`)** 对接 Jolt BVH 物理声学遮挡与衍射。<br>5. **输入、导航与流式存档（`nomos_input` / `nomos_nav` / `nomos_save`）**：`.input.ron` `120ms` 预缓冲量化确定性输入；纯 Rust **`rerecast` + `navmesh-rs` (`DetourTileCache`) + `landmass`** 人群避障；流式区块 **`Physics Readiness Gate` 防坠落状态机** + 存档 Schema 自动迁移器。 | 站在工业界成熟验证的开源组件之上，为精干核心团队节省 **28–36 个资深引擎人月**，全面覆盖现代 3D 游戏核心运行时需求。 |

---

## 三、15 个月五阶段串行演进路线图（M1–M15 三端聚焦策略）

> [!TIP]
> **串行演进准则**：严禁三端图形后端并发调优。M1–M6 先在主力开发环境 macOS 上将 Metal 4/3 + WebGPU 双轨彻底打穿定型；M7–M9 再将已定型的极薄渲染管线平滑映射至 Windows Vulkan 1.4 并完成弱网多人联机靶场验收。

### 第 1 阶段（M1–M3，首期 90 天点火冲刺）：双域微内核、Mac + Web 双预览闭环与 1 号白盒 MVP
* **通用内核与运行时底座**：构建 `nomos_*` Workspace，在类型系统层锁定 `SimWorld`/`PresentationWorld` 单向防火墙与 `WorldPos(I64Vec3)`；集成 **`oxijolt`（确定性双精度模式 + `CharacterVirtual` KCC + 四类通用相机）**；打通宿主 `wasmtime::Memory` 倒置 POD SoA + Schema Diff 列级迁移 + `Winch/Epoch` `<0.5s` 热重载；落地 `PrefabRef` 差分覆写 + `PlacementExpr` `<15ms` 空间约束求解器；打通 Slang (`IMaterialFetch`) $\rightarrow$ **macOS Metal 4/3 原生轨道 + `wgpu` WebGPU 轨道** 基础 PBR 与阴影；接入 `ozz-animation-rs`、`taffy` CJK SDF `.ui.ron`、`firewheel` `.audio_bus.ron`、`ActionMap` `.input.ron` 及 `rerecast`/`navmesh-rs`/`landmass`；上线 `nomos_mcp`（**4 合 1 `3D-SoM` & `UI-SoM`** + 空格暂停射线框选锚点桥）；落地 L0 `Kani`（4 大纯整数/状态机核）+ `Miri` + L1 Native vs WASM 千帧 BLAKE3 哈希对拍。
* **1 号卡带白盒验证**：通过自然语言 + `3D-SoM` 驱动 Agent 交付《清河寨：1122》（`cartridges/tactical_stealth`）白盒首关《清河驿夜袭》（含 `.ui.ron` 战术 HUD/军工库存、视野互锁图与研发期 L2 64x 蒙特卡洛难度定级，macOS 原生与 Chrome/Safari WebGPU 回放 100% 比特级一致）。

### 第 2 阶段（M4–M6）：macOS Metal 4 次世代微多边形与硬光追管线定型 + WebGPU 蒸馏器
* **单端打穿次世代光追画质**：在 macOS Metal 4/3 上打通全 Bindless（`MTLResidencySet`）+ **`meshoptimizer`/`METIS` 64v/124t 硬件 Mesh Shader VisBuffer + 30m 流式簇 BLAS 池** + **`Compute + Inline RayQuery` `ReSTIR DI` + `1–2 跳 ReSTIR PT` + `World-Space Spatial Hash SH Cache`（M5 同步解锁 `NRC`）** + 屋顶剖面双掩码物理零漏光 + 硬限额 `ASTC SVT` 虚拟纹理环形池 + **`MetalFX Unified Denoiser`**。
* **同源蒸馏管线 v1**：上线 `nomos cook` 构建管线，一键将旗舰光追场景自动烘焙蒸馏为 SH 光照探针 + Meshlet Compute Indirect 剔除 + BasisU KTX2 `<25MB` 即点即玩 WebGPU 包。

### 第 3 阶段（M7–M9）：Windows Vulkan 1.4 旗舰轨道移植 + 双模网络 (`nomos_net`) 弱网联机靶场
* **Windows 旗舰图形轨道补齐**：将已在 Metal 验证定型的渲染管线移植至 **Vulkan 1.4**（Global Pass Barriers，补齐 `VK_NV_cluster_acceleration_structure` `CLAS`、Streamline **`DLSS 4 Transformer RR + MFG`** 及 **`NRD ReBLUR + FSR 4 / XeSS 2`**）；接入 `audionimbus` (**Steam Audio**) 物理声学遮挡与衍射。
* **主流 3D 网游弱网联机验收**：全面落地 `nomos_net`（UDP + `WebTransport`、服务器权威、贴身预测回滚、远端插值、250ms 延迟补偿、防透视 AOI、0.5s 中途秒进房间），在 **`120ms RTT + 3% 丢包` 弱网仿真环境下通过《清河寨》双人特战联机潜行/狙击协同靶场验收（实证零粘滞预测手感与隔墙客户端内存零敌方坐标防透视）**。

### 第 4 阶段（M10–M12）：2026 神经符号 3D 资产编译工厂与跨视角（10cm 贴脸）通用性实证
* **工业级资产自动化流水线**：打通 `asset_spec.ron` $\rightarrow$ 无头 Blender Geometry Nodes + `TRELLIS.2`/`Hunyuan3D 3.0` + `PartCrafter`/`HoloPart` 水密分件 $\rightarrow$ `QuadWild` 四边面重拓扑 $\rightarrow$ `Hunyuan3D-Paint` + `MaterialAnything` 去光影掩码 $\times$ `Style Bible` 8K 微表面 OpenPBR $\rightarrow$ `UniRig` / `Make-It-Animatable` / `MagicArticulate` 自动绑骨 + `Audio2Face-3D v3.0`（macOS 卸载至 CoreML `ANE`）+ `GVHMR`/`AnyTop`/`DART` 离线动作扩库 $\rightarrow$ 运行期 CPU Motion Matching + `.timeline.ron` 过场编排器 + 无头审片室质检门禁。
* **跨视角通用性交叉验证**：全量替换《清河寨：1122》工业级宋代古建、甲胄与现代器械资产，并**在 1 周内基于同一内核额外交付“FPS/越肩 10cm 贴脸枪械检视 + 角色 52 表情对话 + 四足战马奔跑”跨品类技术验证切片**。

### 第 5 阶段（M13–M15）：运行期 `CaMeL` 安全 AI 导演、非阻塞增益插件与三端正式交付
* **运行期活体世界闭环**：上线服务端/权威端唯一托管的运行期 AI 导演（**`CaMeL` 四闸防注入 + 三层因果记忆账本 + 五档显存硬仲裁 + `llguidance` & `1 Token/帧` 限流 `<=1.5ms` + 提前一幕异步预演 + `<15ms` `DetourTileCache` 轻验毒 + 两阶段 `T + 30` `WorldPatchTransaction` 同步**），在单机与双人联机模式下验证自适应动态机关与实时叙事编排。
* **增益插件与发布收官**：按需挂载百米外天际线 **`Relightable 2DGS` + 代理底网** 及 Tier-S **`NTC` / `Neural Materials`** 插件；完成区块流式 `Physics Readiness Gate` 防坠落验证、存档迁移器与时间旅行调试器；正式交付 **《清河寨：1122》15–30 分钟完整战役切片（macOS + Windows 旗舰光追版 + `<25MB` WebGPU 网页版）** 及 `Nomos` 开源 `SKILL.md` 开发者生态套件。

---

## 四、阶段 0 首周（Week 1）macOS 点火实施清单

> [!NOTE]
> 首周点火清单针对主力开发平台 **macOS (Apple Silicon)** 标定，确保在 7 天内零死锁打通“双域确定性微内核 $\rightarrow$ 关系空间 IR $\rightarrow$ 双轨首帧渲染 $\rightarrow$ WASM 无损热更 + `3D-SoM` 视觉闭环”。

1. **Day 1 — `nomos` 仓库初始化、17+1 模块拓扑、双域防火墙与 L1 确定性门禁**：
   * 初始化 Cargo Workspace（17 个引擎内核 crate + 1 个标杆卡带）：创建 `nomos_core`、`nomos_ecs`、`nomos_physics`、`nomos_character`、`nomos_net`、`nomos_rhi`、`nomos_world_ir`、`nomos_wasm_host`、`nomos_anim`、`nomos_sequencer`、`nomos_ui`、`nomos_audio`、`nomos_input`、`nomos_nav`、`nomos_save`、`nomos_mcp`、`nomos_cli`（二进制命令 `nomos`，支持 `nomos doctor` / `nomos info`）及 `cartridges/tactical_stealth`（包名 `cartridge_tactical_stealth`）；在 Rust 类型系统层锁死 `SimWorld` $\rightarrow$ `PresentationWorld` 单向只读视图 `SimWorldView` 且 `crates/nomos_*` 对 `cartridges/*` 零反向依赖；
   * 落地 L1 静态确定性门禁（`clippy.toml` 禁用受控逻辑层 `HashMap`/`HashSet` 与系统时钟 `Instant::now`/`SystemTime::now`，`SimWorld` 与卡带层 `#![forbid(unsafe_code)]`，`.cargo/config.toml` 显式禁止硬件浮点 FMA 隐式收缩）以及根级 `AGENTS.md` / `CLAUDE.md` / `skills/nomos-core/SKILL.md` 工程宪章。
2. **Day 2–3 — `WorldPos(I64Vec3)` 微米定点形式化验证 + 关系空间 `RON` 求解 + `oxijolt` 双端千帧对拍**：
   * 完备 `WorldPos(pub I64Vec3)`、`CellId(pub IVec3)` 与 `i128` 相机相对坐标转换，运行首个 **`Kani` 形式化证明（纯整数无溢出与分区边界契约，`<2.5s` 完成，严格隔离 `f32` 渲染矩阵，矩阵层由 `proptest` 覆盖）**；
   * 实现支持 `PrefabRef` 差分覆写与核心 `PlacementExpr`（`BevGrid` / `SnapToSocket` / `OnFloor` / `Facing`）的目录式 `.ron` 加载器与 `.resolved.ron` 锁文件生成；集成 `oxijolt` (`deterministic` + `double-precision`) 跑通刚体/胶囊体落地及 **macOS ARM64 Native vs `wasm32-unknown-unknown` 1,000 帧状态树 BLAKE3 哈希 100% 一致对拍**。
3. **Day 4–5 — Slang `IMaterialFetch` 跨端着色器规范 + macOS Metal 4/3 & WebGPU 双轨首帧**：
   * 集成 Slang 编译管线：建立分离式 `Texture2D` + 静态 `SamplerState` 与 `IMaterialFetch` 接口规范，同一份 `pbr_basic.slang` 编译输出 `.msl`（对接 `objc2-metal` Global-Barrier 后端）与 `.wgsl`（对接 `wgpu` WebGPU 后端）；
   * 实现全局自动屏障 `RenderGraph` v0.1（附屏障状态机 `Kani` 证明），跑通 `nomos dev` 修改 `.slang`/`.ron` `<500ms` 实时热刷新。
4. **Day 6–7 — 宿主 `wasmtime::Memory` 倒置零拷贝 + Schema Diff + `Winch/Epoch` 热更 + `3D-SoM` 框选桥**：
   * 跑通共享 SoA 页表反向分配在宿主 `wasmtime::Memory` 线性内存内、`PodComponent` (`#[repr(C, align(8))] + bytemuck::Pod`) 契约宏、**列级 Schema Diff 自动迁移器**（组件增删字段热重载零崩溃）以及 **`Wasmtime 35+` `Winch` (ARM64) + `Epoch Interruption`** 死循环 `<16ms` 熔断恢复；
   * 上线 `nomos_mcp` 首版 **4 合 1 `3D-SoM` 空间诊断面板**（去顶正交米制网格俯视图 + `[#ID]` 徽章 + 穿模/悬空热力图）与 macOS 窗口空格暂停鼠标射线框选桥，闭环验证 **“人类框选 `#14` 下达自然语言指令 $\rightarrow$ AI Agent 修改关系约束 `.ron` / 组件结构与逻辑 $\rightarrow$ `<0.5s` 保状态无损热更新”**。
