# 系统架构说明

PPR-MoE 是面向稀疏混合专家（MoE）大模型的按需专家分页与异构协同推理引擎。本文档描述当前稳定基线（基于上游 `llama.cpp b12992`）的最终架构设计。

---

## 1. 设计目标与核心不变式

1. **主线严格 `0 ggml/` diff**：
   - 所有默认构建与核心运行时均仅修改 `llama/` 轻薄适配层与独立核心库（`src/`、`include/ppr/`），**不改动上游 `ggml/` 任何算子或后端内核**。
   - 全部跨平台构建脚本强制校验 `reference_tree:ggml == tree:ggml`，保障跨后端通用性与低冲突升级上游 `llama.cpp`。
2. **真实路由无损与可审计双档语义**：
   - 不裁剪专家、不篡改门控路由权重、不改变模型数学结构。
   - **同后端精确档**（Type A / Type B / 高覆盖 Type C / CPU / 显式 `PPR_HETERO_COLD_CPU=off`）：在相同有效 `n_ubatch` 下，与原生 `llama.cpp` 保持同后端原始输出 **SHA-256 逐字节一致**。
   - **低覆盖异构协作档**（Type C 启用 Cold-CPU）：由 CPU/GPU 并行计算冷/热专家并在节点输出端累加合并，维持高精度数值门禁，大幅降低 PCIe 权重搬运。
3. **受控有限驻留与失败封闭（Fail-Closed）**：
   - 模型加载阶段在完成元数据与非专家张量定位后，通过交集安全卸载（`unmap_fragment()`）将路由专家字节区间从进程 `mmap` 映射中释放，推理期仅保留非专家权重映射，专家权重完全按需在有界槽位池内分页加载与淘汰；容量不足、算子不支持、文件身份变化或配置非法时明确报错拒绝，不静默降级或破坏桌面/系统稳定性。
4. **后端无关核心**：
   - 核心池化与调度库（`ppr-source`、`ppr-runtime`）不包含具体 GPU 厂商头文件，通过统一 `DeviceSlotBackend` 接口与运行期能力探测适配 HIP、CUDA、Vulkan、Metal 及纯 CPU。

---

## 2. 模块分层与执行数据流

```mermaid
flowchart TB
  subgraph Upper["上游 llama.cpp 最小适配层 (engine/*.patch, 0 ggml/ diff)"]
    LModel["llama-model / llama-mmap<br/>非专家常驻 · 专家 TENSOR_SKIP · 交集安全 munmap"]
    LCtx["llama-context / sched_reserve<br/>精确显存账本 · 多并发批阶段 · 异常边界"]
    LGraph["llama-graph (build_moe_ffn)<br/>直通原生常驻层 / 分页 GET_ROWS+MUL_MAT_ID / Cold-CPU 分支"]
  end

  subgraph Core["PPR 核心执行器 (src/ & include/ppr/)"]
    Exec["HeteroExperts / CpuExperts<br/>按层槽位规划 · H2D/Cold-CPU/I/O 三线调度"]
    CS["DeviceSlotPool (VRAM CS)<br/><=4 GiB 分块 BankClass · 2Q/TinyLFU · 滞回防乒乓"]
    HS["SlotPool (Host HS)<br/>SoA 槽位池 · Cold/Warm 2Q · 有界锁页 DMA · P2 预热器"]
    Cold["CpuColdExecutor<br/>小批量 (1..16 tokens) 冷专家零拷贝 CPU 协作"]
    Pred["RouterSignalTap + SsPrefetchController (可选)<br/>BypassPrefetchRingTarget / UnifiedCsTarget · 收益门控"]
  end

  subgraph IO["存储与设备抽象"]
    Src["ExpertSource + BatchIoUring<br/>单/多片 GGUF · 能力探测 (io_uring/pread + O_DIRECT/F_NOCACHE)"]
    Dev["DeviceSlotBackend<br/>HIP / CUDA / Vulkan / Metal / HostMock"]
  end

  LModel --> Src
  LCtx --> Exec
  LGraph --> Exec
  Exec --> CS
  Exec --> HS
  Exec --> Cold
  Exec --> Pred
  CS --> Dev
  HS --> Src
  Pred --> Src
```

### 关键模块职责
- **引擎适配层（`engine/llama-cpu-ondemand.patch`、`engine/router-trace.patch`）**：
  - 在 `llama_model_base::create_tensor()` 统一拦截各 MoE 架构的路由专家权重（`TENSOR_SKIP`），并在加载完成前解除对应专家字节区间的 `mmap` 映射，避免推理期将数十至上百 GiB 专家权重驻留于进程页缓存；同时保持非专家权重（Attention、Embedding、Shared Experts、Norm、Bias、常驻 Scale）按原生路径加载。
  - 加固 `llama-mmap.cpp:unmap_fragment()`：仅对 `[first, last) ∩ mapped_fragments` 内向页对齐交集执行 `munmap()`，首次 `munmap()` 前预分配片段容器容量保证异常安全，且在 `munmap()` 失败时保留原片段避免 VMA 泄漏。
  - 在 `llama_context::sched_reserve()` 完成 KV Cache / SSM / Compute 空间测量后再触发 `HeteroExperts` 延迟分配；在 `graph_compute()` 边界建立 C API 异常防火墙。
- **存储源与异步 I/O（`expert_source.{hpp,cpp}`、`io_uring_ring.{hpp,cpp}`、`batch_io_uring.{hpp,cpp}`）**：
  - 支持单文件与多分片 GGUF（含跨分片层），加载期校验文件身份（`st_dev`/`st_ino`/长度）与量化块边界；
  - 运行期自动探测 `io_uring` 与 `O_DIRECT`（Linux）/ `F_NOCACHE` + `F_RDAHEAD=0`（macOS）能力，自动退化至对齐 `pread` 线程池，支持按分片与偏移有序合并读。
- **槽位池与设备后端（`slot_pool.*`、`device_slot_pool.*`、`device_backend.*`、`pinned_ring.*`）**：
  - 按 `(role_count, types, shapes, scale_layout)` 归类为 `BankClass`，每块设备分配严格 `<= 4 GiB`（同时受 Vulkan `maxStorageBufferRange` 等硬件上限约束）；
  - 统一使用 `ggml_backend_buft_get_alloc_size()` 对齐后端量化行填充（如 `MATRIX_ROW_PADDING`），并预留 `+1 guard_slot` 确保无越界访问。

---

## 3. 硬件内存域分类与预算治理

运行时通过 `EnvClass` 与设备拓扑探测自动识别四类硬件内存域，并在 `PPR_AUTO_OPT=on` 下自动匹配最优执行策略：

| 类别 | 硬件特征 | 缓存与执行策略 |
|---|---|---|
| **Type A（高覆盖独显）** | 独立 GPU，显存可覆盖绝大部分或全部专家 | 全常驻直通原生张量（`R_d`），零切图回调、保留完整 GPU Graph 吞吐；禁用 Cold-CPU 与冗余 Host HS |
| **Type B（统一内存 UMA）** | 大内存核显/iGPU、Apple Silicon Metal、移动端 Vulkan UMA | 归类为 `strong_uma_gpu`，单池统一管理，**禁用冗余 Host HS 双份拷贝与 Cold-CPU**；按真实可用系统内存（Linux `/proc/meminfo` + `cgroup v2`、macOS `host_statistics64`、Android LMKD 余量）核算安全预算 |
| **Type C（低覆盖独显 + 大主存）** | 独立 GPU 显存小于模型专家总量，但主机拥有较大 RAM | 启用 **VRAM CS + Host HS + NVMe** 三级分层；按驻留率与并发度联动启用小批量 Cold-CPU 协作、有界锁页 Host HS 直连 DMA 与 P2 低优先级预热器 |
| **CPU Fallback（纯 CPU）** | 无 GPU 或显式 `-ngl 0` | 零 VRAM 触碰，通过 `CpuExperts` + `SlotPool` 分页按需执行，与原生 `llama.cpp` 逐字节一致 |

### 精确显存账本与混合常驻/分页（延迟至 `sched_reserve()`）
1. 优先核算并锁定：非专家模型常驻显存 + 真实 KV Cache / SSM 缓冲 + `split_only=true` 干跑测得的计算图工作区（附安全系数）+ 驱动杂项预留 + `PPR_DESKTOP_VRAM_GUARD` 桌面安全余量（Linux 主动检测 Wayland/X11/DRM 显示器与 sysfs VRAM 占用，macOS 预留 WindowServer 余量，Android 预留系统合成器余量）。
2. 从净可用专家预算中：
   - 若整模型专家可装入，全部走**原生常驻直通层**（不建 `slot_map` / `GET_ROWS`，零切图税）；
   - 若需分页，先为每个溢出 `BankClass` 保障最低运行槽位，剩余净预算优先将高价值层固化为常驻直通层；
   - 根据溢出类最小槽位数计算安全 `n_ubatch` 上限（支持自适应拆分微批，防止大 prefill 撑爆槽位池）。

---

## 4. 关键性能优化机制（第 0 层 `0 ggml/` diff）

1. **三温分级缓存与防乒乓（Type C）**：
   - Host HS 采用 2Q 分级（Cold 试探区 ~20% + Warm 保护区 ~80%），配合互斥倾向联动（专家进入 VRAM CS 时将 Host HS 副本降级为 Cold 优先回收；从 VRAM CS 驱逐时将其 Host HS 副本提升为 Warm）；
   - VRAM CS 采用频率保护 `2Q / TinyLFU` + 晋升滞回阈值 + 晋升宽限窗口 + 驱逐冷却期，抑制 `HS <-> CS` 反复换入换出。
2. **有界锁页 Host HS 直连 GPU DMA（`PPR_PINNED_HS_CAP_MIB`）**：
   - 在 HIP / CUDA 独显模式下，对 `host_hs` 槽位按页对齐并通过运行期 `dlopen`（`hipHostRegister` / `cudaHostRegister`）以 256 MiB 分带锁页，保留系统安全内存底线；
   - H2D 直接从锁页 Host HS 发起，以 RAII `ReadPinLease` 跨层保活至下次同步完成，彻底绕过中间 `staging_buf_` 拷贝；遇驱动锁页上限自动无损回退。
3. **P2 低优先级后台顺序预热器（`PPR_HS_WARMER`）**：
   - 仅填充 Host HS 空闲槽位（严格 0 驱逐），未消费预热槽标记为最低优先级随时让位给真实需求；
   - 结合 Linux `IOPRIO_CLASS_IDLE` 与 `250 ms` 空闲防抖窗口，活跃推理期自动让路；`sync` 模式可在服务启动阶段顺序预热消除冷盘随机读长尾。
4. **Type C 小批量 Cold-CPU 协作与并发联动阈值**：
   - 在 `1 <= n_tokens <= 16` 且低覆盖 Type C 场景下，VRAM 命中专家在 GPU 执行，未命中冷专家由 `CpuColdExecutor` 直接在 Host HS 原地通过多线程 `ggml_mul_mat_id` 执行并合并结果（将每层数十 MB 权重 H2D 降为百 KB 级激活传输）；
   - `auto` 阈值与并发度联动：单并发（`-np 1`）驻留 `< 25%` 开启，多并发（`-np >= 2`）驻留 `< 55%` 开启，兼顾高覆盖单路精确性能与多并发总吞吐；线程数自动收敛以避免内存带宽争抢。
5. **Apple Silicon Metal 共享缓冲直读零拷贝（`PPR_METAL_DIRECT_SHARED`）**：
   - 通过 `mach_vm_region` + 保护槽 64-bit 魔数回环安全探针验证 Metal 共享缓冲可直写后，需求存储 I/O 直接写入目标共享 Bank，辅以同步更新，消除每专家临时 `MTLBuffer` 分配与 GPU blit 开销。
6. **单模型多并发（`-np 1..10`）与流隔离**：
   - 并发请求共享 VRAM CS、Host HS 与非专家权重缓存；混合 prefill/decode 微批按全序列严格分类，单路 SSE 中途取消仅清理所属流状态，不中断其余活跃请求。

---

## 5. 多架构与缩放量化支持

- **统一多架构拦截**：通过模型创建阶段的集中专家拦截与上游 `build_experts()` 统一承载多种 MoE 结构（包括 3-Role `gate/up/down` 与 2-Role 融合/无门控专家、驻留 `.bias`、循环/虚拟层共享物理层等），已在 `qwen3moe`、`qwen3next`、`qwen2moe`、`glm4moe`、`gpt-oss`（`MXFP4` + Attention Sinks + 偏置）与 `olmoe` 上完成验证。
- **缩放专家（`NVFP4` / `F8_E4M3`）**：完整支持标量、per-expert 与 per-channel `.scale` 及 `.input_scale`，按 scale 布局划分 `BankClass`，保留模型精度策略（如 `general.tensor_extra.prec_a4=false`）；加载与分配前通过 `ggml_backend_dev_supports_op()` 对目标后端做真实形状算子探测，不支持的组合直接 fail-closed 拦截。

---

## 6. 可选跨层路由预测预取（Opt-In）

- **定位与门控**：属于默认关闭的显式启用能力，仅在有效总驻留处于中等受限区间（约 `18%–35%`）且存在存储空闲窗口时，利用存储空闲带宽提前预取后续层缺失专家；高驻留或存储满载时由 `gate=auto` 自动静默退避。
- **零额外同步信号采集（`RouterSignalTap`）**：在 `on_copy_slot_map()` 复用读取路由 ID 的同一同步屏障搭便车读回当前层小体积 router logits，避免破坏 `topk_moe` 算子融合；无订阅者时零开销。
- **零驱逐旁路落盘目标（`PrefetchTarget`）**：
  - **Type C / 带 Host HS 的 Type B**：使用独立有界 `BypassPrefetchRingTarget`（按并发度与内存预算动态扩展，默认 `8..16` 槽），仅在真实需求命中时转入按需池，实现 **0 次 Host HS Warm 驱逐**；
  - **紧内存 Type B UMA（`host_hs == 0`）**：使用 `UnifiedCsTarget`，基于无锁原子驻留位图去重与有界旁路环实现 **0 次统一内存 CS 驱逐**；
  - 多并发下按 `seq_id` 独立维护流状态、跨流去重聚合，并在单路取消时精确撤回该流未执行预取任务。

---

## 7. 三层 `ggml/` 扩展架构边界

为在性能演进与上游可维护性之间保持清晰纪律，引擎优化按以下三层边界划分：

| 层级 | 修改范围 | 定位与约束 |
|---|---|---|
| **第 0 层（主线默认，强制 `0 ggml/` diff）** | 仅 `src/`、`include/ppr/` 与 `engine/*.patch`（`llama/` 适配层） | 当前全部默认构建、发布与跨平台能力的承载层；上游 `llama.cpp` 升版零 `ggml/` 冲突 |
| **第 1 层（通用调度层，可选独立补丁）** | 仅 `ggml` 通用图调度层，不触碰具体硬件后端内核 | 仅在实测确认跨后端共性调度开销成为显著瓶颈时按需评估（如条件跳过空合并分支、原生 pre-op 槽准备回调）；关闭时可无损退回第 0 层 |
| **第 2 层（单后端专项，完全解耦的可选补丁）** | 按单后端独立拆分的按需补丁 | 仅用于单后端底层特化或上游暂缺算子，严禁反向耦合主线构建；随上游合入可随时平滑退场 |
