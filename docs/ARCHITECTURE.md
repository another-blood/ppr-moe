# 系统架构说明

PPR-MoE 是面向稀疏混合专家（MoE）大模型的按需专家分页、分级/弹性/原生稀疏 KV 管理及异构协同推理引擎。本文档描述当前稳定基线（`v0.6.17`，基于上游 `llama.cpp b13362`）的最终架构设计。

---

## 1. 设计目标与核心不变式

1. **默认主线严格 `0 ggml/` diff**：
   - 所有默认构建仅通过最小 `llama/` 适配补丁与独立核心库（`src/`、`include/ppr/`）挂载能力，**不改动上游 `ggml/` 任何算子或后端内核**；全部构建脚本强制校验 `reference_tree:ggml == tree:ggml`。
   - 极薄可选编译期扩展（`engine/ggml-ext/`）默认全关闭，启用时亦严守 **`0 ggml/include/ggml.h` diff**，主线通过 `include/ppr/ggml_ext_bridge.hpp` 能力表解耦。
2. **真实路由无损与可审计语义日志（`[ppr-numeric]`）**：
   - 不裁剪专家、不篡改门控路由权重、不改变模型数学结构；初始化完成后统一输出 `[ppr-numeric]` 标明 `effective_mode`（`exact` / `exact_with_async_h2d` / `approximate_kv` / `collaborative`）与精确/稀疏 KV 状态。
   - **同后端精确档**（显式使用 `--ppr-preset exact` / `PPR_PRESET=exact`，或未触发近似 KV 且 `[ppr-numeric]` 报告 `kv_exact=1 cold_cpu=0`）：在同后端、相同有效 KV 类型、`n_ubatch`、线程数与 token 轨迹下（纯 CPU 须加 `--no-repack`），与原生 `llama.cpp` 保持同后端原始输出 **SHA-256 逐字节一致**。
   - **低覆盖异构协作档**（Type C 启用 Cold-CPU）：CPU/GPU 并行计算冷/热专家并在输出端合并，大幅削减 PCIe 权重搬运。
3. **受控有限驻留与失败封闭（Fail-Closed）**：
   - 模型加载后通过交集安全卸载（`unmap_fragment()`）释放路由专家 `mmap` 映射，推理期仅保留非专家映射，专家与冷 KV 均在受控有界预算内按需分页与回收；任何不兼容组合、非法配置或介质损坏均 fail-closed 报错，不静默破坏数值或桌面显存。
4. **后端无关与零重依赖**：
   - 核心库不含厂商专属头文件，通过统一 `DeviceSlotBackend` 接口与运行期探测适配 HIP、CUDA、Vulkan、Metal 与纯 CPU，全平台内置便携 SHA-256，零 SQLite3 / OpenSSL 外部依赖。

---

## 2. 模块分层与执行数据流

```mermaid
flowchart TB
  subgraph Upper["上游 llama.cpp 最小适配层 (engine/*.patch, 默认 0 ggml/ diff)"]
    LModel["llama-model / llama-mmap<br/>非专家常驻 · 专家 TENSOR_SKIP · 交集安全 munmap"]
    LCtx["llama-context / sched_reserve<br/>启动期 KV+投机联合规划 · 多并发微批 · 异常边界"]
    LGraph["llama-graph (build_moe_ffn)<br/>原生常驻直通 / 分页 GET_ROWS+MUL_MAT_ID / Cold-CPU / Level-B 异步分支"]
  end

  subgraph Core["PPR 核心引擎 (src/ & include/ppr/)"]
    Exec["HeteroExperts / CpuExperts<br/>六模块职责拆分 · S3-FIFO 防乒乓 · 热点画像热启"]
    CS["DeviceSlotPool (VRAM CS) + ElasticKvTail<br/><=4 GiB BankClass · 整数物理行弹性 L2 借槽"]
    HS["SlotPool (Host HS)<br/>2Q 分级 · 有界锁页 DMA · P2 预热器 · 持久冷波 I/O 线程池"]
    Cold["CpuColdExecutor<br/>小批量冷专家零拷贝 CPU 协作 (含 verify 卸载)"]
    KV["KvBudgetBroker + KvPagedPool + KvB3Codec + KvSpillArena + StreamingKvPool<br/>L0-L4 自动规划 · M3-1/M3-2 冷热池 · QSA Streaming KV · 磁盘换页 · Prefix 索引"]
    Spec["SpecAdaptiveDraft + SlotMicrobatchSched<br/>投机自动串联 · 两阶段 KV 退让 · 逐 slot D=0 休眠 · 三级公平调度"]
  end

  subgraph IO["存储与设备抽象"]
    Src["ExpertSource + BatchIoUring<br/>单/多片 GGUF · io_uring/pread + O_DIRECT/F_NOCACHE"]
    Dev["DeviceSlotBackend + GgmlExtBridge<br/>HIP / CUDA / Vulkan / Metal / HostMock"]
  end

  LModel --> Src
  LCtx --> Exec
  LCtx --> KV
  LCtx --> Spec
  LGraph --> Exec
  Exec --> CS
  Exec --> HS
  Exec --> Cold
  CS --> Dev
  HS --> Src
  KV --> Dev
```

---

## 3. 硬件内存域分类与精确显存账本

运行时通过 `EnvClass` 与拓扑探测自动归类四类硬件内存域：

| 类别 | 硬件特征 | 缓存与执行策略 |
|---|---|---|
| **Type A（高覆盖/全常驻独显）** | 独立 GPU，显存可装下全部或 `>= 80%` 专家 | 全常驻层原生直通，零切图、零额外线程，自动旁路异步队列与 Cold-CPU；当存在少量分页专家（`env_host_hs_usable=1`）时保留完整 Host HS 池，避免剩余专家被迫回落 NVMe |
| **Type B（统一内存 UMA）** | 核显/大内存 UMA（Vulkan 或原生 HIP，含小 BIOS carveout 自动按 live 内存/GTT 核算）、Apple Silicon Metal、移动端 Vulkan UMA | 强 UMA 归类为 `strong_uma_gpu`，按 live 主机可用内存钳位，单池统一管理，**禁用冗余 Host HS、Cold-CPU 与 Streaming KV**；强 UMA（按每卡排除 Adreno 移动 GPU）`paged_floor` 提升至 `60%`（按完整 `BankClassKey` 与可拆分 bank 上限核算、动态比例交错锁层），Metal 活跃分页层自动按 `max_slots_per_class=1023` 拆分以维持 `ne[2] <= 1024` `simdgroup_mm` GEMM 快路径，Adreno 移动 GPU 守 `25%`；低内存分页 UMA 支持弹性 KV 尾段借用（Apple Metal 使用共享内存直接拷贝） |
| **Type C（独显 + 大主存）** | 独立 GPU 显存小于模型专家总量，但主机拥有较大 RAM | 启用 **VRAM CS + Host HS + NVMe** 三级分层；Upload-Bound 自动提升 `paged_floor` 最高至 `60%`（受 `4 GiB/role` 与 Host HS 钳位，且 `level_1` 自动关闭异步 H2D 双分支消除同步税）；Disk-Bound 自动开启逐角色 `NVMe ∥ H2D` + 热/冷双分支、Cold-CPU、锁页直连 DMA、P2 顺序预热器与持久线程池异步冷波读 |
| **CPU Fallback（纯 CPU）** | 无 GPU 或显式 `-ngl 0` | 零 VRAM 触碰，通过 `CpuExperts` + `SlotPool` 分页按需执行（自动旁路 Streaming KV 与未使用 `.ppr-aos` 校验） |

- **桌面显存护栏与唯一容量查询（`PPR_DESKTOP_VRAM_GUARD=auto` + `PPR_DESKTOP_VRAM_MAX_PCT`）**：全链统一经 `query_effective_device_vram()` 与唯一真源 `compute_effective_desktop_headroom()`（Linux 独显主显示卡默认 `1536 MiB`，Apple Silicon `macos_windowserver_uma` 默认 `512 MiB`、Intel macOS 保持 `1536 MiB`，硬底线 `512 MiB`；多卡仅主卡 `d == 0` 扣减桌面头寸且副卡禁用单卡近似 `sysfs` 回退）贯穿 pre-KV、post-KV、B1 混合规划与 `device_slot_pool`，并辅以 `[ppr-vram-audit]` 运行期二次核账；主动感知 Wayland/X11/DRM 显示器、macOS WindowServer、Android LMKD 及 Linux `cgroup v2` 内存上限。

---

## 4. 分级 KV 卸载、弹性 `-c` KV 与原生块稀疏 `Streaming KV`

单上下文主 KV 策略坚持严格互斥（`Full / B1`、`B2/M3` 分级、`Elastic KV` 尾段借用、`Streaming KV` 四选一），并统一接入 6 层 `runtime_config` 优先级（低优先级环境变量不覆盖高优先级 CLI 选项）：

1. **启动期联合规划（`VramPlacementPlanner::plan_kv_auto`）**：
   - 统一纳入可用显存/统一内存、专家保底（`e_floor`）、投机开关与标定后的 Draft/MTP 真实运行期池预留、逐层行宽对齐校验（`Q4_0`/`q3_ppr`/`q2_ppr` 32 对齐、`Q3_K` 256 对齐），以及无分配 `ggml_backend_dev_supports_op(GGML_OP_FLASH_ATTN_EXT, Q8_0)` 逐层实测探测（默认 `-fit on` 与 `-fit off` 一致；Adreno Vulkan 纳入 `Q8_0` FA 无条件黑名单）。
   - **五档自动选档序**：`L0_tier_a`（原生全精度）→ 有限 `auto q8_0` →（独显 `type_c` 重分页 `v_avail < 25% paged_exp` 且 `L2 > 15% v_avail` 且 Host RAM 免写盘装得下 `q3_ppr` 时优先直选 **`L3 M3-2 q3_ppr`** 保专家槽位，多卡路径采用两阶段对称预算核验）→ `L2 M3-1`（GPU 原生零切图 `q4_0` / `q3_k` 冷池）→ `L3 M3-2`（0 GPU 冷显存 Host `q3_ppr` + 运行时 SIMD/NEON 编解码）→ `L4 M3-2`（`q2_ppr`）→ `L3 + KvSpillArena` 磁盘换页 → `b1_hybrid` → `fail_closed`。
   - **热路径池化、Stage 2A 并发共享 Warm 与 Stage 3 量化融合 Gather（Stage 2A / 2B / 3A / 3B / 3C）**：`KvB3ColdPageStore` 采用 `std::shared_mutex` 零拷贝并发解码、锁外磁盘回读与离线编码；Stage 2A 统一使用 `SharedWarmLru`（`std::shared_mutex` 并发读者 + 原子时间戳 Exact-LRU + 连续区间批量 `memcpy` + Prefill 末尾预热）；冷页降级、摘要、Warm 与 Mask 全路径统一使用工作窃取 CV 持久池、独显 `<= 16 MiB` 锁页暂存与分块 `get_n`/`set_n` 批传输，搭配零分配 `WarmLru`/`KvPagedPool`（`CellEpochDeduper`）与 `eviction_gen` O(1) 校验；支持 Stage 3A `Q8_0` 0-diff 压缩 Warm Cache（`-46.9%` VRAM）与 Stage 3B/3C 可选 `{hip,cuda,vulkan}:kv_quant_warm`（`GGML_TYPE_I8` 存原始 `q3_ppr/q2_ppr` 字节、`-78.1%` Warm VRAM & H2D、0 CPU 解码、2/4-输入融合 `Warm+Hot -> F16` Gather 消除 `hot get_rows + cast + concat`）；`auto` 门控结合 `<= 1%` 超低挤占门控与内存内 6% 门控，在超主存负载上既护专家槽又能解锁低开销 `quant_ext` Warm Cache。
   - **多并发 B2 / M3 与 4K `O_DIRECT` 磁盘换页**：完整支持 `n_seq_max > 1`（GQA/MHA、Hybrid DeltaNet、ISWA）、跨层几何精确共享、满盘硬 RAM 上限保护与规划零溢出免开盘；`KvSpillArena` 新增可选 4 KiB `O_DIRECT` + `FS_NOCOW_FL` + 16 MiB 分块回读（受控写弹跳缓冲计入 `max_staged_bytes` 预算，`ENOSPC` 后支持冷却自动探活恢复，不支持 `O_DIRECT` 时自动回退缓冲 I/O，同时生效于 Prompt Cache 与 M3-2 B3 冷 KV，并通过 `"PSPC"` 扩展段零破坏持久化 `prompt_cache` `data_spec`）、标准 `llama.cpp` 原生快照往返（零私有格式）及 `KvPrefixIndex` 内存/磁盘联合前缀复用。
2. **弹性 `-c` KV 尾段原地借用（`ElasticKvTail`）**：
   - 启动时将百分比配置向上取整固化为逐张量**整数物理行边界表**，将空闲 KV 尾段原地借作同 GPU 分页专家 L2 缓存（0 `malloc/free`、0 显存碎片、0 改图），自动支持独显分页 MoE、低内存分页 Type B UMA 与 `-np > 1 --kv-unified`；
   - 专家→KV 回收仅在批次入口执行，脏片由永零 L1 `guard_slot` 执行同 GPU D2D（或 Metal 共享内存 `memset`）归零，反向归还严守连续尾部滞回安全界。
3. **原生块稀疏注意力 `Streaming KV`（`StreamingKvPool`，面向 `Qwen4` QSA 独显单序列与 `-np > 1 --kv-unified` 多槽）**：
   - 将完整原始 KV 保存在 Host HS，仅在 GPU CS 维护紧凑活跃槽池（默认管理页 `low / G=4` 对齐 `kpool=4`，三档 `low/medium/high` 可选，鸽笼 `safe_attn_q_subchunk()` 数学 0 溢出，按硬件显存自适应 `safe_prefill_ubatch_limit()`）；
   - 通过 Pinned Staging 连续打包 + 批量 H2D + 原生 `ggml_set_rows` GPU Scatter（Vulkan 后端量化/BF16 自动回退安全合并直写避开 `F16` 别名转换损坏）、S3-FIFO 抗扫描与 $O(N)$ `EvictCursors`、自适应多线程 `pack_memcpy`、环形预译及 Ping-Pong 双缓冲 `NOW/AHEAD` 异步打包流水线隐藏 CPU/H2D 开销；
   - 完整支持 `draft-mtp` 投机验证（`1 <= n_tok <= 16` 原位 GPU 直写与 `O(log N + K)` 精确 `seq_rm` 失效）、`-np > 1 --kv-unified` 统一多槽并发、原生完整快照往返及中断/溢出后台线程确定性排空；在非 QSA 模型、Type B UMA 与非统一多流下自动安全旁路。

---

## 5. 自动投机串联、两阶段退让与异构性能优化

1. **投机自动选择、轻量 EAGLE-3 接入与三阶 KV 退让（`PPR_SPEC_AUTO=auto`）**：
   - 按模型能力自动组合 `ngram-mod`（0 VRAM）、`ngram-mod,draft-mtp`（内置 NextN，经架构门控）、**`ngram-mod,draft-eagle3`**（传入兼容 EAGLE-3 头 `-md <eagle3.gguf>`）或 `ngram-mod,draft-simple`（常规外挂 `-md`），按提供者维护独立自适应投机桶，并在显式 `--spec-type` 无需外部模型时早期剪枝无用 `-md`；
   - **显式 `-md` 与隐式自动发现区分**：用户显式传入 `-md`/`-hfd`/INI `model-draft` 时外部 Draft 优先于内置 MTP；隐式自动发现（`-hf` 仓库或 `--models-dir` 本地目录扫描，经 `common_preset::ppr_auto_discovered_draft` 与子进程受控 `PPR_INTERNAL_AUTO_DRAFT=1` 透传）在目标自带 NextN 时自动让位内置 MTP 以节省显存，且 `--models-dir` 多 sidecar 按 `mtp- > dspark- > dflash- > eagle3-`、同级首分片 `-00001-of-`、字典序对齐上游优先级；
   - **EAGLE-3 前后置双层门禁与元数据驱动显存估算**：`validate_eagle3_draft_compat()`、`llama_ppr_arch_supports_eagle3()`（46 个 `t_layer_inp` + 22 个 `t_h_nextn` 架构）与加载后无条件 `llama_ppr_validate_loaded_eagle3()`（校验 `LLM_ARCH_EAGLE3`、几何、逻辑层数、张量形状与 `d2t` 后端值域 `[0, n_vocab)`）覆盖全路径（含 `--spec-auto off`/`exact`/显式 `draft-eagle3`），不兼容时 `auto` 优雅退化至内置 MTP 或 `ngram-mod` 并回收滞留预留，`on` 严格 fail-closed；`estimate_external_draft_vram()` 按 `layers + 1` 槽位口径核算真实权重/KV、未裁剪 `lm_head` logits 与目标 GPU-0 次级预留（`llama_ppr_set_next_context_spec_target_vram_reserve()`）；同步加固 `accept()` 被拒槽清理、`common_speculative_on_seq_{rm,cp,shift}` 状态同步、混合架构 `spec_ckpt` `data_spec` 回放与多并发共享 `n_batch` 公平限额；
   - 当精确 KV 无法在预算内与重型外挂 Draft 共存时，执行三阶自动退让（Stage 1a：若目标自带已验证内置 NextN 先尝试退让至更轻量的 `ngram-mod,draft-mtp`；Stage 1b：仍不足则卸载 NextN/外挂 Draft 保留 0-VRAM `ngram-mod`；Stage 2：连 `ngram-mod` 亦超限时跳过 MTP 直接退让全部投机并自动切入 `L2/L3/L4`）；显式 `--spec-type` 仍保持 fail-closed。
   - 配合分页感知自适应投机步长 `D`（`rel_acc`）、逐 slot 3 状态 `D=0` 休眠/唤醒、**并发自适应投机门控（`--spec-concurrency-gate auto`）**（`S=1` 全速、`S=2` 限幅 `<= 2`、`S>=3` 跳过 Draft 并由 `draft-mtp` 有界 Host 延迟追赶 `<= 1024` tokens 消除不必要副模型前向）与 **`prompt_cache` `data_spec` 内存/磁盘持久化**，避免低接受率或高并发场景放大冷专家与验证扇出开销；**混合批次解码优先预填充封顶（`--mixed-batch-prefill-cap auto`）**在存在活跃解码槽时收紧混批预填充上限，大幅降低长尾 `ITL MAX`。
2. **专家缓存与 I/O 管线优化**：
   - **$O(1)$ S3-FIFO 防乒乓、跨类槽位重排与 `PPRHOT01` 热启**：`freq`（`2q`）槽池以 `weakest_prot` $O(1)$ 缓存 + `prob_slots` $O(1)$ 交换删除消除大池全表扫描，按单层局部 `max_f` 在显著 Prefill→Decode 边界归一化避免压碎中层或连续批处理热点；同预算混量化模型启动时自动通过 `rebalance_bank_class_slots_for_ubatch()` 跨类微调槽数防少数类触发 `safe_ubatch` 断崖；可选 10 KiB `PPRHOT01` 热点画像显著压低冷启首请求 TTFT。
   - **离线 4K 对齐 AoS 只读侧车（`PPRAOS01 v2` / `ppr-pack-aos`）**：可选离线将 `[gate|up|down]` 按专家打包为 4 KiB 对齐只读侧车（含头/分片纳秒身份表/目录尾部 SHA-256、2 秒竞态时间窗保护、每角色 64-bit XXH64 与全打包载荷 `packed_payload_sha256`，源 GGUF 只读防覆盖），运行期经 `PPR_AOS_CACHE=auto` 透明启用并在全读路径校验逐角色 XXH64（损坏或源 GGUF 篡改自动透明回退源 GGUF，支持 `PPR_AOS_VERIFY=full` 强制全验），将单专家 3 角色随机读收敛为精确 `1.000` 次连续读（NVMe IOPS 降 `3.0×`）。
   - **持久冷波线程池 + 有界锁页 DMA + Metal 共享直拷**：Linux 缓冲冷波改派持久线程池规避 `io_uring_enter` 同步拷贝停顿；HIP/CUDA 按 256 MiB 分带锁页直连 DMA；Apple Silicon Metal 跳过临时 `MTLBuffer` 与 GPU blit 实现零拷贝直读直拷。
   - **`llama-server` 专家感知微批调度（`SlotMicrobatchSched`）**：在真实分页层 `> 0` 时启用合批摊销、前缀排序与三级公平相位分离。
3. **多架构与缩放量化**：统一支持 `qwen3moe`、`qwen3next`、`qwen2moe`、`glm4moe`、`gpt-oss`（`MXFP4`）、`olmoe` 与 Mamba-2 Hybrid，以及 `NVFP4` / `F8_E4M3` 分页 per-expert `.scale` / `.input_scale`。

---

## 6. 非对称可选 `ggml-ext` 扩展架构

| 层级 | 修改范围 | 定位与约束 |
|---|---|---|
| **默认主线（`core-0diff`，强制 `0 ggml/` diff）** | 仅 `src/`、`include/ppr/` 与 `engine/*.patch` | 全部默认构建、发布与跨平台能力的承载层；升级上游 `llama.cpp` 零 `ggml/` 冲突 |
| **可选通用调度层（`engine/ggml-ext/common/`）** | 仅 `ggml` 调度钩子（`0 ggml.h` diff） | 配合异步 H2D 动态跳过空热/冷分支；默认关闭 |
| **可选单后端扩展（`engine/ggml-ext/backends/<backend>/`，共 13 份 + 通用 1 份 = 14 份）** | 单后端完全解耦补丁（`0 ggml.h` diff，配编译期 ABI `#error` 守卫） | 提供 HIP/CUDA/Vulkan 确定性零预测异步 H2D（含 HIP/CUDA `ABI 3` 单核页锁定同步）、HIP/CUDA/Vulkan 量化 Warm Cache 融合 Gather（`kv_quant_warm`）、HIP `ABI 1` `FlashAttention over kv_rows`（含 AMD WMMA `MMA_F16` Prefill、RDNA3 量化 `fattn-tile` 优选与 CDNA `MFMA` 守卫）、HIP `ABI 1` 多槽非统一 KV `bias_indexed` `KV_max` 早退（`fattn_bias_scan_mask`）、HIP `ABI 1` RDNA3 多 token `MUL_MAT_ID` 提速与 `q4_K`/`q5_K` 竞争修复（`rdna3_mmvq`）、Adreno Vulkan `ABI 2` 全量化 `unpack8` / `Q8_0` FA 补丁、Vulkan `ABI 1` 6 类 `Inkling-2` 融合着色器（含 `VEC4`/`MAX_T=8`）、Vulkan `ABI 1` 小批 MoE 3D dispatch 与 `MUL_MAT_ID_MUL` 融合（`mmid_small_batch`）及 Metal `ABI 1` 原生 `ggml_internal_top_k_rows` + `kv_rows + fa_vec` 内存/广播 mask 修复（`metal:top_k_rows`）；随上游合入可平滑退场 |
