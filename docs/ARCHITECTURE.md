# 系统架构说明

PPR-MoE 是面向稀疏混合专家（MoE）大模型的按需专家分页、分级/弹性/原生稀疏 KV 管理、统一 Pass 规划、每实例冻结分派、`ppr-aos` 自动打包、UMA 比例化三档安全余量与异构协同推理引擎。本文档描述当前稳定基线（`v0.7.8`，基于上游 `llama.cpp b13362`）的最终架构设计。

---

## 1. 设计目标与核心不变式

1. **核心补丁与纯主线严格 `0 ggml/` diff**：
   - 核心适配补丁（`engine/router-trace.patch`、`engine/llama-cpu-ondemand.patch`）与 `PPR_GGML_EXT=none` 纯主线构建仅通过最小 `llama/` 适配补丁与单一共享核心库 `libppr-core.{so,dylib}`（`src/`、`include/ppr/`）挂载能力，**不改动上游 `ggml/` 任何算子或后端内核**；构建脚本强制校验 `reference_tree:ggml == tree:ggml`。
   - 极薄编译期扩展（`engine/ggml-ext/`，共 14 份）由 `scripts/ggml-ext.sh` 统一选择（已核准 GPU 目标在 `ondemand` 缺省下按版本化默认表 `v1.0` 展开，CPU 目标保持 `none`，随时可通过 `PPR_GGML_EXT=none` 回退纯主线），全部严守 **`0 ggml/include/ggml.h` diff** 并固化至 `BinaryBuildIdentity` 与 `build-manifest.json`，主线通过 `include/ppr/ggml_ext_bridge.hpp` 能力表解耦。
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
  subgraph Upper["上游 llama.cpp 最小适配层 (engine/*.patch, 核心补丁 0 ggml/ diff)"]
    LModel["llama-model / llama-mmap<br/>非专家常驻 · 专家 TENSOR_SKIP · 交集安全 munmap"]
    LCtx["llama-context / sched_reserve<br/>启动期 KV+投机联合规划 · 多并发微批 · 异常边界"]
    LGraph["llama-graph (build_moe_ffn)<br/>原生常驻直通 / 分页 GET_ROWS+MUL_MAT_ID / Cold-CPU / Level-B 异步分支"]
  end

  subgraph Core["PPR 核心引擎 (src/ & include/ppr/)"]
    Exec["HeteroExperts / CpuExperts<br/>六模块职责拆分 · S3-FIFO 防乒乓 · 热点画像热启"]
    CS["DeviceSlotPool (VRAM CS) + ElasticKvTail<br/><=4 GiB BankClass · 整数物理行弹性 L2 借槽"]
    HS["SlotPool (Host HS)<br/>2Q 分级 · 有界锁页 DMA · 顺序预热器 · 持久冷波 I/O 线程池"]
    Cold["CpuColdExecutor<br/>小批量冷专家零拷贝 CPU 协作 (含 verify 卸载)"]
    KV["KvBudgetBroker + KvPagedPool + KvB3Codec + KvSpillArena + StreamingKvPool<br/>L0-L4 自动规划 · M3-1/M3-2 冷热池 · QSA Streaming KV · 磁盘换页 · Prefix 索引"]
    Spec["SpecAdaptiveDraft + SlotMicrobatchSched<br/>投机自动串联 · 三阶 KV 退让 · 逐 slot D=0 休眠 · 三级公平调度"]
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

## 3. 硬件内存域分类、比例化三档余量与精确显存账本

运行时通过 `EnvClass` 与拓扑探测自动归类四类硬件内存域，并由联合规划器进一步划分为五类单源物理内存象限（`q1_full_res` / `q2_typec_upload` / `q3_typec_disk` / `q4a_uma_mid` / `q4b_uma_low`）：

| 类别 | 硬件特征 | 缓存与执行策略 |
|---|---|---|
| **Type A（高覆盖/全常驻独显）** | 独立 GPU，显存可装下全部或 `>= 80%` 专家 | 全常驻层原生直通（`q1_full_res`，`paged_floor = 0%`），零切图、零额外线程，自动旁路异步队列与 Cold-CPU；当存在少量分页专家（`env_host_hs_usable=1`）时保留完整 Host HS 池，避免剩余专家被迫回落 NVMe |
| **Type B（统一内存 UMA）** | 核显/大内存 UMA（Vulkan 或原生 HIP，含小 BIOS carveout 自动按 live 内存/GTT 核算）、Apple Silicon Metal、移动端 Vulkan UMA | 强 UMA 归类为 `strong_uma_gpu`，按 live 主机可用内存钳位，单池统一管理，**禁用冗余 Host HS、Cold-CPU、异步 H2D 与 Streaming KV**；按活跃工作集期望推算动态 `paged_floor`（非移动端 `q4a_uma_mid` 钳位 **`[55%, 65%]`**，按完整 `BankClassKey` 与可拆分 bank 上限核算并交错锁层；`q4b_uma_low` 与 Adreno 移动端守住 **`25%`** 止血底线，支持 `paged_floor_pct` 显式覆盖）；Metal 活跃分页层自动按 `max_slots_per_class=1023` 拆分以维持 `ne[2] <= 1024` `simdgroup_mm` GEMM 快路径；低内存分页 UMA 支持弹性 KV 尾段借用（Apple Metal 使用共享内存直接拷贝） |
| **Type C（独显 + 大主存）** | 独立 GPU 显存小于模型专家总量，但主机拥有较大 RAM | 启用 **VRAM CS + Host HS + NVMe** 三级分层；Upload-Bound（`q2_typec_upload`）与 Disk-Bound（`q3_typec_disk`）均按活跃工作集期望计算动态 `paged_floor`（非移动端钳位 **`[55%, 65%]`**，受 `4 GiB/role` 与 Host HS 钳位）；`Q2` 与 `Q3` 小专家（`<= 8 MiB/expert` 且未启用 `cold_cpu`）自动启用单流异步 H2D（关闭双分支消除图分裂税）；`Q3` 大专家（`> 8 MiB/expert`）或 `cold_cpu` 激活时自动开启逐角色 `NVMe ∥ H2D` 与热/冷双分支、Cold-CPU、锁页直连 DMA、顺序预热器与持久线程池异步冷波读 |
| **CPU Fallback（纯 CPU）** | 无 GPU 或显式 `-ngl 0` | 零 VRAM 触碰，通过 `CpuExperts` + `SlotPool` 分页按需执行（自动旁路 Streaming KV 与未使用 `.ppr-aos` 校验；Android 纯 CPU 同样计入动态 LMKD 压力保留） |

- **比例化三档 UMA 余量、6 平台内置偏移与桌面显存护栏（`PPR_DESKTOP_VRAM_GUARD=auto` + `PPR_DESKTOP_VRAM_HEADROOM_TIER` + `PPR_DESKTOP_VRAM_MAX_PCT`）**：
  - 全链统一经 `query_effective_device_vram()` 与 [desktop_budget.hpp](../include/ppr/desktop_budget.hpp) 贯穿 pre-KV、post-KV、B1 混合规划、Phase 5 提交前复核与 `device_slot_pool`，并辅以 `[ppr-vram-audit]` 运行期二次核账；
  - **UMA 比例公式（`tier_formula_version = "v2_clamped_ratio"`）**：以静态有效总内存 `T_eff` 为基数按 64 MiB 整数对齐计算比例余量（`low`：`5%/2.5%/7%/92%`、`medium`（默认/`auto`）：`8%/4%/11%/88%`、`high`：`12%/6%/16%/82%`；`T_eff >= 96 GiB` 省略 `pct_default`），**先加内置平台有符号偏移，再按平台绝对上下限截断**；显式 `max_pct` 语法接受 `[50.0, 99.5]`，运行期由硬安全上限强制钳位至 **`<= 98.0%`**（超限时记告警）；
  - **Linux 嵌套 `cgroup v2` 分域防穿底**：自动沿祖先 cgroup 链遍历收紧最严 `memory.max`/`memory.high`，宿主机域按宿主机 `MemTotal` 独立缩放底线、容器域按容器限额独立缩放底线，并对两域可用上限取最小交集（零双重扣减且不误伤大内存宿主机或小限额容器）；
  - **6 类 `UmaBudgetPlatform` 与正交显示探测**：自动探测 5 类 UMA 平台——`apple_silicon_uma`（偏移 `(-128M, -256M, -256M)` + Metal `recommendedMaxWorkingSetSize` 硬封顶；16 GiB `medium` 档 `gui_delta` 恰好为 `512 MiB`，大内存机型随总量按比例增长）、`linux_desktop_uma`（`(0, 0, 0)` + 嵌套/分域 `cgroup v2`）、`windows_desktop_uma`（`(+256M, +256M, +512M)` + DXGI `Budget - CurrentUsage` `os_cap`）、`android_mobile_uma`（`(+512M, 0, +768M)` + `med >= 1.50 GiB` 保底 + 动态 `lmkd` 压力保留贯穿 Phase 2/5 与纯 CPU 路径）、`other_uma`（`(+128M, +128M, +256M)` 保守兜底），以及独立 0 漂移 **`discrete_gpu`** 分支（`tier_formula_version = "discrete_gpu"`、`headroom_tier_effective = "auto"`、维持 `256 MiB` 驱动底线 + `1536 MiB` 桌面头寸）；平台维度与显示探测维度 `DisplayProbeState`（`Active` / `ConfirmedHeadless` / `Unknown`）严格正交解耦。同物理池多设备执行平台保守序与最严 `headroom_tier`（`High > Medium > Low`）并集；多张独立 GPU 在规划器内按各自独立物理池与逐卡显示状态核算保护头寸（并在传统单卡近似 `sysfs` 回退路径中仅对主卡 `d == 0` 扣减桌面头寸，避免副卡误判）；
  - **`headroom_tier` 信任门禁**：`medium` 与 `high` 免授权生效；**`low` 档必须由 `TrustedSystem`（`/etc/ppr/policy.toml`）或 `TrustedHost`（宿主 API）授予 `allow_uma_relax = true`**，未授权时 fail-soft 钳制回 `medium` 且 `recommended_r_bytes` 始终锚定 `Medium`/`High` 避免审计失真，Recipe 导出保 `headroom_tier` 严禁导出 `allow_uma_relax = true`。

---

## 4. 分级 KV 卸载、弹性 `-c` KV 与原生块稀疏 `Streaming KV`

单上下文主 KV 策略坚持严格互斥（`Full / B1`、`B2/M3` 分级、`Elastic KV` 尾段借用、`Streaming KV` 四选一），并统一接入 **7 层** `runtime_config` 覆盖优先级（`CLI > --config > --config-dir > rule_load > 环境变量 > --ppr-preset > 默认值`）：

1. **启动期联合规划（`VramPlacementPlanner::plan_kv_auto`）**：
   - 统一纳入可用显存/统一内存、专家保底（`e_floor`）、投机开关与标定后的 Draft/MTP 真实运行期池预留、逐层行宽对齐校验（`Q4_0`/`q3_ppr`/`q2_ppr` 32 对齐、`Q3_K` 256 对齐），以及无分配 `ggml_backend_dev_supports_op(GGML_OP_FLASH_ATTN_EXT, Q8_0)` 逐层实测探测（默认 `-fit on` 与 `-fit off` 一致；Adreno Vulkan 纳入 `Q8_0` FA 无条件黑名单）。
   - **五档自动选档序**：`L0_tier_a`（原生全精度）→ 有限 `auto q8_0` →（独显 `type_c` 重分页 `v_avail < 25% paged_exp` 且 `L2 > 15% v_avail` 且 Host RAM 免写盘装得下 `q3_ppr` 时优先直选 **`L3 M3-2 q3_ppr`** 保专家槽位，多卡路径采用两阶段对称预算核验）→ `L2 M3-1`（GPU 原生零切图 `q4_0` / `q3_k` 冷池）→ `L3 M3-2`（0 GPU 冷显存 Host `q3_ppr` + 运行时 SIMD/NEON 编解码）→ `L4 M3-2`（`q2_ppr`）→ `L3 + KvSpillArena` 磁盘换页 → `b1_hybrid` → `fail_closed`。
   - **热路径池化、并发共享 Host Warm 池与 GPU 量化融合 Gather**：`KvB3ColdPageStore` 采用 `std::shared_mutex` 零拷贝并发解码、锁外磁盘回读与离线编码；Host Warm 层采用并发跨层共享 `SharedWarmLru`（`std::shared_mutex` 并发读者 + 原子时间戳 Exact-LRU + 连续区间批量 `memcpy` + Prefill 末尾预热）；冷页降级、摘要、Warm 与 Mask 全路径统一使用工作窃取 CV 持久池、独显 `<= 16 MiB` 锁页暂存与分块 `get_n`/`set_n` 批传输，搭配零分配 `WarmLru`/`KvPagedPool`（`CellEpochDeduper`）与 `eviction_gen` $O(1)$ 校验；GPU Warm Cache 支持 `Q8_0` 0-diff 压缩（`-46.9%` VRAM）与可选 `{hip,cuda,vulkan}:kv_quant_warm`（`GGML_TYPE_I8` 存原始 `q3_ppr/q2_ppr` 字节、`-78.1%` Warm VRAM & H2D、0 CPU 解码、2/4-输入融合 `Warm+Hot -> F16` Gather）；`auto` 门控结合 `<= 1%` 超低挤占门控与内存内 6% 门控，在超主存负载上兼顾专家槽位与低开销 Warm Cache。
   - **多并发 B2 / M3 与 4K `O_DIRECT` 磁盘换页**：完整支持 `n_seq_max > 1`（GQA/MHA、Hybrid DeltaNet、ISWA）、跨层几何精确共享、满盘硬 RAM 上限保护与规划零溢出免开盘；`KvSpillArena` 支持可选 4 KiB `O_DIRECT` + `FS_NOCOW_FL` + 16 MiB 分块回读（受控写弹跳缓冲计入 `max_staged_bytes` 预算，`ENOSPC` 后冷却自动探活恢复，不支持 `O_DIRECT` 时自动回退缓冲 I/O，同时生效于 Prompt Cache 与 M3-2 B3 冷 KV，并通过 `"PSPC"` 扩展段零破坏持久化 `prompt_cache` `data_spec`）、标准 `llama.cpp` 原生快照往返（零私有格式）及 `KvPrefixIndex` 内存/磁盘联合前缀复用。
2. **弹性 `-c` KV 尾段原地借用（`ElasticKvTail`）**：
   - 启动时将百分比配置向上取整固化为逐张量**整数物理行边界表**，将空闲 KV 尾段原地借作同 GPU 分页专家 L2 缓存（0 `malloc/free`、0 显存碎片、0 改图），自动支持独显分页 MoE、低内存分页 Type B UMA 与 `-np > 1 --kv-unified`；
   - 专家→KV 回收仅在批次入口执行，脏片由永零 L1 `guard_slot` 执行同 GPU D2D（或 Metal 共享内存 `memset`）归零，反向归还严守连续尾部滞回安全界。
3. **原生块稀疏注意力 `Streaming KV`（`StreamingKvPool`，面向 `Qwen4` QSA 独显单序列与 `-np > 1 --kv-unified` 多槽）**：
   - 将完整原始 KV 保存在 Host HS，仅在 GPU CS 维护紧凑活跃槽池（默认管理页 `low / G=4` 对齐 `kpool=4`，三档 `low/medium/high` 可选，鸽笼 `safe_attn_q_subchunk()` 数学 0 溢出，按硬件显存自适应 `safe_prefill_ubatch_limit()`）；
   - 通过 Pinned Staging 连续打包 + 批量 H2D + 原生 `ggml_set_rows` GPU Scatter（Vulkan 后端量化/BF16 自动回退安全合并直写避开 `F16` 别名转换损坏）、S3-FIFO 抗扫描与 $O(N)$ `EvictCursors`、自适应多线程 `pack_memcpy`、环形预译及 Ping-Pong 双缓冲 `NOW/AHEAD` 异步打包流水线隐藏 CPU/H2D 开销；
   - 完整支持 `draft-mtp` 投机验证（`1 <= n_tok <= 16` 原位 GPU 直写与 $O(\log N + K)$ 精确 `seq_rm` 失效）、`-np > 1 --kv-unified` 统一多槽并发、原生完整快照往返及中断/溢出后台线程确定性排空；在非 QSA 模型、Type B UMA（严守纯内存护栏）与非统一多流下自动安全旁路。

---

## 5. 自动投机串联、三阶 KV 退让与异构性能优化

1. **投机自动选择、轻量 EAGLE-3 接入与三阶 KV 退让（`PPR_SPEC_AUTO=auto`）**：
   - 按模型能力自动组合 `ngram-mod`（0 VRAM）、`ngram-mod,draft-mtp`（内置 NextN，经架构门控）、**`ngram-mod,draft-eagle3`**（传入兼容 EAGLE-3 头 `-md <eagle3.gguf>`）或 `ngram-mod,draft-simple`（常规外挂 `-md`），按提供者维护独立自适应投机桶，并在显式 `--spec-type` 无需外部模型时早期剪枝无用 `-md`；
   - **显式 `-md` 与隐式自动发现区分**：用户显式传入 `-md`/`-hfd`/INI `model-draft` 时外部 Draft 优先于内置 MTP；隐式自动发现（`-hf` 仓库或 `--models-dir` 本地目录扫描，经 `common_preset::ppr_auto_discovered_draft` 与子进程受控 `PPR_INTERNAL_AUTO_DRAFT=1` 透传）在目标自带 NextN 时自动让位内置 MTP 以节省显存，且 `--models-dir` 多 sidecar 按 `mtp- > dspark- > dflash- > eagle3-`、同级首分片 `-00001-of-`、字典序对齐上游优先级；
   - **EAGLE-3 前后置双层门禁与元数据驱动显存估算**：`validate_eagle3_draft_compat()`、`llama_ppr_arch_supports_eagle3()`（46 个 `t_layer_inp` + 22 个 `t_h_nextn` 架构）与加载后无条件 `llama_ppr_validate_loaded_eagle3()`（校验 `LLM_ARCH_EAGLE3`、几何、逻辑层数、张量形状与 `d2t` 后端值域 `[0, n_vocab)`）覆盖全路径（含 `--spec-auto off`/`exact`/显式 `draft-eagle3`），不兼容时 `auto` 优雅退化至内置 MTP 或 `ngram-mod` 并回收滞留预留，`on` 严格 fail-closed；`estimate_external_draft_vram()` 按 `layers + 1` 槽位口径核算真实权重/KV、未裁剪 `lm_head` logits 与目标 GPU-0 次级预留；同步加固 `accept()` 被拒槽清理、`common_speculative_on_seq_{rm,cp,shift}` 状态同步、混合架构 `spec_ckpt` `data_spec` 回放与多并发共享 `n_batch` 公平限额；
   - 当精确 KV 无法在预算内与重型外挂 Draft 共存时，执行**三阶自动退让**（第一阶：若目标自带已验证内置 NextN 先退让至更轻量的 `ngram-mod,draft-mtp`；第二阶：仍不足则卸载 NextN/外挂 Draft 保留 0-VRAM `ngram-mod`；第三阶：连 `ngram-mod` 亦超限时跳过 MTP 直接退让全部投机并自动切入 `L2/L3/L4`）；显式 `--spec-type` 仍保持 fail-closed。
   - 配合分页感知自适应投机步长 `D`（`rel_acc`）、逐 slot 3 状态 `D=0` 休眠/唤醒、**并发自适应投机门控（`--spec-concurrency-gate auto`）**（`S=1` 全速、`S=2` 限幅 `<= 2`、`S>=3` 跳过 Draft 并由 `draft-mtp` 有界 Host 延迟追赶 `<= 1024` tokens）与 **`prompt_cache` `data_spec` 内存/磁盘持久化**；**混合批次解码优先预填充封顶（`--mixed-batch-prefill-cap auto`）**在存在活跃解码槽时收紧混批预填充上限，大幅降低长尾 `ITL MAX`。
2. **专家缓存与 I/O 管线优化**：
   - **$O(1)$ S3-FIFO 防乒乓、跨类槽位重排与 `PPRHOT01` 热启**：`freq`（`2q`）槽池以 `weakest_prot` $O(1)$ 缓存 + `prob_slots` $O(1)$ 交换删除消除大池全表扫描，按单层局部 `max_f` 在显著 Prefill→Decode 边界归一化；同预算混量化模型启动时自动通过 `rebalance_bank_class_slots_for_ubatch()` 跨类微调槽数防少数类触发 `safe_ubatch` 断崖；盘读分页象限（`Q3/Q4a/Q4b && paged_layers > 0 && freq_2q`）自动启用 `prefill_protect_decode_hot` 保护既有 Decode Protected 热槽位；可选 10 KiB `PPRHOT01` 热点画像压低冷启首请求 TTFT。
   - **4K 对齐 AoS 只读侧车与启动期自动打包（`PPRAOS01 v2` / `ppr-pack-aos` / `aos_cache="auto_pack"`）**：支持离线或启动期按需将 `[gate|up|down]` 打包为 4 KiB 对齐只读侧车（含头/分片纳秒身份表/目录尾部 SHA-256、跨机时钟兼容的 2 秒 `ctime` 竞态时间窗保护、每角色 64-bit XXH64 与全打包载荷 `packed_payload_sha256`，源 GGUF 只读防覆盖）。默认 `aos_cache="auto"` 仅执行只读探测（先检同目录 `<model>.ppr-aos` 再检 `aos_cache_dir` 确定性缓存），损坏或源 GGUF 篡改自动透明回退源 GGUF；显式开启 `aos_cache="auto_pack"` 时配 5 道工程护栏（仅 `Q3`/`Q4a`/`Q4b` 盘读分页态触发、Phase 2 / `--ppr-dry-run` 严格零写盘、`statvfs` 空间/权限预检 fail-soft、`<target>.lock` `flock` 并发互斥 + 死 PID `.tmp.*` 清理、`ExpertSource::open_with_aos_sidecar_path()` 不可变克隆只读视图零竞态挂载），将单专家 3 角色随机读收敛为精确 `1.000` 次连续读（NVMe IOPS 降 `3.0×`）。
   - **持久冷波线程池 + 有界锁页 DMA + Metal 共享直拷**：Linux 缓冲冷波改派持久线程池规避 `io_uring_enter` 同步拷贝停顿；HIP/CUDA 按 256 MiB 分带锁页直连 DMA；Apple Silicon Metal 跳过临时 `MTLBuffer` 与 GPU blit 实现零拷贝直读直拷。
   - **`llama-server` 专家感知微批调度（`SlotMicrobatchSched`）**：在真实分页层 `> 0` 时启用合批摊销、前缀排序与三级公平相位分离。
3. **多架构与缩放量化**：统一支持 `qwen3moe`、`qwen3next`、`qwen2moe`、`qwen4`（原生块稀疏 QSA）、`glm4moe`、`deepseek2`、`gpt-oss`（`MXFP4`）、`olmoe`、`nemotron_h_moe`（Mamba-2 Hybrid）、`inkling2_loop`（循环物理层 `0/0` 零图重分配）与 `gemma4`，以及 `NVFP4` / `F8_E4M3` 分页 per-expert `.scale` / `.input_scale`（常驻 `.bias` 与 F32 `.scale` 完整放行）。

---

## 6. Pass 规划、执行账本、每实例冻结分派与 `ggml-ext` 扩展架构

- **统一 Pass 规划与五类物理内存象限（单一共享 `libppr-core`）**：
  - `pass_registry.{hpp,cpp}`、`toml_config.{hpp,cpp}`、`pass_composition.{hpp,cpp}`、`pass_planner.{hpp,cpp}` 与 `pass_joint_solver.{hpp,cpp}` 统一承担请求合并、依赖与冲突裁决、五类物理内存象限分类、工作集动态 `paged_floor`、KV 让渡专家拐点闭环定价与最大合法 `cs_ratio ∈ {0.50, 0.35, 0.25}`、未锁定自动 Draft 驻留跌幅剪枝（显式 `-md` 与 `--spec-type` 严格豁免）、象限感知异步管线偏好（`Q2`/`Q3` 小专家 `<= 8 MiB/exp` 且未开 `cold_cpu` 时优先 `single_stream_async_h2d`，大专家保持双分支流水线）、盘读象限 `prefill_protect_decode_hot` 每设备自动热保护、Phase 2/5 `aos_autopack_plan` / `aos_sidecar_receipt`、`pool_budgets[]` / `per_device[]` 比例三档与偏移审计以及三类导出合同；
  - `ExpertSource` 按物理张量谓词拆分四互斥守恒字节桶（独立隔离 Host 驻留 PLE/Engram 大查表与 NextN MTP 尾层权重），使独显 Dry-Run 非专家预算偏差压降至 `<= 0.001%`，同时 UMA 保持 100% 统一池核算与超限 Fail-Closed 护栏；
  - `execution_ledger.{hpp,cpp}`（`ModelRootOwnershipLedger` / `ContextRootOwnershipLedger` / `PostLoadLedger`）分离模型根与上下文根所有权，校验实绑、物理分配根、复用证明与编译期 `BinaryBuildIdentity`；
  - `action_contracts.{hpp,cpp}`、`rule_engine.{hpp,cpp}` 与 `hot_switch_controller.{hpp,cpp}` 统一字段安全点合同与运行期热切换：`facts.os`（`"linux"|"macos"|"android"|"windows"|"other"`）、`facts.uma_platform`（按主设备/主池索引解析）与 `facts.host_ram_total_mib`（按嵌套 `cgroup v2` 截断）在 **`stage="load"` 与 `stage="runtime"` 均只读可读**且对枚举字面量执行编译期域校验，`[match].os`（`--profile-match-os`）提供预加载 fail-closed 匹配；`stage="runtime"` 规则在加载期直接拒绝 Pass 级 `enable`/`disable` 及非白名单字段，运行期可写白名单严格限定为 `spec.runtime_control.concurrency_gate` 与 `sched.slot_batching.mixed_prefill_cap`；
  - `runtime_coordinator.{hpp,cpp}` 统一进程内显式状态通道与跨子进程共享物理池串行准入（`RouterPoolAdmissionCoordinator`）。
- **每实例冻结分派（Per-Context Dispatch，零进程全局可变表）**：
  - **形态 A · PPR 自有热路径 `OpsTable`（[instance_dispatch.hpp](../include/ppr/instance_dispatch.hpp)，`0 ggml/` diff）**：在单个 `llama_context` / 设备实例上于 Phase 4 一次性冻结四组 POD 函数指针表（`MoeEvictOps`、`MoeTransferOps`、`KvStreamMoveOps`、`KvWarmGatherOps`），冻结后二次改写直接 fail-closed；Phase 5 强制核验 `Declared == Bound && frozen == true`（含逐卡 `per_device_evict`）并导出只读 `instance_ops_bindings`；
  - **形态 B · 底层 `ggml-ext` ABI 2 每实例 `KernelTuningFlag` 位掩码（`0 ggml/include/ggml.h` diff）**：升级 `hip:rdna3_mmvq`（`fix` 无条件常驻 + `[Standard, Tuned]` 2 项静态核发射表）、`vulkan:inkling2_fusion`（引入每实例 `ppr_inkling2_fusion_override` 优先控制，默认 `-1` 时仅兼容回退只读环境变量 `GGML_VK_DISABLE_INKLING2_FUSION`）与 `vulkan:mmid_small_batch`（独立私有头 `ggml-vulkan-ppr-mmid.h` + 高位 bit `0x10000` 零新增着色器门控）至 **ABI 2**；由 `manual-only` `G4` Pass `[pass.backend.kernel_tuning]`（禁入 `auto` 与运行期白名单）声明目标变体，经 `OpBridge::bind_backend_tuning()` / `query_backend_tuning()` 执行每后端上下文绑定与 Phase 5 多卡回读终检，跨后端或缺失扩展按 `capability_device_inapplicable` / `capability_missing_g6_rebuild_required` fail-closed，导出只读 `kernel_tuning_bindings`。

| 层级 | 修改范围 | 定位与约束 |
|---|---|---|
| **核心适配与纯主线（`PPR_GGML_EXT=none`，强制 `0 ggml/` diff）** | 仅 `src/`、`include/ppr/`（单一共享 `libppr-core`）与 `engine/*.patch` | 核心补丁与 `none`/CPU 构建的承载层；升级上游 `llama.cpp` 零 `ggml/` 冲突 |
| **可选通用调度层（`engine/ggml-ext/common/`）** | 仅 `ggml` 调度钩子（`0 ggml.h` diff） | 配合异步 H2D 动态跳过空热/冷分支；通过 `scripts/ggml-ext.sh` 确定性管理 |
| **单后端扩展（`engine/ggml-ext/backends/<backend>/`，共 13 份 + 通用 1 份 = 14 份）** | 单后端完全解耦补丁（`0 ggml.h` diff，配编译期 ABI `#error` 守卫与 `build-manifest.json`） | 已核准 GPU 目标在 `ondemand` 下经 `v1.0` 默认表展开（CPU 目标默认 `none`），覆盖 HIP/CUDA/Vulkan 异步 H2D、量化 Warm Cache 融合 Gather、HIP QSA/多槽早退/RDNA3 MMVQ、Adreno Vulkan `ABI 2` 量化修复、Vulkan `Inkling-2` 融合与小批 MoE 及 Metal `top_k_rows`；随上游合入可平滑退场 |
