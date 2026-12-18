# PPR-MoE

面向稀疏混合专家（MoE）大模型的 `llama.cpp` 专家粒度分页、分级 KV 卸载、弹性 KV 借用与异构协同推理扩展。基于上游 `llama.cpp`（当前基线 `b13362`）构建，默认主线严格维持 **`0 ggml/` diff**，支持以 `PPR_EXPERTS=1` 直接接入 `llama-server` 与 `llama-cli`（默认 `-fit on` 与 `-fit off` 均已完整适配），覆盖 Linux（CPU / Vulkan / HIP / CUDA，含大内存统一内存 UMA 原生 `GGML_HIP`）、macOS（Metal / CPU）与 Android（CPU / Vulkan），全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 核心能力（`v0.6.12`）

- **按需专家分页、多级缓存、自适应 `paged_floor` 与 4K AoS 侧车**：支持单/多片 GGUF 路由专家按需加载、$O(1)$ S3-FIFO 防乒乓与分层 Prefill→Decode 频次归一化、拓扑/RAM/4 GiB 分块上限自适应 `paged_floor`（独显 Upload-Bound 最高 `60%` 消除长文 H2D 抖动，UMA/紧 RAM 守 `25%`）、跨 `BankClass` 整层阈值槽位重排、有界锁页直连 DMA、`PPRHOT01` 热点画像热启、离线 4 KiB 对齐只读 AoS 侧车（`ppr-pack-aos` / `PPRAOS01 v2` / `PPR_AOS_CACHE`，逐角色 64-bit XXH64 运行期校验与源 GGUF 纳秒身份绑定，单专家 1 次读降 `3×` IOPS）与低覆盖独显 Cold-CPU 协作；支持多架构（`qwen3moe` / `qwen3next` / `qwen2moe` / `qwen4` / `glm4moe` / `gpt-oss MXFP4` / `olmoe` / Mamba-2 Hybrid / 2-Role 融合与循环层）与缩放专家（`NVFP4` / `F8_E4M3`）。
- **分级 KV 卸载、原生块稀疏 `Streaming KV` 与弹性 `-c` KV 尾段借用**：
  - 统一启动期联合规划自动落档（`L0` 原生 / 有限 `auto q8_0` / `L2 M3-1 q4_0|q3_k` GPU 零切图 / `L3–L4 M3-2 q3_ppr|q2_ppr` + 可选 `KvSpillArena` 4 KiB `O_DIRECT` 磁盘换页），重分页独显自动优选 `L3 M3-2` 归还 2–3 GiB 专家显存；热路径全面池化（`std::shared_mutex` 并发读、锁外磁盘回读/编码、独显 `<= 16 MiB` 锁页暂存、全路径 `get_n`/`set_n` 批传输）；支持 Stage 3A `Q8_0` 0-diff 压缩 Warm Cache（`-46.9%` VRAM）与弹性 `-c` KV 尾段借用，全面支持 `-np > 1` 多并发；
  - 新增面向原生块稀疏注意力（`Qwen4` QSA 独显单序列）的 **`Streaming KV`（`PPR_KV_STREAMING=1`）**：默认 `G=4` 粒度、Pinned Staging 批上传 + GPU Scatter（Vulkan 量化/BF16 自动走安全原生写入）、S3-FIFO + $O(N)$ `EvictCursors`、`NOW/AHEAD` Ping-Pong 异步打包流水线、投机解码与原生完整快照支持（与 `B2/M3`、`Elastic KV` 互斥，UMA 与 `-np > 1` 自动旁路）。
- **自动投机串联与两阶段 KV 退让**：`--ppr-preset balanced|throughput` 自动按模型能力选入 `ngram-mod`、`ngram-mod,draft-mtp`（内置 NextN）或 `ngram-mod,draft-simple`（外挂 `-md`），支持逐 slot `D=0` 休眠/唤醒与超预算两阶段自动退让至 `L3/L4` 长上下文。
- **可选编译期 `PPR_GGML_EXT` 扩展（默认全关闭，全部 9 份均严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫）**：支持 `common:sched`、`{hip,cuda,vulkan}:async_h2d`（确定性零预测异步 H2D 重叠，Disk-Bound `level_2b` 自动启用）、`vulkan:adreno_q4k`（`ABI 2` 移动端 Vulkan 全量化 `unpack8` 与 `Q8_0` FA 修复）、`{hip,cuda}:kv_quant_warm`（`ABI 2` GPU 量化 Warm Cache + 4-输入融合 `Warm+Hot -> F16` Gather，Warm VRAM & H2D 降 `-78.1%`）、**`hip:fattn_kv_rows`**（HIP `FlashAttention over kv_rows` + RDNA3 量化优先 `fattn-tile` + CDNA 守卫）与 **`hip:rdna3_mmvq`**（RDNA3 `B=2..8` 多 token `MUL_MAT_ID` 提速与 `q4_K`/`q5_K` 偶数行竞争修复）。

---

## 性能实测与对应优化开关说明

> 下表均已移除具体整机/芯片硬件型号，仅按**内存域分类与显存/内存容量**呈现；全部桌面端测试均在 `PPR_DESKTOP_VRAM_GUARD=auto` 安全护栏下完成（20 GiB 独显全程 100ms 显存占用严守 `< 94%` / `< 19,200 MiB`）。完整跨平台一致性矩阵与详尽数据见 [docs/BENCHMARKS_AND_VALIDATION.md](docs/BENCHMARKS_AND_VALIDATION.md)。

### 1. Type C 独显 + 大主存（20 GiB VRAM + 96 GiB RAM，Linux HIP）

| 模型规模与场景 | Prefill (`tok/s`) | Decode (`tok/s`) | 关键收益 / 精度核验 | 对应优化开关与编译扩展 |
|---|---:|---:|---|---|
| **35B-A3B QSA MoE**（29.8 GiB，内置 NextN）`4K+256` | — | **`59.4`**（`nospec`） / **`80.0`**（`draft-mtp`） | 较旧默认 **`+25.3%` / `+42.9%`**；5 扩展 `auto` **`79.9`** 零双分支税 | 默认 `PPR_EXPERTS=1 PPR_AUTO_OPT=on`（自动 `paged_floor=60%` + $O(1)$ `freq` + 1536 MiB 护栏）+ `PPR_GGML_EXT="hip:fattn_kv_rows,hip:rdna3_mmvq"` |
| **35B-A3B QSA MoE** `108K F16`（`-c 131072`） | **`800.1`** / **`778.9`**（MTP） | **`50.5`** / **`66.6`**（MTP） | Prefill 较旧版 **`+53.1% / +59.6%`**；4 组探针（含 917K 驱逐）**16/16 0-bit 一致**，原生快照 15/15 0-diff | **`PPR_KV_STREAMING=1`**（默认 `G=4`、`CS=32K`、内置 `NOW/AHEAD` 流水线）+ `hip:fattn_kv_rows,hip:rdna3_mmvq` |
| **35B-A3B QSA MoE** `200K Q8_0 (MTP)` / `512K Q4_0` | **`775.5`** / **`727.7`** | **`65.1`** / **`46.7`** | 省 **`1.8–2.7 GiB` VRAM**（专家常驻 `+12%..+21%`），`Q4_0` `+50.6%`，100% NIAH | **`PPR_KV_STREAMING=1`** + `-ctk/-ctv q8_0\|q4_0` + `hip:fattn_kv_rows,hip:rdna3_mmvq` |
| **30B-A3B MoE**（17.3 GiB）`8K` / `128K (32K ctx)` | **`773.1`** / **`786.0`** | **`77.16`** / **`29.92`** | `128K` 借用 `1,536` 槽（`5.21 GiB`），2/2 NIAH PASS | `--ppr-preset balanced`（自动 `PPR_KV_OFFLOAD_MODE=auto` + `PPR_KV_ELASTIC_BORROW=auto` + `PPR_SPEC_AUTO=auto`） |
| **80B-A3B Hybrid MoE**（45.2 GiB）`8K` / `64K (34K ctx)` | `113.3` / **`822.9`** | **`68.88`**（热态） / **`12.30`** | `34K` NIAH PASS；`62.8K` 磁盘换页热路径池化 Prefill **`+43.3%`** | `--ppr-preset balanced`（Host HS 温热缓存 + `L0 F16` / 磁盘换页自动 `Stage 2A` + `ngram-mod`） |
| **68 GiB MoE**（内置 NextN）`48K` / `53K` / `128K` | `128K`: **`38.7`**（较 `48K` **`4.25×`**） | `48K`: `6.23`；`53K AUTO`: 延迟 **`-8.5%`** | `128K` 保 `814` 槽（DRM `89.8%`）；4K AoS 侧车 IOPS 降 **`3.0×`**（`pp +7.7%`）；跨类重排热 Prefill **`11.72×`** | `--ppr-preset balanced`（超预算两阶段退让 → `L3 M3-2`）+ **`ppr-pack-aos`（`PPR_AOS_CACHE=auto`）** + `PPR_GGML_EXT="hip:kv_quant_warm"`（自动解锁 `AUTO W=32`） |
| **235B-A22B MoE**（133 GiB）`8K` / `36K` / `128K` | `128K`: **`18.65`** | `8K`: `1.77`；`36K AUTO`: 延迟 **`-16.7%`**（`P95 -22.1%`） | 超主存 Disk-Bound 稳跑 `128K`（保 `838` 槽、NIAH PASS），Warm VRAM 降 **`-78.1%`** | `--ppr-preset balanced`（自动 `PPR_HETERO_COLD_CPU=auto` + `PPR_DIRECT_IO=auto` + `L3 M3-2`）+ `PPR_GGML_EXT="common:sched,hip:async_h2d,hip:kv_quant_warm"` |

### 2. 统一内存（Type B UMA）与多卡独显实测

| 硬件域与内存规格 | 模型规模与上下文 | 实测吞吐与验证结果 | 对应优化开关与编译扩展 |
|---|---|---|---|
| **高带宽桌面 UMA（128 GiB，Linux Vulkan / HIP）** | `30B-A3B` `8K / 32K / 64K`；`16K M3-2` 量化 Warm | Vulkan：`8K` **`78.58 tg`**、`32K`（`16K ctx`）**`319.4 pp / 46.87 tg`**、`64K`（`32K ctx`）**`219.1 pp / 31.76 tg`**（3/3 NIAH），`-np 4 / -np 8` 短请求达 **`85.04 / 103.80 agg tok/s`**；HIP 16K 融合 Warm Gather 提速 **`+36.5%`**（`24.4 → 33.3 tok/s`，Warm VRAM **`-78.1%`**） | 稳态吞吐首选 **Vulkan `core-0diff`** + `--ppr-preset balanced`（自动 `level_0_bypass` / `paged_floor=25%`）；需更低冷启动或融合量化 Warm 时改用 **HIP** + `PPR_GGML_EXT="hip:kv_quant_warm"` |
| **双 16 GiB 多卡独显 + 30 GiB RAM（Linux CUDA）** | `30B` / `80B` / `235B` 多卡切层与长上下文 | 全路径全词表 **`bit_diffs=0`**；单卡开启 `ABI 3` 锁页同步提速 **`+5.55%`**（`11.71 → 12.36 tok/s`）；双卡支持 **`320K auto`** 分级 KV | `-sm layer --ppr-preset balanced` + `PPR_GGML_EXT="common:sched,cuda:async_h2d"` + `--pinned-sync 1`（`PPR_CUDA_PINNED_SYNC=1`，可选叠加 `cuda:kv_quant_warm`） |
| **桌面紧内存 UMA（16 GiB，macOS ARM64 Metal）** | 超物理内存 `30B-A3B`（17.3 GiB）与 `35B-A3B`（25.78 GiB，内置 NextN） | `30B` `4K` **`10.61 tg`**、`64K (8.6K ctx)` **`185.1 pp`**；`35B` `4K code` **`22.56 tg`**、`32K (4.3K ctx)` **`91.2 pp / 11.60 tg`**（NIAH PASS，系统 `pageouts` 仅 `46–114` 页） | **Metal `core-0diff`** + `--ppr-preset balanced`（自动启用 `PPR_METAL_DIRECT_SHARED=1` + `F_NOCACHE` + 低内存弹性 KV 尾段借用 + `ngram-mod,draft-mtp`） |
| **移动端紧内存 UMA（12 GiB，Android ARM64）** | 超机身总内存 `30B-A3B Q4_K_M`（17.3 GiB）`4K` / `16K` | 零手工参数跑通 `4K` **`1.02 tg`**（`auto ngram-mod` 较无投机 **`+70%`**）与 `16K` NIAH 精确召回（峰温 `37.0 °C`，0 LMK）；默认 F16/MMVQ 算子探针 `Q4_K`/`Q6_K`/`Q4_0` 全通 | **`PPR_GGML_EXT="vulkan:adreno_q4k"`**（`ABI 2`）+ `--ppr-preset balanced`（自动 `safe_ubatch=8` 与 `-fa auto` 护栏；无扩展或精确对照直接 `-ngl 0` 走 ARM64 CPU） |

### 3. 核心优化开关与场景预设速查

| 类别 | 开关 / 入口 | 作用与推荐场景 |
|---|---|---|
| **一键预设** | `--ppr-preset balanced\|exact\|throughput`（`llama-cli` 用 `PPR_PRESET=...`） | **`balanced`（推荐默认）**：自动联开 `auto` 分级 KV、弹性 KV、自动投机与专家感知微批调度；**`exact`**：同后端逐字节无损对照（关闭 Cold-CPU 与有损 KV 降级，纯 CPU 另加 `--no-repack`）；**`throughput`**：在 `balanced` 上开启锁页同步（`pinned-sync=1`） |
| **自动拓扑调优与显存护栏** | `PPR_AUTO_OPT=on\|off`、`PPR_DESKTOP_VRAM_GUARD=auto\|on\|off`、`PPR_DESKTOP_VRAM_MAX_PCT` | 默认 `PPR_AUTO_OPT=on` 按硬件内存域自动选定 `paged_floor`、$O(1)$ `freq` 替换、Host HS 预热与 `level_1`/`level_2b` 门控；Linux 独显主卡默认留 `1536 MiB` 桌面显存护栏，可通过 `PPR_DESKTOP_VRAM_MAX_PCT=50.0..99.5` 设百分比红线（`0\|off\|auto\|none` 可在高优先级层显式关闭） |
| **原生块稀疏 `Streaming KV`** | `PPR_KV_STREAMING=1`、`PPR_KV_STREAMING_GRANULARITY=low\|medium\|high`、`PPR_KV_STREAMING_CS_TOKENS` | 面向 `Qwen4` QSA 独显单序列 64K–512K 超长上下文（默认 `low` `G=4`、`CS=32K` + `NOW/AHEAD` 流水线，支持 `draft-mtp` 与原生快照）；UMA 与 `-np > 1` 自动旁路，与 `B2/M3`/`Elastic` 互斥 |
| **分级 / 弹性 KV 与磁盘换页** | `PPR_KV_OFFLOAD_MODE=auto\|tier_a\|b1_hybrid\|b2_paged`、`PPR_KV_ELASTIC_BORROW=auto`、`PPR_KV_B3_WARM_DTYPE=auto\|q8_0\|quant_ext`、`PPR_KV_SPILL_DIRECT_IO=on` | `balanced` 自动按预算切入 `L0 / auto q8_0 / L2 M3-1 / L3–L4 M3-2` 与弹性尾段借用；配合 `PPR_KV_DISK_DIR` + `PPR_KV_RAM_BUDGET` + `PPR_KV_DISK_BUDGET` 启用 `KvSpillArena` 磁盘换页（`O_DIRECT` 零 OS 页缓存污染） |
| **4K AoS 侧车与直连 I/O** | `ppr-pack-aos`、`PPR_AOS_CACHE=auto\|off\|<path>`、`PPR_DIRECT_IO=auto` | 超主存 Disk-Bound 巨型 MoE 离线将 3 角色打包为单次 4K 读（IOPS 降 `3.0×`、`PPRAOS01 v2` 运行期逐角色 XXH64 校验，损坏透明回退源 GGUF） |
| **可选编译期扩展** | `PPR_GGML_EXT="..."`（编译期传入，默认全关保 `0 ggml/` diff） | 按需组合：`hip:fattn_kv_rows,hip:rdna3_mmvq`（RDNA3 QSA/量化提速）、`{hip,cuda}:kv_quant_warm`（M3-2 Warm VRAM `-78.1%` 融合 Gather）、`common:sched,{hip,cuda,vulkan}:async_h2d`（Disk-Bound 异步重叠与 `ABI 3` 锁页同步）、`vulkan:adreno_q4k`（移动端 Vulkan 量化修复） |

> 完整启动命令、配置文件（`--config` / `--config-dir`）与**按模型架构 / 量化格式 / 设备拓扑分类的优化适配指南**请参见 [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)。

---

## 项目导航

### 文档
- [编译与部署说明](docs/BUILD_AND_DEPLOY.md)：环境依赖、跨平台与 `PPR_GGML_EXT` 构建命令、`--ppr-preset` 场景预设、**模型架构 / 量化格式 / 设备拓扑已验证优化适配指南**、`llama-server` / `llama-cli` 启动示例与配置速查。
- [系统架构说明](docs/ARCHITECTURE.md)：硬件内存域分类（Type A/B/C/CPU）、引擎适配机制、分级/弹性/原生稀疏 KV、自动投机协同、异构 Cold-CPU 协作与可选 `ggml-ext` 扩展边界。
- [测试与验证结果](docs/BENCHMARKS_AND_VALIDATION.md)：跨平台数值一致性（SHA-256 逐字节对比 / 0-bit 探针 / 精度门禁）、多架构矩阵与典型硬件配置长上下文/多模型实测吞吐。

### 目录结构
- `src/`、`include/ppr/`：按需专家加载、多级槽位池、分级与弹性 KV、自适应投机控制、微批调度、设备后端抽象与运行时配置实现。
- `engine/`：上游 `llama.cpp` 默认 `0 ggml/` diff 适配补丁（`router-trace.patch`、`llama-cpu-ondemand.patch`）及可选编译期扩展目录 `engine/ggml-ext/`。
- `scripts/`：跨平台构建脚本（`build-linux-{cpu,vulkan,hip,cuda}`、`build-macos`、`build-android`）、可选扩展解析脚本（`ggml-ext.sh`）与上游固定版本清单（`llama-pin.env`）。
- `CMakeLists.txt`：跨平台 CMake 构建配置。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。

---

## 写在最后

闲暇时间 vibe 出来的练手项目，感谢哈基米大人和防御龙大人的神力。  
越往后做越发现，一开始的不少设想都是闭门造车，最后能真正跑通落地的，兜兜转转还是前人走过很多遍的路子。
