# 测试与验证结果

本文档汇总当前主线 `v0.6.17`（基于 `llama.cpp b13362`，默认主线严格 `0 ggml/` diff；标注可选 `ggml-ext` 扩展处共 14 份均严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫）在多平台硬件配置上的数值一致性、长上下文召回（NIAH）、并发稳定性与吞吐实测结果。说明中仅保留无品牌的硬件芯片型号、内存/显存容量及操作系统类型与版本，已剥离整机/厂商/平台品牌、设备标识、网络地址与本地路径。

---

## 1. 测试环境配置总览

| 环境编号 | 内存域分类 | 硬件规格（CPU / GPU / 显存与内存） | 操作系统与运行后端 |
|---|---|---|---|
| **Env-1** | Type B（高带宽 UMA） / 纯 CPU | Ryzen AI Max+ 395 / Radeon 8060S / 128 GiB 统一内存 | `Ubuntu 26.04.1 LTS`（x86_64，CPU + Vulkan `core-0diff` + ROCm 7.1 / HIP `gfx1151`） |
| **Env-2** | Type C（独显 + 大主存） | Ryzen 9 7950X3D / RX 7900 XT（20 GiB VRAM）/ 96 GiB RAM | `Ubuntu 26.04.1 LTS`（x86_64，ROCm 7.1 / HIP `ABI 3` + dGPU Vulkan） |
| **Env-3** | 多卡独显（`-sm layer`） | 4 vCPU / 2 × T4（16 GiB × 2 VRAM）/ 30 GiB RAM | `Linux x86_64`（CUDA 13.0 `sm_75` `ABI 3`） |
| **Env-4** | Type B（ARM64 桌面 UMA） | M2（8 核 CPU / 10 核 GPU）/ 16 GiB 统一内存 | `macOS 15.8`（`arm64`，CPU + Metal `core-0diff` / 可选 `metal:top_k_rows`） |
| **Env-5** | Type B（移动端紧内存 UMA） | Snapdragon 8s Gen 3 / Adreno 735 / 12 GiB RAM（可用约 11 GiB） | `Android 16`（API 36，`arm64-v8a`，CPU + Vulkan `vulkan:adreno_q4k`） |

---

## 2. 验证口径与门禁标准

1. **构建、差异与内存安全门禁**：
   - 默认构建在全部平台均通过 `reference_tree:ggml == tree:ggml` 校验（严格 **`0 ggml/` diff**）；全部可选 `ggml-ext` 扩展均通过 **`0 ggml/include/ggml.h` diff** 校验。
   - 核心单元、并发、满盘/慢盘换页、4K `O_DIRECT`、AoS 侧车、弹性 KV、原生稀疏 `Streaming KV`（含多槽 `-np > 1 --kv-unified`、中断排空与 `NOW/AHEAD` 故障注入）、Stage 2A 并发共享 Exact-LRU、ARM64 UMA 头寸/拆槽、轻量 EAGLE-3 `--spec-auto` 门禁/显存核算、并发投机门控与混批封顶在 `Ubuntu 26.04.1 LTS`（4 KiB 页）与 `macOS 15.8`（16 KiB 页）通过 **Normal**、**ASan + UBSan (+ LSan)** 与 **TSan** 三档检查（含 `v0.6.17` 随仓 6 套零模型 CTest 套件 `scripts/run-tests.sh --all-sanitizers` **18/18**、`v0.6.12` **57/57**、`v0.6.13` **12/12**、`v0.6.14` **15/15** 三模回归 + `-Wl,--wrap=pwritev` 故障注入 + 521/521 编解码几何黄金单测全绿，`-Wall -Wextra -Werror` 零告警），零数据竞争、零越界访问、零内存泄漏。
2. **可审计数值合同（`[ppr-numeric]`）**：
   - **同后端精确档**（`--ppr-preset exact` / `PPR_PRESET=exact`，`kv_exact=1`、`cold_cpu=0`）：在**同后端、相同有效 KV 类型、微批、线程及 token 轨迹**的已验证配置下（纯 CPU 需同时加 `--no-repack`），全词表原始 logits 与原生 `llama.cpp` 参考基线达成 **100% 原始 SHA-256 逐字节一致**（`bit_diffs = 0`, `max_abs_diff = 0.0`, `cos = 1.0`）。
   - **Type C 低覆盖 Cold-CPU 协作档**：不做舍入后“达标”表述，直接如实报告未舍入 `min_cosine`、argmax 一致数与非有限值计数（`0 non-finite`）。
3. **系统与桌面安全护航**：
   - 全部桌面端测试均在 `PPR_DESKTOP_VRAM_GUARD=auto` 下完成（Env-2 20 GiB 独显全程 100ms DRM 采样严格 `< 94%` / `< 19,200 MiB`），进程退出后 100% 归还系统资源。

---

## 3. 跨平台功能与数值一致性矩阵

| 环境与后端 | `0 ggml/` diff | 缩放专家（`NVFP4` / `F8_E4M3`）与多架构矩阵 | 分级 KV / 弹性 KV / 投机协同核验 |
|---|---|---|---|
| **Env-1 CPU**（`Ubuntu 26.04.1 LTS`，Ryzen AI Max+ 395） | 通过 | `NVFP4`/`F8_E4M3` **5/5** 与多架构 **4/4** 100% SHA-256 | 空目录干净构建 `0 ggml/` diff，全套编解码与换页单测通过 |
| **Env-1 Vulkan UMA**（Radeon 8060S，128 GiB） | 通过 | 缩放专家与多架构常驻/分页均 **5/5** 100% SHA-256 | 强制 4 GiB 分页弹性 KV 全词表 **`bit_diffs=0`**；`-np 2 --kv-unified` + `KvSpillArena` + `ngram-mod` 恢复零串扰、`rc=0`、0 `.arena` 残留；4K/16K/32K NIAH **3/3 PASS** |
| **Env-2 HIP / dGPU Vulkan**（RX 7900 XT 20 GiB + 96 GiB RAM） | 默认通过（可选 `ABI 3` / `ABI 2` `0 ggml.h` diff） | 多架构与 Hybrid DeltaNet 9/9 对抗检查点、弹性 KV 13/13 检查点与投机回滚全词表 **`byte_exact=true, max_abs_diff=0`** | 6 款模型（30B / 35B / 80B / 68G MoE / 235B / 30B Mamba-2 Hybrid）13 组实测 **100ms DRM 峰值 `89.8%–92.3%`（`< 94%`）**；全部长上下文 NIAH **100% 命中**；`PPR_DESKTOP_VRAM_MAX_PCT=50` 精准压至 `49.29%` |
| **Env-3 CUDA 多卡**（2 × T4 16 GiB × 2，`-sm layer`） | 默认通过（可选 `ABI 3` `0 ggml.h` diff） | 单/双卡 prefill、decode、弹性 KV `auto`、Cold-CPU 与投机回滚全词表 **`byte_exact=true, max_abs_diff=0, cos=1.0`** | CUDA `ABI 3` 单核页锁定同步 `bypassed=0, fallbacks=0, cuda_errors=0`，单卡提速 `+5.55%`（`11.71 → 12.36 tok/s`），支持 320K `auto` 分级 KV |
| **Env-4 Metal UMA**（`macOS 15.8`，M2，16 GiB） | 通过 | `NVFP4` **3/3**、多架构 **5/5** 常驻/分页 100% SHA-256（`F8_E4M3` 分页自动 fail-closed） | 低内存分页 UMA 弹性 KV + 共享内存直拷 `17 × 151,936` 全词表 **`bit_diffs=0`**；超主存 25.78 GiB 模型 `pageouts` 仅 `46–114` 页、NIAH 精确命中 |
| **Env-5 CPU + Vulkan UMA**（`Android 16`，Snapdragon 8s Gen 3 / Adreno 735，12 GiB） | 默认通过（可选 `vulkan:adreno_q4k` `0 ggml.h` diff） | Adreno 735 默认 F16/MMVQ 下算子数值探针 **`Q4_K` 80/80（`<= 6.33e-6`）、`Q6_K` 32/32（`2.55e-6`）、`Q4_0` 32/32（`2.70e-6`）** 全通 | 17.3 GiB 30B 模型零手工参数跑通 `4K balanced`（`NUM_COLS=5/6/7` + `auto ngram-mod` `12/12`）与 `16K 773-tok (96×8+5) NIAH` 精确召回，峰温 `37.0 °C`、0 LMK |

---

## 4. `v0.6.6`–`v0.6.17` 跨平台实测吞吐与功能基线

### 4.0a `v0.6.16`–`v0.6.17` 高并发治理、Stage 2A/延迟追赶、多槽 Streaming KV 与 4 项 GPU 扩展实测增益

在 Env-1（Ryzen AI Max+ 395 / Radeon 8060S 128 GiB UMA，Vulkan + ROCm 7.1 `gfx1151` HIP）与 Env-2（RX 7900 XT 20 GiB VRAM + 96 GiB RAM，ROCm 7.1 `gfx1100` HIP，全 11/11 轮 100ms 采样 DRM 严格 `< 19,200 MiB`）完成同口径实机对照：

| 平台与项目 | 模型与场景 | 基线表现 | 最新实测表现 | 收益与一致性核验 |
|---|---|---|---|---|
| **Env-1 HIP `hip:fattn_kv_rows` WMMA `MMA_F16` Prefill** | `35B-A3B QSA` `16K Q8_0` | `core-0diff`: `612.08 pp / 28.49 tg`（旧扩展 `445.5 pp`） | **`698.87 pp / 37.63 tg`** | **`PP +14.2%`**（较旧 **`+56.9%`**）、**`TG +32.1%`**，`use_kv_rows=false` 常规核零改动 |
| **Env-1 Vulkan 并发投机门控 + `S>=3` `draft-mtp` 延迟追赶 + 混批封顶** | `35B-A3B QSA` `S=4` 并发 / `4→1` 长尾 / 混批 `ITL MAX` | `S=4` 无延迟追赶 `76.27 agg`（`off`: `71.8`）；混批 `ITL MAX 3.27 s` | **`S=4 94.00 agg`**（墙钟 `7.745s → 6.133s`）；混批 `ITL MAX 0.99 s` | **`S=4 +23.2%`**（较 `off +34.6%`），`4→1` 恢复 MTP Draft `47/72 = 65.3%`；`prompt_cache` `data_spec` 命中 `pcache_match=(True, True)`；`ITL MAX` **`-69.8%`** |
| **Env-1 Vulkan `vulkan:inkling2_fusion`（`VEC4`/`MAX_T=8`）& `vulkan:mmid_small_batch`** | `Inkling-2-Mini` B1 & B4 / `35B-A3B` B1 & B4 | `Inkling-2`: `B1 279.25 pp / 29.36 tg`，`B4 60.43 agg`；`35B`: `B4 101.40 agg` | `Inkling-2`: **`B1 330.46 pp / 35.55 tg`**、**`B4 69.42 agg`**；`35B`: **`B4 103.69 agg`** | `Inkling-2` **`B1 TG +21.1% / PP +18.3% / B4 +14.9%`**（`0/0` 图重分配，B1 精确一致）；`35B` B4 **`+2.3%`**（B1 精确一致） |
| **Env-1 Vulkan `vulkan:kv_quant_warm`（纯 Vulkan 1.1）** | `30B-A3B` 16K `M3-2 q3_ppr`（`W=16`） | `F16` Warm：`132.00 MiB`，`64/128-tok`: `32.85 / 35.59 tg` | **`quant_ext`**：**`28.88 MiB (-78.1% / 4.57×)`**，**`39.43 / 45.39 tg`** | 48/48 层全命中，64/128-tok TG **`+20.0% / +27.5%`** |
| **Env-1 Vulkan Stage 2A 并发共享 Exact-LRU + Prefill 末尾预热** | `30B-A3B` 16K `M3-2 q3_ppr`（`W=0 vs 24 vs 32`） | `W=0`: `19.60 tg` | `W=24`: **`21.25 tg (+8.4%)`**；`W=32`: **`22.07 tg (+12.6%)`** | `std::shared_mutex` 并发读者 + 原子 Exact-LRU + 批量 `memcpy`，**100% 逐位一致** |
| **Env-1 HIP `hip:fattn_bias_scan_mask` & `hip:rdna3_mmvq` 外提** | `Inkling-2-Mini` 非均衡 4 并发 Q8 / F16 KV | `Q8: 47.10` / `F16: 45.78`；旧 `mmvq`: `54.04 agg` | **`Q8: 52.38 (+11.2%)`** / **`F16: 52.05 (+13.7%)`**；外提后 **`62.66 agg (+16.0%)`** | 100% 精确一致，`0/0` 图重分配；HIP 混批 `ITL MAX` 降 **`-73.7%`** |
| **Env-2 HIP `hip:rdna3_mmvq` & 多槽 Streaming KV & `Inkling-2` 4 并发** | `30B-A3B` B1/B4；`35B-A3B` `-np 2 --kv-unified` 8K×2；`Inkling-2` 非均衡 4 并发 | `30B core-0diff`: `B1 105.14 / B4 183.99 agg` | `30B`: **`B1 117.93 (+12.2%) / B4 215.68 (+17.2%)`**；`35B` `-np 2` 双 8K 并发零溢出（释放后单路 `316.99 pp / 55.84 tg`）；`Inkling-2`: **`90.42 agg`（0 重分配）** | 全 11/11 轮 DRM 峰值 **`18,508.8–19,189 MiB < 19,200 MiB`**；`30B` B1 精确一致、`35B` 释放后单路 100% 逐字一致 |
| **Env-4 Metal 16 GiB UMA（`macOS 15.8`）双构型 + 18/18 CTest + 98/98 算子 + 实机** | `35B-A3B`（+4K AoS）4K/32K；`30B-A3B` Stage 2A（ARM64 NEON / 16 KiB 页） | `pcache` Run1 `cache_n=0, TG 22.66`；32K `core-0diff 176.28 pp / 19.76 tg`；Stage 2A `W=0: 3.80 tg` | `pcache` Run2 **`cache_n=279, TG 37.76`**；`S=3→1` 延迟追赶恢复 **`28/36 (77.8%)`**；`metal:top_k_rows` 32K **`165.96 pp / 20.08 tg (+1.6%)`**；Stage 2A `W=24: 3.84 tg` | `core-0diff` `[328/328]` + `metal:top_k_rows` `[326/326]`；macOS 16 KiB 页 **18/18 三模 CTest** + **98/98 Metal 算子**全绿；32K NIAH 双命中、`pcache` & Stage 2A **100% 逐字一致** |
| **Env-3 CUDA 多卡（`2 × T4`, CUDA 13.0 `sm_75`）`cuda:kv_quant_warm` `ABI 2` + `ABI 3` + Stage 2A + `-np 3`** | `30B-A3B` 16K `M3-2 q3_ppr`（`W=16 LAG1=1` & Stage 2A `W=0 vs 24`）；`1×/2× T4` 锁页同步；`-np 3` 并发门控 | `f16` Warm: `132.00 MiB`, `34.30 tg`（`q8_0`: `70.12 MiB`, `30.15 tg`）；Stage 2A `W=0`: `17.79 tg` | **`cuda:kv_quant_warm`**: **`quant_ext=48/48`**, **`28.88 MiB (-78.1%)`**, **`45.63 tg (+33.0%)`**；Stage 2A `W=24`: **`24.01 tg (+35.0%)`**；`-np 3` 门控 **`117.91 agg`** | 6/6 CTest 全绿；`cuda:kv_quant_warm` 与 `f16` **100% 逐字一致**；`ABI 3` 单/双卡 `1,200` 次锁页同步 4 组 `151,936` logits 全 **`byte_exact=true, max_abs_diff=0.0, cos=1.0`**，`bypassed=0, fallbacks=0, cuda_errors=0`；Stage 2A **100% 逐字一致** |

> **未测硬件如实说明**：`v0.6.17` 已完成 Env-1、Env-2、Env-3（`2 × T4 CUDA`）与 Env-4（`M2 16 GiB Metal`）四平台全量实机验证；仅 Env-5（Adreno 735 移动端）及真实社区 EAGLE-3 权重因本轮未接入/无实权，维持既有 `v0.6.6`–`v0.6.15` 验证基线并留待在线后补验。

### 4.0 `v0.6.9`–`v0.6.12` 原生块稀疏 `Streaming KV`、`hip:fattn_kv_rows`、`hip:rdna3_mmvq` 与独显上限调优实测增益

在 Env-2（RX 7900 XT 20 GiB VRAM + 96 GiB RAM，ROCm 7.1 / HIP，100ms 采样 DRM 严格 `< 19,200 MiB`）完成全默认参数实测（`35B-A3B` 原生块稀疏 QSA MoE `IQ4_XS` 29.84 GiB，内置 NextN，`CS=32K, G=4`，编入 `hip:fattn_kv_rows,hip:rdna3_mmvq`）：

| 测试场景 | 对比口径 | Prefill (`tok/s`) | Decode (`tok/s`) | 数值 / DRM 核验 |
|---|---|---:|---:|---|
| **`dec256`（4K+256，`nospec` / `draft-mtp`）** | 全默认 `paged_floor=60%` + $O(1)$ `freq` + `1536 MiB` 头寸 + Round-2 图分裂优化 | — | **`61.0`** / **`82.5`**（基线 `59.4 / 80.0`，5 扩展 `auto` `79.9` 零双分支税） | `status=ok`，100ms 采样 DRM `<= 18,844 MiB < 19,200 MiB` |
| **`T4 F16 108K`（`-c 131072 -ctk f16 -ctv f16`，`nospec` / `draft-mtp`）** | `Streaming KV` (`NOW/AHEAD` + `G=4` + `hip:fattn_kv_rows,hip:rdna3_mmvq`) | **`800.1`** / **`810.2`** | **`50.5`** / **`73.3`**（图分裂 `81 → 48/55`） | 4 组黄金探针（含 917K 真实驱逐）**16/16 `byte_exact=True, bit_diffs=0`**；原生快照往返 **15/15 0-diff**；采样 DRM `<= 18,671 MiB < 19,200 MiB` |
| **`T4 Q8_0 200K`（`draft-mtp`） / `T4 Q4_0 512K`（`nospec`）** | `Streaming KV`（省 `1.8–2.7 GiB` VRAM，MoE 常驻 `+12%..+21%`） | **`775.5`** / **`727.7`** | **`65.1`** / **`46.7`** | 100% 针命中、0 溢出；`Q4_0` `hip:fattn_kv_rows` 优先 `fattn-tile` 较旧路 `+50.6%` |
| **`Full KV 64K` / 68 GiB MoE 跨类重排（`A-P0-1`）** | `paged_floor=60%` / `rebalance_bank_class_slots_for_ubatch()` | **`1,368.3`**（`+117.6%`）；68G 热 Prefill **`11.72×`** | **`56.4`**（`+49.6%`）；68G 48K combo **`+12.3%`** | `hip:rdna3_mmvq` `MUL_MAT`/`MUL_MAT_ID` **336/336 0-diff**；全场景 DRM `< 19,200 MiB` |

### 4.1 `v0.6.7`–`v0.6.8` 热路径池化、NVMe 4K 布局与 Stage 3 量化 Warm Cache 实测增益

在 Env-1（Vulkan UMA 与 ROCm 7.1 `gfx1151` HIP）与 Env-2（RX 7900 XT HIP，100ms DRM `< 19,200 MiB`）完成多模型实测：

| 优化项与平台 | 模型与上下文 | 基线表现 | 最新实测表现 | 收益与核验 |
|---|---|---|---|---|
| **Stage 3C 融合 `Warm+Hot -> F16` Gather**（Env-1 `gfx1151` HIP `kv_quant_warm` `ABI 2`） | `30B-A3B` 16K（`M3-2 q3_ppr, W=32`） | Stage 2B `F16`：`Warm=192 MiB`，`steady=41.02 ms`（`24.4 t/s`，`P95=43.32 ms`） | **`quant_ext` Fused**：**`Warm=42 MiB (-78.1%)`**，**`steady=30.06 ms`（`33.3 t/s`）**，**`P95=31.47 ms`** | 稳态解码提速 **`+36.5%`（`-26.7%` 延迟）**，`P95 -27.4%`；15/15 GPU 内核（含非 2 次幂宽）**`bit_diffs=0`** |
| **Stage 3A/3C 量化 Warm Cache**（Env-2 RX 7900 XT HIP `kv_quant_warm` `ABI 2`） | `30B-A3B` 16K `C_S2B` / **68 GiB MoE 53K `AUTO`** / **235B 36K `AUTO`** | 30B `F16=31.16 ms`；68G `AUTO (W=0)=253.99 ms`；235B `AUTO (W=0)=1206.2 ms` | 30B **`27.48 ms`（`p50=26.64 ms`）**；68G **`AUTO W=32=232.48 ms`（`p50=223.46 ms`, Warm `80.5 MiB`）**；235B **`AUTO W=32=1005.2 ms`（`P95 -22.1%`, Warm `82.3 MiB`）** | Warm VRAM 降 **`-78.1%`**，自动解锁 68G/235B `AUTO W=32`（`-8.5% / -16.7%`），30B `fused-FA` 残余仅 `0.035 ms` |
| **离线 4K AoS 只读侧车（`PPRAOS01 v2`）+ `KvSpillArena O_DIRECT`**（Env-2 Disk-Bound & ext4） | **68 GiB MoE** Disk-Bound `O_DIRECT`（150.7 GiB 读） | 3 角色离散读：`3.0` 读/专家，`copy_ms=65,695 ms` | **AoS 侧车**：精确 **`1.000` 读/专家**，**`copy_ms=62,552 ms`（`-4.8%`）**，`pp +7.7%` | **NVMe IOPS 降 `3.0×`**，逐角色 XXH64 + 100% 逐位一致；ext4 `KvSpillArena O_DIRECT` 写/读 OS 页缓存 **`0` 页** |
| **`v0.6.7` 热路径池化 / 锁外回读 / 独显 Pinned Scratch / 批传输**（Env-1 Vulkan / Env-2 HIP） | `30B-A3B` 16K & `80B` 62.8K（64 MiB 磁盘换页） | 7900 XT 30B `pp=554.6 t/s`；80B `pp=93.7 t/s`；8060S `step0=148.8 ms` | 7900 XT 30B **`pp=672.4 t/s (+21.4%)`**；80B **`pp=134.1 t/s (+43.3%)`**；8060S **`step0=84.3 ms (-43.3%)`** | `b13362` Vulkan 30B 16K `C_S2B` `pp` 再涨 **`+50.9%`**；80B 222 次稳态磁盘回读仅增 `+1.70–3.06 ms` |
| **`type_a >= 80%` Host HS 悬崖修复 & 重分页 `AUTO L3 M3-2`**（Env-2 HIP） | `30B-A3B` 4K & **68 GiB MoE 53K `AUTO`** & **235B 36K `AUTO`** | 30B `host_hs=188` 槽（`A_W0=70.86 / C_S2B=55.38 ms`）；68G `L2=491` 槽（`pp=32.2 t/s, dec=295.0 ms`） | 30B **`host_hs=1,761` 槽（`51.54 / 34.15 ms`）**；68G **`L3=820` 槽（`pp=42.0 t/s, dec=253.1 ms`）**；235B **`+175` 槽** | 30B NVMe 降 ~10×；68G Prefill **`+30.4% (-96.2s)`**、Decode **`+41.9 ms/tok`**，NIAH 100% 命中 |

以下均在 `llama-server` 生产入口与统一推荐预设 `--ppr-preset balanced`（零手工 KV/投机参数，除非显式注明）下实测：

### 4.2 Env-1：Ryzen AI Max+ 395 / Radeon 8060S + 128 GiB UMA（`Ubuntu 26.04.1 LTS`，Vulkan `core-0diff`）

| 模型规模（Q4_K_M） | 场景与配置 | Auto 规划与投机 | Prefill (`tok/s`) | Decode (`tok/s`) | NIAH / 备注 |
|---|---|---|---:|---:|---|
| **30B-A3B MoE**（18.56 GB） | `8K balanced`（`prose` / `code`） | `L0 F16`, `ngram-mod` | `129.3` / `452.0` | **`78.58`** / **`76.87`** | 100% 常驻 `level_0_bypass` |
| **30B-A3B MoE** | `8K / 32K / 64K balanced`（`4K / 16K / 32K ctx`） | `L0 F16`, `ngram-mod` | **`509.6` / `319.4` / `219.1`** | **`61.96` / `46.87` / `31.76`** | **3/3 NIAH PASS** |
| **30B-A3B MoE** | `32K -np 4` 混跑（含 1 路 2.2K 长 prompt + 3 路短请求） | `L0 F16`, `ngram-mod` | `425.5`（2K 路） | 端到端含 prefill `41.05` agg（纯 decode 窗口约 `~70+` agg；结构重复路 `45/45`） | 纯短 prompt `-np 4 / -np 8` 历史基线 `85.04 / 103.80 agg tok/s` |

### 4.3 Env-2：RX 7900 XT（20 GiB VRAM）+ Ryzen 9 7950X3D + 96 GiB RAM（`Ubuntu 26.04.1 LTS`，HIP `ABI 3`）

| 模型规模 | 上下文与配置 | `v0.6.6` Auto 实际规划 / 弹性借槽 / 投机 | Prefill (`tok/s`) | Decode (`tok/s`) | NIAH / 100ms DRM 峰值 |
|---|---|---|---:|---:|---|
| **30B-A3B MoE**（17.3 GiB，Q4_K_M） | `8K balanced`（`prose` / `code`） | `L0 F16`, `ngram-mod` | `80.8` / **`773.1`** | **`77.16`** / **`72.64`** | DRM `90.6%` |
| **30B-A3B MoE** | `128K balanced`（`2K / 32K ctx`） | `L0 auto q8_0` + Elastic 借 `1,536` 槽（`5.21 GiB`）, `ngram-mod` | **`874.9` / `786.0`** | **`44.24` / `29.92`** | **2/2 NIAH PASS** / DRM `90.6%` |
| **35B-A3B MoE**（29.84 GiB，IQ4_XS，内置 NextN） | `8K balanced`（`prose` / `code`） | `L0 F16`, **`ngram-mod,draft-mtp`** | `26.5` / `262.1` | **`50.49`** / **`102.51`**（`109/109`） | DRM `91.2%` |
| **35B-A3B MoE**（内置 NextN） | `216K -ctk q4_0 -ctv q4_0 balanced`（`2K / 32K / 137K ctx`） | `L0 q4_0`, **`ngram-mod,draft-mtp`** | **`857.4` / `1,375.2` / `687.1`** | **`61.40` / `41.58` / `40.00`**（`137K` `20/20`） | **3/3 NIAH PASS** / DRM `91.8%` |
| **80B-A3B Hybrid MoE**（45.2 GiB，Q4_K_M） | `8K balanced`（HS 温热态）/ `64K`（`34K ctx`） | `L0 F16`, `ngram-mod` | `113.3` / **`822.9`** | **`68.88`**（热态） / **`12.30`**（`34K`） | **`34K` NIAH PASS** / DRM `90.2–90.5%` |
| **68 GiB MoE**（Q4_K_M，内置 NextN） | `48K balanced`（`prose` / `code` / `1K ctx`） | `L0 auto q8_0` + Elastic 借 `276` 槽 + **`ngram-mod,draft-mtp`**, `cold_cpu=1` | `2.2` / `7.1` / `9.1` | **`6.23`** / **`5.56`**（`34/34`） / **`4.52`** | **`1K` NIAH PASS** / DRM `92.3%` |
| **68 GiB MoE**（内置 NextN） | **`128K balanced`**（`prose` / `1K ctx`） | **两阶段自动退让投机 → `L3 M3-2 (q3_ppr)`**（GPU KV 仅 `555.6 MiB`，保 `814` 槽） | `3.1` / **`38.7`**（较 48K `4.25×`） | **`3.51`** / `2.47` | **`1K` NIAH PASS** / DRM **`89.8%`** |
| **235B-A22B MoE**（133 GiB，Q4_K_M） | `8K balanced`（`prose` / `code`） | `L0 F16`, `ngram-mod`, `cold_cpu=1` | `1.3` / `7.4` | **`1.77`** / **`1.63`**（`8/8`） | DRM `90.5%` |
| **235B-A22B MoE**（133 GiB） | **`128K balanced`**（`1.4K ctx`） | **两阶段自动退让投机 → `L3 M3-2 (q3_ppr)`**（GPU KV 仅 `571.3 MiB`，保 `838` 槽） | **`18.65`** | `0.58`（短答） | **`1.4K` NIAH PASS** / DRM **`90.5%`** |
| **30B-A3B Mamba-2 Hybrid**（16.9 GiB，IQ4_NL） | `32K balanced`（`prose` / `code` / `22.7K ctx`） | `L0 F16`（KV 仅 `192 MiB`）, `ngram-mod` | `62.6` / `310.1` / **`1,078.5`** | **`35.86`** / **`41.61`** / **`43.11`** | **`22.7K` NIAH PASS** / DRM `90.4%` |

### 4.4 Env-4：M2 + 16 GiB 统一内存（`macOS 15.8`，Metal `core-0diff` 与可选 `metal:top_k_rows`）

`v0.6.13` 落地 `512 MiB` `macos_windowserver_uma` 头寸（回收 `+1.0 GiB`）、Metal `max_slots_per_class=1023`（`ne[2] <= 1024` 守住 `simdgroup_mm` GEMM Prefill）、强 UMA `paged_floor=60%`、4 KiB AoS `F_NOCACHE` 对齐修复与可选 `metal:top_k_rows` 扩展（`metal:async_h2d` 经数据门禁裁定 NO-GO）：

| 模型规模与版本 | 上下文与配置 | 实测策略与关键收益 | Prefill (`tok/s`) | Decode (`tok/s`) | NIAH / 内存与算子核验 |
|---|---|---|---:|---:|---|
| **35B-A3B MoE**（25.78 GiB `Q2_K_XL`，+4K AoS，`v0.6.13` 默认 `core-0diff`） | `4K code_64` / `32K F16 (4.3K)` | `512 MiB` 头寸 + `ne02<=1024` 拆槽 + `60%` 保底 + `ngram-mod,draft-mtp` | **`93.84`** / **`190.57`** | **`29.78`** / **`12.46`** | **`32K` NIAH PASS**；`PPR_DIRECT_IO=on` 实测 `direct_io_reads=2678/2678`、`pageouts 253 → 11 (-95.7%)` |
| **35B-A3B MoE**（25.78 GiB `Q2_K_XL`，+4K AoS，`v0.6.13` 默认 `core-0diff`） | `64K Q4_0 (17.8K)` / `128K Q4_0 (35.6K)` | `-ctk q4_0 -ctv q4_0`，NVMe 分别降 **`-46.9%` / `-55.8%`** | **`186.13`** / **`183.86`** | **`13.56`** / **`13.93`** | **64K / 128K NIAH 全 PASS**；Prefill 优先推荐默认 `core-0diff` |
| **35B-A3B MoE**（`v0.6.13` 可选 **`metal:top_k_rows`** `ABI 1`） | `64K` / `128K Q4_0` | 消除 `kv_rows` CPU 回退；`128K comp` 由 `728.4` 压至 **`242.6 MiB`**（反超 `core-0diff 421.3 MiB` 省 `178.7 MiB`、`+145` 槽，NVMe `-4.6%`） | 较 `core-0diff` 慢 `19.5%–23.6%`（`fa_vec` 扫联合行表） | 紧内存长文/重 Decode 推荐 | **98/98** 算子验收全通（`top_k_rows` 62/62 + `fa_kv_rows` 36/36），32K NIAH `n=32/64` 全通 |
| **30B-A3B MoE**（17.3 GiB，无 AoS，`v0.6.13` 默认 `core-0diff`） | `4K balanced`（`prose_warm`）/ `64K`（`8.6K ctx`） | Decode 较 `v0.6.12` 再涨 **`+20.6%~+29.3%`**（读盘 `-39.0%`）；`64K` 自动 `auto q8_0` + Elastic 借 `768` 槽（`2.60 GiB`） | `64K (8.6K)`: **`185.1`** | `prose_warm`: **`17.88`**（基线 `13.83`） | 共享内存直拷全词表 `bit_diffs=0` |

### 4.5 Env-5：Snapdragon 8s Gen 3 / Adreno 735 + 12 GiB RAM（`Android 16`，`arm64-v8a`）

模型：`30B-A3B MoE Q4_K_M`（17.3 GiB，远超 12 GiB 机身总内存），零手工参数 `--ppr-preset balanced`：

| 后端与场景 | 输入长度 | Prefill (`tok/s`) | Decode (`tok/s`) | 投机接受 / 温控与稳定 |
|---|---|---:|---:|---|
| **ARM64 CPU**（`-ngl 0`，`4K balanced`） | `18` / `132 tok` | `1.31` / **`5.67`** | `0.62` / `0.60` | `1/1`，0 LMK |
| **Adreno 735 Vulkan**（`vulkan:adreno_q4k`，`4K balanced`） | `22` (`2×8+6`) / `183` (`22×8+7`) | `2.09` / **`2.53`** | **`0.78`** / **`1.02`** | **`auto ngram-mod 12/12 (100%)`**（较无投机 `+70%`），`30.0–32.0 °C`，0 LMK |
| **Adreno 735 Vulkan**（`vulkan:adreno_q4k`，`16K balanced`） | **`773 tok`**（`96×8+5`） | **`2.19`** | **`0.63`** | **NIAH 精确召回**，`37.0 °C`，0 LMK |

### 4.6 `v0.6.14`–`v0.6.15` EAGLE-3 轻量 `--spec-auto`、显式/自动优先级与三阶退让四平台核验

> **验证口径**：采用严格对齐上游 `b13362` 规范的合成 EAGLE-3 GGUF（微型 4 层正负矩阵 + 匹配真实 30B `qwen3moe` 的 `109.69 MiB` 头与匹配真实 30B `nemotron_h_moe` 的 `148.63 MiB` 头）完成功能、门禁、生命周期与显存估算核验；**不声称合成权重的接受率或吞吐提速**。

| 平台与后端 | 覆盖用例 | 关键实测结果 |
|---|---|---|
| **Env-1 CPU**（`core-0diff`） | `T1–T16`（含 `T3b` 词表优先、`T4` 剪枝无用 `-md`、`T8` 11 项负例门禁、`T12` 强制 `D=0`、`T15` `-np 4 -b 16`、`T16` `--context-shift` + `prompt_cache`） | 全套 **PASS**：11/11 负测 fail-closed 零 `GGML_ABORT`，`draft-eagle3` `#gen tokens > 0`，全用例 100% 原始 token ID 一致 |
| **Env-1 Vulkan UMA**（Radeon 8060S，`core-0diff`） | `T1–T16` + 真实 30B `T10` + **`T11a/b` `-ngld 0/1/2/99` 放置校准** | 全套 **PASS**：`T10`（`e3_gen=120`）100% 原始 token 一致；`T11a -ngld 0` 实证共享输出 GPU-0 增长 `790.5 MiB`；`T11b 128K -ngld 1 → 2` 实测增幅 `+327.9 MiB` vs 预测 `+310.8 MiB`（`status=ok`） |
| **Env-4 Metal UMA**（M2 16 GiB，`core-0diff`） | `T1–T16` + 真实 30B `T10`（`4K balanced`） | 全套 **PASS**：`T10`（`e3_gen=21`，`growth=718.4 vs planned=962.5 MiB`，`status=ok`）100% 原始 token 一致，`SIGTERM rc=0` |
| **Env-2 HIP 独显**（RX 7900 XT 20 GiB，`core-0diff` + 洁净 `b13362 reference`） | 微型 `T1–T16` + `T10`（4K 洁净对照 / 32K / 128K）+ `T10b` 真实 30B Mamba-2 Hybrid + `T13` 68G 跳回 MTP + `T14b/c` 两阶段退让 + **`v0.6.15` 真实 68G NextN 模型 `C1–C6`** | 微型全通；`T10` 4K `code` 24/24 与洁净 `b13362` 100% 一致（`prose` 17/24 受 `core-0diff gfx1100 Q4_K B=2..4` 已知上游竞争影响）；`32K / 128K` 100ms 采样 DRM 峰值 **`18,944.63 / 18,475.36 MiB < 19,200 MiB`**（`status=ok`）；`T10b` `nemotron_h_moe` `ckpt_fired=True` 且 code/prose **100% 原始 token 一致**；`T13` 自动回落 `ngram-mod,draft-mtp`；`T14c/b` 触发 Stage 1/2 退让；**`v0.6.15` 68G NextN 模型 `C1–C6` 6/6 原始 token 一致且 `[ppr-vram-audit]` 全 `status=ok`**：`C1` 显式 `-md` 走 EAGLE-3（`draft_explicit=1`）、`C2` 实时 `--models-dir` 自动发现 sidecar 让位内置 MTP（`prefer_builtin_mtp_over_autodraft`、`draft_explicit=0`）、`C3` `--models-dir` + 路由 `-md` 覆盖走 EAGLE-3、`C4` Stage 1a（`40K F16` 重型外挂头 → 内置 `ngram-mod,draft-mtp`）、`C5` Stage 1b（`48K F16` 试 MTP 失败 → `release_mtp=1` 恢复 `ngram-mod`）、`C6` Stage 2（`64K F16` 跳过 MTP 直落 `disable_all_spec` → `L3_m3_2_q3`） |

---

## 5. 已知平台与算子边界

- **Metal 分页 `F8_E4M3`**：常驻模式已通过 100% SHA-256 验证；分页模式受上游 Metal 分页 `MUL_MAT_ID` 算子限制自动 fail-closed 拦截。
- **Adreno 735 闭源 Vulkan 驱动**：
  - 需保持默认 `safe_ubatch = 8` 与 `-fa auto` F16 FA 护栏（`n_tokens > 8` 会切入含 22 处 `unpack8` 的 `mul_mm_funcs.glsl` 及易编译失败的 `mul_mm.comp`）；
  - 默认 `core-0diff` 下 `Q4_0` / `IQ4_NL` / `F16` / `F32` 可直跑 Vulkan；启用可选 `PPR_GGML_EXT=vulkan:adreno_q4k`（`v0.6.7` 升级至 `ABI 2`）可统一修复 `Q4_K` / `Q6_K` / `Q8_0` / `Q2_K` / `Q3_K` / `Q5_K` / `IQ4_XS` 与 `Q8_0` FA 并闭合 `NUM_COLS=1..8`；未启用该扩展时启动会按最终设备放置显式告警受影响张量，建议启用扩展或改用 `-ngl 0` ARM64 CPU。
- **并行与覆盖限制**：多卡支持按层切分（`-sm layer`）；`-sm tensor` / `-sm row`、自定义 `-ot` 与 `--override-kv` 会显式 fail-closed 拒绝。
- **上游 `b13362` EAGLE-3 边界**：`-fit on` 无分配阶段跳过共享权重 EAGLE-3（由 PPR `plan_kv_auto` 负责显存预留）；多卡 `-sm layer` 拆分外挂头为保守估算（`v0.6.17` 已支持 `prompt_cache` `data_spec` 内存与 Tier-3 `"PSPC"` 持久化）；`gfx1100` 默认 `core-0diff`（未启 `hip:rdna3_mmvq`）下 `Q4_K B=2..4` 存在上游 LLVM 21 非确定性竞争。
