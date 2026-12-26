# 测试与验证结果

本文档汇总当前主线 `v0.7.8`（基于 `llama.cpp b13362`；核心补丁与 `PPR_GGML_EXT=none` 纯主线严格维持 `0 ggml/` diff，14 份可选 `ggml-ext` 扩展均严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫与 `build-manifest.json`）在五大真实硬件环境上的数值一致性、比例化三档余量标定、长上下文召回（NIAH）、同进程双上下文隔离、并发稳定性与吞吐实测结果。说明中仅保留无品牌的硬件芯片型号、内存/显存容量及操作系统类型与版本，已剥离整机/厂商/平台品牌、设备标识、网络地址与本地路径。

---

## 1. 测试环境配置总览

| 环境编号 | 内存域分类 | 硬件规格（CPU / GPU / 显存与内存） | 操作系统与运行后端 |
|---|---|---|---|
| **Env-1** | Type B（高带宽 UMA） / 纯 CPU | Ryzen AI Max+ 395 / Radeon 8060S / 128 GiB 统一内存（Linux 可见 `MemTotal = 121.5 GiB`） | `Ubuntu 26.04.1 LTS`（x86_64，CPU + Vulkan + ROCm 7.1 / HIP `gfx1151`） |
| **Env-2** | Type C（独显 + 大主存） | Ryzen 9 7950X3D / RX 7900 XT（20 GiB VRAM）/ 96 GiB RAM | `Ubuntu 26.04.1 LTS`（x86_64，ROCm 7.1 / HIP `ABI 3` + dGPU Vulkan） |
| **Env-3** | 多卡独显（`-sm layer`） | 4 vCPU / 2 × T4（16 GiB × 2 VRAM）/ 30 GiB RAM | `Linux x86_64`（CUDA 13.0 `sm_75` `ABI 3`） |
| **Env-4** | Type B（ARM64 桌面 UMA） | M2（8 核 CPU / 10 核 GPU）/ 16 GiB 统一内存 | `macOS 15.8`（`arm64`，CPU + Metal `v1.0` 默认表 / `PPR_GGML_EXT=none`） |
| **Env-5** | Type B（移动端紧内存 UMA） | Snapdragon 8s Gen 3 / Adreno 735 / 12 GiB RAM（可用约 11 GiB） | `Android 16`（API 36，`arm64-v8a`，CPU + Vulkan `v1.0` 默认表） |

---

## 2. 验证口径与门禁标准

1. **构建、差异与内存安全门禁**：
   - **`PPR_GGML_EXT=none` 纯主线与全部 CPU 目标**在所有平台均通过 `reference_tree:ggml == tree:ggml` 校验（严格 **`0 ggml/` diff**）；**5 个已核准 GPU 目标的 `v1.0` 默认表及全部 14 份 `ggml-ext` 扩展**均通过 **`0 ggml/include/ggml.h` diff** 与跨补丁叠加校验。
   - 核心单元、并发、满盘/慢盘换页、4K `O_DIRECT`、AoS 自动打包与侧车校验、弹性 KV、原生稀疏 `Streaming KV`（含多槽 `-np > 1 --kv-unified`、中断排空与 `NOW/AHEAD` 故障注入）、并发共享 Exact-LRU Host Warm 池、比例化三档 UMA 余量、嵌套与分域 `cgroup v2`、轻量 EAGLE-3 `--spec-auto` 门禁/显存核算、并发投机门控、混批封顶、每实例冻结 `OpsTable` 与 ABI 2 算子调优均在 `Ubuntu 26.04.1 LTS`（4 KiB 页）与 `macOS 15.8`（16 KiB 页）通过 **Normal**、**ASan + UBSan (+ LSan)** 与 **TSan** 三档检查（含随仓 6 套零模型 CTest 套件 `scripts/run-tests.sh --all-sanitizers` **18/18**、比例余量与跨平台规则全量回归 **1,624 × 3 模 = 4,872 断言**、`-Wl,--wrap=pwritev` 故障注入与 521/521 编解码几何单测全绿，`-Wall -Wextra -Werror` 零告警），零数据竞争、零越界访问、零内存泄漏。
2. **可审计数值合同（`[ppr-numeric]`）与生成摘要口径**：
   - **同后端精确档**（`--ppr-preset exact` / `PPR_PRESET=exact`，`kv_exact=1`、`cold_cpu=0`）：在**同后端、相同有效 KV 类型、微批、线程及 token 轨迹**的已验证配置下（纯 CPU 需同时加 `--no-repack`），全词表原始 logits 与原生 `llama.cpp` 参考基线达成 **100% 原始 SHA-256 逐字节一致**（`bit_diffs = 0`, `max_abs_diff = 0.0`, `cos = 1.0`）。
   - **生成文本摘要核验（`SHA16`）**：在四平台三档余量对比实测（§4.1）中，对采集清理后的生成文本计算 SHA-256 前 16 位十六进制摘要并同进程落盘 `--ppr-dump-plan-json` 实际预算快照，严谨表述为“所采集生成文本 `SHA16` 一致”（不将文本摘要夸大为全词表逐位一致）。
   - **Type C 低覆盖 Cold-CPU 协作档**：不做舍入后“达标”表述，直接如实报告未舍入 `min_cosine`、argmax 一致数与非有限值计数（`0 non-finite`）。
3. **系统与桌面安全护航**：
   - 全部桌面端测试均在 `PPR_DESKTOP_VRAM_GUARD=auto` 下完成（Env-2 20 GiB 独显全程 100ms DRM 采样严格 `< 94%` / `< 19,200 MiB`），进程退出后 100% 归还系统资源。

---

## 3. 跨平台功能与数值一致性矩阵

| 环境与后端 | 补丁与差异校验 | 缩放专家（`NVFP4` / `F8_E4M3`）与多架构矩阵 | 分级 KV / 弹性 KV / 投机协同核验 |
|---|---|---|---|
| **Env-1 CPU**（`Ubuntu 26.04.1 LTS`，Ryzen AI Max+ 395） | `0 ggml/` diff（`none`） | `NVFP4`/`F8_E4M3` **5/5** 与多架构 **4/4** 100% SHA-256 | 空目录干净构建 `0 ggml/` diff，全套编解码与换页单测通过 |
| **Env-1 Vulkan UMA**（Radeon 8060S，128 GiB） | `none` `0 ggml/` diff；`v1.0` 默认 5 扩展 `0 ggml.h` diff | 缩放专家与多架构常驻/分页均 **5/5** 100% SHA-256 | 强制 4 GiB 分页弹性 KV 全词表 **`bit_diffs=0`**；`-np 2 --kv-unified` + `KvSpillArena` + `ngram-mod` 恢复零串扰、`rc=0`、0 `.arena` 残留；4K/16K/32K NIAH **3/3 PASS** |
| **Env-2 HIP / dGPU Vulkan**（RX 7900 XT 20 GiB + 96 GiB RAM） | `none` `0 ggml/` diff；`v1.0` 默认 6 扩展 `0 ggml.h` diff | 多架构与 Hybrid DeltaNet 9/9 对抗检查点、弹性 KV 13/13 检查点与投机回滚全词表 **`byte_exact=true, max_abs_diff=0`** | 6 款模型（30B / 35B / 80B / 68G MoE / 235B / 30B Mamba-2 Hybrid）13 组实测 **100ms DRM 峰值 `89.8%–92.3%`（`< 94%`）**；全部长上下文 NIAH **100% 命中**；`PPR_DESKTOP_VRAM_MAX_PCT=50` 精准压至 `49.29%` |
| **Env-3 CUDA 多卡**（2 × T4 16 GiB × 2，`-sm layer`） | `none` `0 ggml/` diff；`v1.0` 默认 3 扩展 `0 ggml.h` diff | 单/双卡 prefill、decode、弹性 KV `auto`、Cold-CPU 与投机回滚全词表 **`byte_exact=true, max_abs_diff=0, cos=1.0`** | CUDA `ABI 3` 单核页锁定同步 `bypassed=0, fallbacks=0, cuda_errors=0`，单卡提速 `+5.55%`（`11.71 → 12.36 tok/s`），支持 320K `auto` 分级 KV |
| **Env-4 Metal UMA**（`macOS 15.8`，M2，16 GiB） | `none` `0 ggml/` diff；`v1.0` 默认 `metal:top_k_rows` `0 ggml.h` diff | `NVFP4` **3/3**、多架构 **5/5** 常驻/分页 100% SHA-256（`F8_E4M3` 分页自动 fail-closed） | 低内存分页 UMA 弹性 KV + 共享内存直拷 `17 × 151,936` 全词表 **`bit_diffs=0`**；超主存 25.78 GiB 模型 `pageouts` 仅 `46–114` 页、NIAH 精确命中 |
| **Env-5 CPU + Vulkan UMA**（`Android 16`，Snapdragon 8s Gen 3 / Adreno 735，12 GiB） | `none` `0 ggml/` diff；`v1.0` 默认 3 扩展 `0 ggml.h` diff | Adreno 735 默认 F16/MMVQ 下算子数值探针 **`Q4_K` 80/80（`<= 6.33e-6`）、`Q6_K` 32/32（`2.55e-6`）、`Q4_0` 32/32（`2.70e-6`）** 全通 | 17.3 GiB 30B 模型零手工参数跑通 `4K balanced`（`NUM_COLS=5/6/7` + `auto ngram-mod` `12/12`）与 `16K 773-tok (96×8+5) NIAH` 精确召回，峰温 `37.0 °C`、0 LMK |

---

## 4. 核心子系统与跨平台实测结果

### 4.1 UMA 比例化三档安全余量、核态 `cgroup v2` 与独显零漂移四平台实测

在四大真机环境（Env-4、Env-5、Env-1 核态 `cgroup v2` 16 GiB 容器 + 121.5 GiB 宿主机 UMA、Env-2 独显）使用同源二进制完成比例化三档余量（`5% / 8% / 12%` + 平台有符号偏移）与跨平台规则全量压力标定（零常数回调，全部指标由同进程 `--ppr-dump-plan-json` 与原始汇总 JSON 自动导出）：

| 验证维度与平台 | 测试构型与代表模型 | 关键实测结果 | 摘要一致性、压力与安全核验 |
|---|---|---|---|
| **Env-4 桌面 UMA（M2 16 GiB, `macOS 15.8` Metal）**：双 `direct_io` × 三档 + **`+2.5 GiB` 后台活跃脏页压测（21/21 臂）** | `30B-A3B` & `35B-A3B Q2_K_XL`，`direct_io ∈ {"auto", "on"}` × `high`/`medium`/`low`（`TrustedHost`）+ 30B/35B 全 8 臂后台脏页压测 | `30B auto`：`high 9.55 → medium 11.95 (+25.1%) → low 12.90 (+35.1%) tg`（`ev: 3978→2226→1611`，`nvme: 17,796.6→14,557.5→13,512.0 MiB`）；`30B on`：`11.40 → 12.45 (+9.2%) → 12.90 (+13.2%) tg`（`D: 9.094→10.103→10.597 GiB`，安全直达 Metal `10.666 GiB` 硬顶）；`35B`：`auto 19.00→19.50→19.60`、`on 19.30→20.00→20.10 tg`；`+2.5 GiB` 压测 `30B auto 7.80→10.60 (+35.9%)`、`30B on 10.20→10.80→11.50`、`35B on 17.80→19.70 (+10.7%)→20.00 (+12.4%) tg` | 全部 21 臂 **`swap+ = 0.0 MiB`**、**`pageouts <= 27`**、`mem_pressure >= 48%`；后台 2,560 MiB 压测进程全程存活（318 轮 2,560 页清扫延迟 `p50=0.89 / p95=4.15 / max=4.54 ms`，仅表征后台内存清扫耗时而非 GUI 帧延迟）；未授权 `low` fail-soft 钳制回 `medium`（`12.30 tg`）；所采集生成文本 `SHA16` 全部一致；`[match].os="macos"` 与 `macos_tight_uma_io` 规则命中 |
| **Env-5 移动 UMA（Adreno 735 12 GiB, `Android 16` Vulkan）**：`30B` 4K + 32K（`q4_0` KV）× 三档（10 轮） | `30B-A3B Q4_K_M`（`MemTotal = 11.01 GiB`），4K F16 + 32K `-fa on -ctk q4_0 -ctv q4_0` × `high`/`medium`/`low`（`TrustedHost`） | 4K `D`：`3.978 → 4.910 → 5.587 GiB`，命中率 **`40.12% → 49.36% (+9.24 pp) → 55.49% (+15.37 pp)`**，闪存读 **`41,947.9 → 35,525.1 (-15.3%) → 31,233.7 MiB (-25.5%)`**；32K `D`：`4.578 → 5.382 → 5.843 GiB`，命中率 **`40.84% → 48.92% (+8.08 pp) → 53.16% (+12.32 pp)`**，闪存读 **`37,965.7 → 32,575.4 (-14.2%) → 30,110.8 MiB (-20.7%)`** | 全窗口 `logcat -b events` 核验 **`ppr_lmkd = 0 / system_all_lmkd = 0`（0/0）**；4s 连续 `dumpsys battery` 采样全有效，`26.4 → 30.5 °C`（单臂最大 `ΔT = +1.6 °C <= +2.0 °C`）；未授权 `low` fail-soft 钳制回 `medium`（`50.80%`）；所采集生成文本 `SHA16` 全部一致；`[match].os="android"` 与 `android_mobile_io_threads` 规则命中 |
| **Env-1 Linux 核态 `cgroup v2` 16 GiB 容器 + 121.5 GiB 宿主机 UMA（Radeon 8060S `gfx1151` HIP）** | `systemd-run --user --scope -p MemoryMax=16G`（物理 DRM 显示 fail-closed vs `TrustedHost` `guard="off"` 对照）+ 宿主机原生 `30B-A3B` | 16 GiB 容器精确缩放 `hard_floor = 1.250 GiB`、`gui_delta = 0.625 GiB`，`high 28.85 → medium 32.10 (+11.3%) → low 34.75 (+20.5%) tg`；连接物理 DRM 显示器时删除 `DISPLAY/WAYLAND_DISPLAY` 仍 fail-closed 判 `display_state="active"`（`gui=0.625 GiB`, `105.70 tg`），`TrustedHost` 显式授权 `allow_headless_override=true + guard="off"` 对照 `gui=0.000 GiB`（`108.50 tg`）；宿主机 `121.496 GiB >= 96 GiB` 省略 `pct_default`（受 HIP 可用 GTT `58.989 GiB` 封顶），`high 53.80 / medium 54.40 / low 54.45 tg` 零回归 | 全组容器内 `memory.events` 实采 **`oom = 0 / oom_kill = 0`**；未授权 `low` fail-soft 钳制回 `medium`（`D=13.535 GiB`），`recommended_r_bytes` 锚定 `Medium`；所采集生成文本 `SHA16` 全部一致 |
| **Env-2 独显 HIP（RX 7900 XT 20 GiB `gfx1100`）**：同闲置快照零漂移与 `30B/80B` 暖跑 | 同闲置快照三档背靠背 dry-run + `30B-A3B Q2`（1 暖+2 测）+ `80B-A3B Q3`（1 暖+2 测） | 同闲置快照三档背靠背差分 **`exact_zero_byte_drift = True`、`span_D = 0 B`**（`h_eff = D = 16,200,376,320 B`、`hard_floor = 256 MiB`、`gui_delta = 1536 MiB`、`offsets = [0,0,0]`、`headroom_tier_effective = "auto"`）；暖跑 `30B` `high 86.45 / medium 91.70 / low 90.25 tg`、`80B Q3` `medium 14.60 / high 14.55 tg` | DRM 峰值 **`<= 18,512.2 MiB < 19,200 MiB`**；同组所采集生成文本 `SHA16` 一致；`discrete_gpu_route` 规则命中、`--profile-match-os=macos` fail-closed 拒收 |

### 4.2 `ppr-aos` 启动自动打包、盘读热保护与五平台默认构建对照

| 验证维度与平台 | 测试构型与代表模型 | 关键实测结果 | 数值、隔离与安全核验 |
|---|---|---|---|
| **`ppr-aos` 5 护栏启动自动打包（Env-1 / Env-2 / Env-4 / Env-5）** | `30B-A3B Q4_K_M`（48 层 / `16,740.4 MiB` 对齐侧车），显式 `aos_cache="auto_pack"` | **Env-1 `Q1`**：`skipped_regime` 零写盘；**Env-2 `Q2`**：`skipped_regime` 零写盘，**`Q3`**（`hs=1GiB`, `O_DIRECT`）冷打包 `63.61s` → 热复用启动 **`2.50s`**（`100% O_DIRECT`）；**Env-4 `Q4a`**：冷 `95.1s` → 热 **`14.1s`**（`100% F_NOCACHE`, `pageouts+=9`）；**Env-5 `Q4b`**：冷 `200.6s` → 热 **`97.9s`（`-102.7s`）**（`100% O_DIRECT`, `0 LMK`） | 四平台 `--ppr-dry-run` 严格 **0 写盘**、冷/热输出 **100% 逐位一致**、源模型目录零写入 |
| **Env-2 独显 HIP（RX 7900 XT 20 GiB）**：`Q3` 自动热保护、单变量探顶与后端正交叠测 | `30B` / `35B` / `80B` / `68G MoE`（`Q3` + `Q2` 负对照 + `[pass.backend.kernel_tuning]` 正交叠测） | `Q3` 自动启用 `prefill_protect_decode_hot`：`80B` 长文 **`8.38 → 13.63 tg (+62.6%)`**（P95 **`-38.0%`**）、多轮 **`+22.5% ~ +27.6%`**；`35B` 多轮 **`58.14 → 69.36 tg (+19.3% ~ +21.1%)`**；`30B` 多轮 **`+7.5%`**；`Q2` 负对照严守 `init=0` 零误触；`paged_floor_pct > 65%` 跨 3 模型单调退化（印证 `[55%, 65%]`）；`35B` 64K `Q4_0` 较 `F16` **`+18.1%`**；`30B Q3` `ngram-mod` **`+52.1%`**；`35B` 紧 Host（`hs=2GiB`）`direct_io + auto_pack` **`+13.5%` / P95 `-16.5%`** | 114 臂全部 DRM 峰值 **`<= 18,585.6 MiB < 19,200 MiB`**；同组贪心输出一致；与 `[pass.backend.kernel_tuning]` `mmvq standard/tuned` 完全正交逐位一致 |
| **Env-3 多卡/单卡 CUDA（`2 × T4` / `1 × T4`）**：`Q1` 负对照与 `Q3` 自动热保护 | `30B-A3B`：`2×T4 Q1` + `1×T4 Q3`（含 `paged_floor_pct` 探顶） | `2×T4 Q1` 严守 `init=0`（`82.44 tg`）；`1×T4 Q3` `paged_floor_pct` 在 **`65%`** 达峰值（`64.33 tg`，`70%/75%` 退化）；`1×T4 Q3` 自动热保护长文 **`38.92 → 43.76 tg (+12.44%)`**（驱逐 `-8.3%`）、两轮 `t2_tg +4.0%` | CTest 6/6 PASS、**`0 CUDA errors`**，`1×T4 Q3` 输出与 `2×T4 Q1` 全常驻 **100% 逐位一致** |
| **Env-4 / Env-5 紧内存 UMA 自动热保护与受信任放宽对照** | `30B-A3B` & `35B-A3B`（默认 `auto` + 显式 opt-in 配方 `TrustedHost` 对照） | **Env-4 M2**：`Q4a` 自动热保护 `30B` 长文 **`4.70 → 5.60 tg (+19.1% ~ +26.9%)`**（NVMe `-12.9% ~ -15.4%`、`pageouts+=0`），受信任放宽 + `F_NOCACHE` `30B +16.6% ~ +31.9%` / `35B +16.0% ~ +16.6%`；**Env-5 Adreno 735**：`Q4b` 自动热保护命中率 **`34.15% → 36.47%`**、闪存少读 **`-5.27 GiB`**；`io_threads=6` 较 `2` 提速 PP `+25%` / TG `+16.7%`；受信任放宽命中率 **`41.89% → 54.46%`**（闪存 `-21.5%`） | 全组贪心输出一致，未授权配方 fail-soft 钳制，Env-5 全程 **`0 LMK`** |

**五平台 `PPR_GGML_EXT=none` vs `v1.0` 默认表对照（`1 warmup + 3 runs`）**：

| 平台与负载 | `PPR_GGML_EXT=none`（`0 ggml/` diff） | `v1.0 default`（已核准默认表，`0 ggml.h` diff） | 数值、安全与收益核验 |
|---|---|---|---|
| **Env-1 Linux CPU**（`1.7B`, `--no-repack -t 8`） | `223.92 pp / 54.46 tg` | `none`（CPU 严格 `0 ggml/` diff） | 全词表与参考基线 **100% Bit-exact**，零扩展注入 |
| **Env-1 UMA Vulkan**（`30B-A3B` & `Inkling-2-Mini`） | `30B`: `824.21 pp / 79.06 tg`；`Inkling-2 B1`: `30.08 tg` | 5 项 Vulkan 扩展：`30B` **`827.03 pp / 76.66 tg`**；`Inkling-2 B1` **`36.33 tg (+20.78%)`**、`-np 4` **`79.12 sum (+20.92%)`** | 3/3 **100% Bit-exact**；`30B -np 4` 无小批回归 |
| **Env-1 UMA HIP `gfx1151`**（`30B-A3B`） | `788.20 pp / 52.16 tg` | 6 项 HIP 扩展：`778.97 pp / 52.40 tg` | 3/3 **100% Bit-exact**；混合项 `hip:rdna3_mmvq` 拒收纯 `base,fix` PASS |
| **Env-2 RX 7900 XT HIP `gfx1100`**（`30B-A3B` & `35B-A3B` 5 轮 Streaming QSA+MTP） | `30B`: `1,390.46 pp / 100.88 tg`（DRM `18,523.5 MiB`） | 6 项 HIP 扩展：`30B` **`1,710.36 pp (+23.0%) / 110.14 tg (+9.17%)`**（P95 `10.50 ms`, DRM `18,545.6 MiB < 19,200`） | 3/3 **100% Bit-exact**；5 轮并发 Streaming QSA+MTP 完成 **`700,670` 驱逐、0 溢出、DRM `< 19,200 MiB`**，CTest 6/6 PASS |
| **Env-3 `2 × T4` CUDA `sm_75`**（`30B-A3B` `-sm layer` + 16K Warm + ABI 3） | 稳态 `1,439.30 pp / 82.19 tg`；`-np 3` `112.88 sum`；`auto` Warm `132.0 MiB / 33.98 tg` | 3 项 CUDA 扩展：稳态 **`1,445.41 pp / 81.97 tg`**、`-np 3` **`119.74 sum (+4.84% vs none)`**；`cuda:kv_quant_warm` Warm **`28.88 MiB (-78.1%) / 45.16 tg (+31.93%)`**；`cuda:async_h2d` ABI 3 提速 **`9.8×–13.7×`** | 全 5 构型 15 轮 + 设备序置换（`0,1` vs `1,0`）**100% Bit-exact**；ABI 3 全词表 `151,936` logits **`byte_exact=true, max_abs_diff=0.0, cos=1.0`**；CUDA CTest 6/6 PASS |
| **Env-4 M2 16 GiB Metal**（`30B-A3B` 常规 & 稀疏） | 常规 `22.16 pp / 13.67 tg`；稀疏 `3.82 tg` | `metal:top_k_rows`：常规 **`22.43 pp / 13.75 tg`**；稀疏 **`3.85 tg`** | 3/3 **100% Bit-exact**；macOS CTest 6/6 PASS |
| **Env-5 Adreno 735 Vulkan**（`30B-A3B Q4_K_M`, 12 GiB RAM） | 触发 `[ppr-adreno] WARNING` 并在无修复管线编译阶段阻断 | `common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm`：3/3 通过，**`1.8 pp / 0.7 tg`**，峰温 `44.8 °C`，0 LMK | 0 告警；显式 `q8_0` 摘要 `-fa on` fail-closed（`rc=2`）PASS；运行期 `PPR_GGML_EXT=none` 篡改免疫 PASS |

### 4.3 每实例冻结分派、4 桶 Dry-Run、单流异步 H2D 与 ABI 2 同进程双上下文隔离

| 验证维度与平台 | 测试构型与代表模型 | 关键实测结果 | 数值、隔离与安全核验 |
|---|---|---|---|
| **Env-1 UMA Vulkan（Radeon 8060S, 128 GiB）**：ABI 2 独立调优与双上下文隔离 | `Inkling-2-Mini`（`-np 1`/`-np 4`）、`35B-A3B` & `30B-A3B`（`-np 4`）：`none` / `Std(0)` / `InkOnly(256)` / `Tuned(768)` | `Inkling -np 1`: `Std 23.86 → InkOnly 27.93 (+17.1%) / Tuned 27.97 (+17.9%)`；`Inkling -np 4`: `Std 46.16 → InkOnly 53.73 (+16.4%, vs none +23.7%)` 优于 `Tuned 50.71`；`30B/35B -np 4`: `Tuned` 较 `Std` **`+1.2%..+1.7%`** | 13/13 臂 `0` 重分配；**同进程双上下文 16 步 3/3**：`30B` (`0x300∥0x000`) `68/68` **`max_logit=0.0`**，`Inkling` (`0x300∥0x000` & `0x100∥0x200`) `68/68` 逐 token 一致（`flags` 零串扰） |
| **Env-1 UMA HIP（Radeon 8060S `gfx1151`, 128 GiB）**：ABI 2 每实例切换与双上下文隔离 | `30B-A3B`（`-np 1`/`-np 6`）、`35B-A3B` & `Inkling-2-Mini`（`-np 4`）：`none` / `Std(0)` / `Tuned(3)` | `30B -np 1`: `none 38.67 → Std(fix only) 42.69 (+10.4%)` 优于 `Tuned 37.60`；**`30B -np 6`: `Std 78.98 → Tuned 92.93 (+17.7%, vs none +14.1%)`**；`35B -np 4`: `Tuned 52.22 (+4.6%)` | 12/12 臂 `0` 重分配；**同进程双上下文 16 步 3/3**：`1.7B B=6` (`102/102, 0.0`)、`Inkling B=4` (`68/68, 0.0`)、`30B B=6`（并发 MMVQ ∥ MMQ：`102/102` 逐 token 一致，`flags 3→3 ∥ 0→0`） |
| **Env-2 独显 HIP（RX 7900 XT 20 GiB `gfx1100`）**：4 桶 Dry-Run、`Q3` 单流 & ABI 2 双上下文 | 18 跨模型调优臂 + 4 模型 Dry-Run 对照 + 5 组 `Q3` 小专家单变量标定 + 双上下文 `B=6/B=8` | Dry-Run 非专家偏差：`35B`（11.52 GiB PLE）`-0.0009%`（旧 `+467%`）、`68G MoE` `-0.0002%`；`Q3` 小专家单流较双分支 `80B +2.64%`、`35B +9.70%`、`30B +12.55%`（大专家保持双分支）；`1.7B -np 6` `Tuned 813.03` vs `Std 786.25 (+3.4%)`、`30B -np 4` `Std 178.39 (+38.9% vs none)` | 18/18 臂 DRM 峰值 `<= 18,545.8 MiB < 19,200 MiB`；**双上下文 2/2**：`B=6` (`78/78`) 与 `B=8` (`104/104`) 均 `flags 3→3 ∥ 0→0`、**`max_logit_abs_diff = 0.000000`** |
| **Env-3 多卡独显 CUDA（`2 × T4`）**：`Q3` 单流、多卡 `OpsTable` & 跨后端 fail-closed | `linux-cuda` 默认 3 扩展、`1×T4` Q3 紧 HS（`512MiB`/`2GiB`）+ `2×T4` `30B balanced` | `1×T4` Q3 单流实测较双分支 **`+4.99%..+6.17%`**，自动实绑 `single_stream_async_h2d`（`53.81 tg / 528.85 pp`）；`2×T4 balanced` 热态 **`238.53 tg`（均值 `165.26 tg / 1,421.47 pp`）** | CTest 6/6 PASS；HIP & Vulkan 调优跨后端请求双双 fail-closed（`capability_device_inapplicable`）；`frozen=true`、`ledger_strict_ok=true`、**`0 CUDA errors`** |
| **Env-4 / Env-5 UMA**：4 桶 PLE 保护、跨后端/缺扩展 fail-closed | **Env-4 M2** `30B/35B`；**Env-5 Adreno 735** `30B`（默认 3 扩展） | M2 `35B` 非 PLE 主干偏差 **`+0.0004%`** 且 10.7 GiB PLE 100% 计入统一池保超限 Fail-Closed；Adreno 735 识别 `q4b_uma_low`（`paged_floor=25%`）稳跑 `balanced` | M2 跨后端 HIP 调优 fail-closed PASS；Adreno 请求未编译 `vk_inkling2_fusion=on` 精准拒收（`capability_missing_g6_rebuild_required`）、**`0 LMK`** |

### 4.4 高并发投机治理、量化 Warm Cache、4K AoS 与原生块稀疏 `Streaming KV`

| 平台与能力 | 模型与场景 | 基线表现 | 优化后实测表现 | 收益与核验 |
|---|---|---|---|---|
| **Env-1 HIP `hip:fattn_kv_rows` WMMA `MMA_F16` Prefill** | `35B-A3B QSA` `16K Q8_0` | `PPR_GGML_EXT=none`: `612.08 pp / 28.49 tg`（旧扩展 `445.5 pp`） | **`698.87 pp / 37.63 tg`** | **`PP +14.2%`**（较旧 **`+56.9%`**）、**`TG +32.1%`**，`use_kv_rows=false` 常规核零改动 |
| **Env-1 Vulkan 并发投机门控 + `S>=3` `draft-mtp` 延迟追赶 + 混批封顶** | `35B-A3B QSA` `S=4` 并发 / `4→1` 长尾 / 混批 `ITL MAX` | `S=4` 无延迟追赶 `76.27 agg`（`off`: `71.8`）；混批 `ITL MAX 3.27 s` | **`S=4 94.00 agg`**（墙钟 `7.745s → 6.133s`）；混批 `ITL MAX 0.99 s` | **`S=4 +23.2%`**（较 `off +34.6%`），`4→1` 恢复 MTP Draft `47/72 = 65.3%`；`prompt_cache` `data_spec` 命中 `pcache_match=(True, True)`；`ITL MAX` **`-69.8%`** |
| **Env-1 Vulkan `vulkan:inkling2_fusion`（`VEC4`/`MAX_T=8`）& `vulkan:mmid_small_batch`** | `Inkling-2-Mini` B1 & B4 / `35B-A3B` B4 | `Inkling-2`: `B1 279.25 pp / 29.36 tg`，`B4 60.43 agg`；`35B`: `B4 101.40 agg` | `Inkling-2`: **`B1 330.46 pp / 35.55 tg`**、**`B4 69.42 agg`**；`35B`: **`B4 103.69 agg`** | `Inkling-2` **`B1 TG +21.1% / PP +18.3% / B4 +14.9%`**（`0/0` 重分配）；`35B` B4 **`+2.3%`** |
| **Env-1 / Env-2 / Env-3 量化 Warm Cache 融合 Gather（`{hip,cuda,vulkan}:kv_quant_warm`）** | `30B` 16K `M3-2 q3_ppr` / `68G` 53K `AUTO` / `235B` 36K `AUTO` | Env-1 HIP `F16`: `192 MiB / 41.02 ms`；Env-1 Vulkan `F16`: `132 MiB / 35.59 tg`；Env-3 CUDA `F16`: `132 MiB / 34.30 tg`；68G/235B `AUTO W=0`: `253.99 / 1206.2 ms` | Env-1 HIP **`42 MiB (-78.1%) / 30.06 ms (+36.5%)`**；Env-1 Vulkan **`28.88 MiB / 45.39 tg (+27.5%)`**；Env-3 CUDA **`28.88 MiB / 45.63 tg (+33.0%)`**；68G/235B **`AUTO W=32`: `232.48 / 1005.2 ms`** | Warm VRAM 统一降 **`-78.1%`**，自动解锁 68G/235B `AUTO W=32`（`-8.5% / -16.7%`）；15/15 内核 `bit_diffs=0` |
| **Env-1 / Env-3 / Env-4 并发共享 Exact-LRU Host Warm 池 + Prefill 末尾预热** | `30B-A3B` 16K `M3-2 q3_ppr`（`W=0` vs `W=24/32`） | Env-1 Vulkan `W=0: 19.60 tg`；Env-3 CUDA `W=0: 17.79 tg`；Env-4 Metal `W=0: 3.80 tg` | Env-1 **`W=32: 22.07 tg (+12.6%)`**；Env-3 **`W=24: 24.01 tg (+35.0%)`**；Env-4 **`W=24: 3.84 tg`** | `std::shared_mutex` 并发读者 + 原子 Exact-LRU + 批量 `memcpy`，**100% 逐位一致** |
| **Env-1 / Env-2 HIP `hip:fattn_bias_scan_mask`、`hip:rdna3_mmvq` 与混批封顶** | `Inkling-2-Mini` 非均衡 4 并发 Q8 / F16 KV；`30B` B1/B4 | Env-1 `Q8: 47.10 / F16: 45.78`；Env-2 `30B` `none`: `B1 105.14 / B4 183.99 agg` | Env-1 **`Q8: 52.38 (+11.2%) / F16: 52.05 (+13.7%)`**；Env-2 `30B` **`B1 117.93 (+12.2%) / B4 215.68 (+17.2%)`**，`Inkling-2` **`90.42 agg`** | `0/0` 重分配；HIP 混批 `ITL MAX` 降 **`-73.7%`**；DRM 峰值 `< 19,200 MiB` |
| **Env-2 HIP 原生块稀疏 `Streaming KV`（`35B-A3B QSA`，`CS=32K, G=4`）** | `F16 108K` / `Q8_0 200K (MTP)` / `Q4_0 512K` / `-np 2 --kv-unified` 8K×2 | 全精度超显存；历史 `dec256` 基线 `59.4 / 80.0 tg` | `F16 108K`: **`800.1 pp / 50.5 tg`**（MTP **`810.2 pp / 73.3 tg`**）；`200K Q8_0`: **`775.5 pp / 65.1 tg`**；`512K Q4_0`: **`727.7 pp / 46.7 tg`**；`dec256`（历史 `paged_floor=60%` 基线快照）：**`61.0 / 82.5 tg`** | 4 组黄金探针（含 917K 驱逐）**16/16 `bit_diffs=0`**；原生快照 **15/15 0-diff**；`-np 2` 8K×2 零溢出且单路续跑 `316.99 pp / 55.84 tg` 逐字一致；DRM `<= 18,844 MiB < 19,200 MiB` |
| **Env-2 4K AoS 侧车（`PPRAOS01 v2`）、跨类槽位重排与热路径池化** | `68G MoE` Disk-Bound `O_DIRECT`（150.7 GiB 读）& 混量化槽位重排；`30B/80B` 热路径 | 3 角色离散读 `3.0` 读/专家；68G 旧重排前 Prefill 断崖；30B `pp=554.6` / 80B `pp=93.7` | **AoS 侧车**：精确 **`1.000` 读/专家**（IOPS 降 **`3.0×`**、`pp +7.7%`）；跨类重排热 Prefill **`11.72×`**（48K combo `+12.3%`）；热路径池化 30B **`pp=672.4 (+21.4%)`** / 80B **`pp=134.1 (+43.3%)`** | 逐角色 XXH64 + 100% 逐位一致；ext4 `KvSpillArena O_DIRECT` 写/读 OS 页缓存 **`0` 页**；30B 少量分页 Host HS 恢复降 NVMe `~10×` |

### 4.5 各硬件环境典型模型与长上下文 NIAH 基准（`--ppr-preset balanced`）

以下汇总各环境在生产 `llama-server` 入口下使用 `--ppr-preset balanced` 的代表性模型与长上下文 NIAH 基准（注：部分早期长文基准采集于历史 `paged_floor=60%` 快照）：

- **Env-1（Ryzen AI Max+ 395 / Radeon 8060S 128 GiB UMA，Vulkan）**：
  - `30B-A3B` `8K balanced`：`129.3 / 452.0 pp`、**`78.58 / 76.87 tg`**（100% 常驻）；`8K / 32K / 64K`（`4K / 16K / 32K ctx`）：**`509.6 / 319.4 / 219.1 pp`**、**`61.96 / 46.87 / 31.76 tg`**（**3/3 NIAH PASS**）；`32K -np 4` 混跑纯 decode 窗口 `~70+ agg`（短 prompt `-np 4 / -np 8` `85.04 / 103.80 agg`）。
- **Env-2（RX 7900 XT 20 GiB VRAM + 96 GiB RAM，HIP）**：

| 模型规模 | 上下文与配置 | 自动规划 / 弹性借槽 / 投机 | Prefill (`tok/s`) | Decode (`tok/s`) | NIAH / 100ms DRM 峰值 |
|---|---|---|---:|---:|---|
| **30B-A3B MoE**（17.3 GiB，Q4_K_M） | `8K` / `128K`（`2K / 32K ctx`） | `8K`: `L0 F16`; `128K`: `auto q8_0` + Elastic 借 `1,536` 槽（`5.21 GiB`）, `ngram-mod` | `773.1` / **`874.9 / 786.0`** | **`77.16`** / **`44.24 / 29.92`** | **2/2 NIAH PASS** / DRM `90.6%` |
| **35B-A3B MoE**（29.84 GiB，内置 NextN） | `8K` / `216K -ctk/-ctv q4_0`（`2K / 32K / 137K ctx`） | `L0 F16` / `q4_0`, **`ngram-mod,draft-mtp`** | `262.1` / **`857.4 / 1,375.2 / 687.1`** | **`102.51`** / **`61.40 / 41.58 / 40.00`** | **3/3 NIAH PASS** / DRM `91.2–91.8%` |
| **80B-A3B Hybrid MoE**（45.2 GiB） | `8K`（热态）/ `64K`（`34K ctx`） | `L0 F16`, `ngram-mod` | `113.3` / **`822.9`** | **`68.88`** / **`12.30`** | **`34K` NIAH PASS** / DRM `90.2–90.5%` |
| **68 GiB MoE**（内置 NextN） | `48K` / **`128K`**（`1K ctx`） | `48K`: `auto q8_0` + Elastic + MTP; `128K`: **三阶退让 → `L3 M3-2 (q3_ppr)`**（保 `814` 槽） | `9.1` / **`38.7`**（`4.25×`） | `6.23` / **`3.51`** | **NIAH PASS** / DRM `89.8–92.3%` |
| **235B-A22B MoE**（133 GiB） | `8K` / **`128K`**（`1.4K ctx`） | `8K`: `L0 F16` + Cold-CPU; `128K`: **三阶退让 → `L3 M3-2 (q3_ppr)`**（保 `838` 槽） | `7.4` / **`18.65`** | `1.77` / `0.58`（短答） | **`1.4K` NIAH PASS** / DRM `90.5%` |
| **30B-A3B Mamba-2 Hybrid**（16.9 GiB） | `32K`（`22.7K ctx`） | `L0 F16`（KV 仅 `192 MiB`）, `ngram-mod` | **`1,078.5`** | **`43.11`** | **`22.7K` NIAH PASS** / DRM `90.4%` |

- **Env-4（M2 16 GiB UMA，`macOS 15.8` Metal）**：
  - `35B-A3B`（25.78 GiB `Q2_K_XL`，+4K AoS，`PPR_GGML_EXT=none` 历史快照）：`4K code` **`93.84 pp / 29.78 tg`**、`32K F16` **`190.57 pp / 12.46 tg`**（`PPR_DIRECT_IO=on` 压低 `pageouts 253 → 11 (-95.7%)`）、`64K Q4_0` **`186.13 pp / 13.56 tg`**（NVMe `-46.9%`）、`128K Q4_0` **`183.86 pp / 13.93 tg`**（NVMe `-55.8%`，32K/64K/128K NIAH 全 PASS）；`prompt_cache` `data_spec` 279 tok 命中（`TG 22.66 → 37.76`），`S=3→1` 延迟追赶恢复 `28/36 (77.8%)`；`v1.0` 默认 `metal:top_k_rows` 98/98 算子验收全通、32K `TG +1.6%`（`20.08 tg`）、128K `comp` 由 `421.3` 压至 `242.6 MiB`（省 `178.7 MiB`、`+145` 槽且零 CPU 回退告警）；`30B-A3B` `64K` 自动 `auto q8_0` + Elastic 借 `768` 槽（`2.60 GiB`）、`185.1 pp / 17.88 tg`（共享直拷 `bit_diffs=0`）。
- **Env-5（Snapdragon 8s Gen 3 / Adreno 735 12 GiB，`Android 16`）**：
  - `30B-A3B Q4_K_M`（17.3 GiB，远超机身总内存）：ARM64 CPU（`-ngl 0`）`5.67 pp / 0.62 tg`；Adreno 735 Vulkan（`v1.0` 默认表）`4K balanced` **`2.53 pp / 1.02 tg`**（`auto ngram-mod 12/12`，较无投机 `+70%`，`30.0–32.0 °C`，0 LMK）、`16K balanced`（773 tok）**`2.19 pp / 0.63 tg`**（NIAH 精确召回，`37.0 °C`，0 LMK）。

### 4.6 轻量 EAGLE-3 自动投机、显式/自动优先级与三阶退让四平台功能核验

> **验证口径**：采用严格对齐上游 `b13362` 规范的合成 EAGLE-3 GGUF（微型 4 层正负矩阵 + 匹配真实 30B `qwen3moe` 的 `109.69 MiB` 头与匹配真实 30B `nemotron_h_moe` 的 `148.63 MiB` 头）完成功能、门禁、生命周期与显存估算核验；**不声称合成权重的接受率或吞吐提速**。

| 平台与后端 | 覆盖用例 | 关键实测结果 |
|---|---|---|
| **Env-1 CPU**（`PPR_GGML_EXT=none`） | 16 项功能/负例/生命周期用例（含词表优先、无用 `-md` 剪枝、11 项不兼容负例门禁、强制 `D=0`、`-np 4 -b 16` 与 `--context-shift` + `prompt_cache`） | 全套 **PASS**：11/11 负测 fail-closed 零 `GGML_ABORT`，`draft-eagle3` 正常生成，全用例 100% 原始 token ID 一致 |
| **Env-1 Vulkan UMA**（Radeon 8060S，`PPR_GGML_EXT=none`） | 全套 16 项用例 + 真实 30B 目标 + `-ngld 0/1/2/99` 放置显存校准 | 全套 **PASS**：真实 30B 目标 100% 原始 token 一致；`-ngld 0` 实证共享输出 GPU-0 增长 `790.5 MiB`；`128K -ngld 1 → 2` 实测增幅 `+327.9 MiB` vs 预测 `+310.8 MiB`（`status=ok`） |
| **Env-4 Metal UMA**（M2 16 GiB，`PPR_GGML_EXT=none`） | 全套 16 项用例 + 真实 30B 目标（`4K balanced`） | 全套 **PASS**：真实 30B 目标（`growth=718.4 vs planned=962.5 MiB`，`status=ok`）100% 原始 token 一致，`SIGTERM rc=0` |
| **Env-2 HIP 独显**（RX 7900 XT 20 GiB，`PPR_GGML_EXT=none` + 原生 `b13362 reference`） | 全套 16 项微型用例 + 真实 30B（4K/32K/128K）+ 真实 30B Mamba-2 Hybrid `spec_ckpt` + 真实 68G NextN 模型 6 组显式/自动优先级与三阶退让 | 4K `code` 24/24 与原生 `b13362` 一致（`prose` 17/24 受 `none` 构建 `gfx1100 Q4_K B=2..4` 上游竞争影响）；`32K / 128K` 100ms 采样 DRM 峰值 **`18,944.63 / 18,475.36 MiB < 19,200 MiB`**；30B Hybrid `ckpt_fired=True` 且 100% 原始 token 一致；68G NextN 模型 6/6 原始 token 一致且 `[ppr-vram-audit]` 全 `status=ok`：显式 `-md` 走 EAGLE-3、`--models-dir` 自动发现 sidecar 让位内置 MTP、路由显式 `-md` 覆盖走 EAGLE-3，以及三阶退让（`40K` 退让至内置 `ngram-mod,draft-mtp`、`48K` 卸载 MTP 恢复 `ngram-mod`、`64K` 跳过 MTP 退让全部投机切入 `L3_m3_2_q3`）全部验证通过 |

---

## 5. 已知平台边界与未测范围如实说明

- **Windows（`_WIN32` / DXGI）未实测边界**：当前无原生 Windows / MSVC 构建与实机硬件环境；`windows_desktop_uma` 比例余量公式、DXGI `Budget - CurrentUsage` 源码分支及 `facts.os == "windows"` / `[match].os = "windows"` 仅通过 Linux 侧跨平台源码静态检查与合成事实三模单元测试覆盖，不宣称已完成原生 MSVC 构建或 Windows 实机验收。
- **EAGLE-3 社区权重未实测边界**：EAGLE-3 功能、双层门禁、显存估算、优先级与三阶退让均使用对齐上游 `b13362` 规范的合成权重验证，不含真实社区权重接受率或吞吐收益宣称。
- **Metal 分页 `F8_E4M3`**：常驻模式已通过 100% SHA-256 验证；分页模式受上游 Metal 分页 `MUL_MAT_ID` 算子限制自动 fail-closed 拦截。
- **Adreno 735 闭源 Vulkan 驱动**：
  - 需保持默认 `safe_ubatch = 8` 与 `-fa auto` F16 FA 护栏（`n_tokens > 8` 会切入含 22 处 `unpack8` 的 `mul_mm_funcs.glsl` 及易编译失败的 `mul_mm.comp`）；
  - `android-vulkan` `v1.0` 默认表已包含 `vulkan:adreno_q4k`（`ABI 2`），统一修复 `Q4_K` / `Q6_K` / `Q8_0` / `Q2_K` / `Q3_K` / `Q5_K` / `IQ4_XS` 与 `Q8_0` FA 并闭合 `NUM_COLS=1..8`；显式以 `PPR_GGML_EXT=none` 构建纯主线时仅 `Q4_0` / `IQ4_NL` / `F16` / `F32` 可直跑 Vulkan（其余量化启动按最终设备放置显式告警，建议使用默认扩展表或 `-ngl 0` ARM64 CPU）。
- **并行与覆盖限制**：多卡支持按层切分（`-sm layer`）；`-sm tensor` / `-sm row`、自定义 `-ot` 与 `--override-kv` 会显式 fail-closed 拒绝。
- **上游 `b13362` EAGLE-3 与 `gfx1100` 纯主线注记**：`-fit on` 无分配阶段跳过共享权重 EAGLE-3（由 PPR `plan_kv_auto` 负责显存预留）；多卡 `-sm layer` 拆分外挂头为保守估算；`gfx1100` 在显式禁用扩展（`PPR_GGML_EXT=none`，未启 `hip:rdna3_mmvq`）下 `Q4_K B=2..4` 存在上游 LLVM 21 非确定性竞争。
