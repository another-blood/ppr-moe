# 测试与验证结果

本文档汇总当前主线（基于 `llama.cpp b12992`，严格 `0 ggml/` diff）及相邻同架构基线（`b12865`，已逐项标注版本）在多平台硬件配置上的数值一致性、多架构兼容、并发稳定性与吞吐实测结果。说明中仅保留无品牌的硬件芯片型号、内存/显存容量及操作系统类型与版本，已剥离整机/厂商/平台品牌、设备标识、网络地址与本地路径。

---

## 1. 测试环境配置总览

| 环境编号 | 内存域分类 | 硬件规格（CPU / GPU / 显存与内存） | 操作系统与运行后端 |
|---|---|---|---|
| **Env-1** | Type B（高带宽 UMA） / 纯 CPU | Ryzen AI Max+ 395 / Radeon 8060S / 128 GiB 统一内存 | `Ubuntu 26.04.1 LTS`（x86_64，CPU + Vulkan） |
| **Env-2** | Type C（独显 + 大主存） | Ryzen 9 7950X3D / RX 7900 XT（20 GiB VRAM）/ 96 GiB RAM | `Ubuntu 26.04.1 LTS`（x86_64，ROCm 7.1 / HIP） |
| **Env-3** | 多卡独显（`-sm layer`） | 4 vCPU / 2 × T4（16 GiB × 2 VRAM）/ 30 GiB RAM | `Linux x86_64`（CUDA 13.0） |
| **Env-4** | Type B（ARM64 桌面 UMA） | M2（8 核 CPU / 10 核 GPU）/ 16 GiB 统一内存 | `macOS 15.8`（`arm64`，CPU + Metal） |
| **Env-5** | Type B（移动端紧内存 UMA） | Snapdragon 8s Gen 3 / Adreno 735 / 12 GiB RAM（可用约 11 GiB） | `Android 16`（API 36，`arm64-v8a`，CPU + Vulkan） |

---

## 2. 验证口径与门禁标准

1. **构建与内存安全门禁**：
   - 全部平台构建均通过 `reference_tree:ggml == tree:ggml` 校验（**`0 ggml/` diff**）。
   - 核心单元与并发压测在 `Ubuntu 26.04.1 LTS`（4 KiB 页）与 `macOS 15.8`（16 KiB 页）均通过 **Normal**、**ASan + UBSan (+ LSan)** 与 **TSan** 三档检查，零数据竞争、零越界访问、零内存泄漏。
2. **两档可审计数值合同**：
   - **同后端精确档**（CPU / Type A / Type B UMA / Type C 关闭 Cold-CPU）：在相同有效 `n_ubatch` 下，输出 logits 与原生 `llama.cpp` 参考基线达成 **100% 原始 SHA-256 逐字节一致**（`max_abs_diff = 0.0`）。
   - **Type C 低覆盖 Cold-CPU 协作档**：CPU/GPU 浮点归约顺序不同，不做舍入后“达标”表述，直接如实报告未舍入 `min_cosine`、argmax 一致数与非有限值计数（0 non-finite）。
3. **系统与桌面安全护航**：
   - 桌面端测试均在默认 `PPR_DESKTOP_VRAM_GUARD=auto` 下完成，确保显存/统一内存受限于安全余量内，进程退出后 100% 归还系统资源。

---

## 3. 跨平台功能与数值一致性矩阵

| 环境与后端 | 实测基线 | `0 ggml/` diff | 缩放专家（`NVFP4` / `F8_E4M3`） | 多架构 MoE 矩阵（`qwen3` / `qwen2` / `glm4` / `gpt-oss MXFP4` / `olmoe`） | 大模型实测与多并发验证 |
|---|---|---|---|---|---|
| **Env-1 CPU**（`Ubuntu 26.04.1 LTS`，Ryzen AI Max+ 395，含 `-ngl 0`） | `b12992` | 通过 | **5/5** 100% SHA-256 | **4/4** 100% SHA-256（`gpt-oss MXFP4` 纯 CPU 干净 fail-closed） | 30B-A3B `-np 1`（`b12992`）与 `-np 4`（`b12865`）均与原生参考 **100% SHA-256 逐字节一致** |
| **Env-1 Vulkan UMA**（`Ubuntu 26.04.1 LTS`，Radeon 8060S，128 GiB） | `b12992` | 通过 | **5/5 常驻 + 5/5 分页** 100% SHA-256 + 3/3 故障注入 fail-closed | **5/5 常驻 + 5/5 分页** 100% SHA-256 | 30B-A3B 原生参考 == `auto` == `4 GiB` 分页（5,252 次驱逐）**100% SHA-256**；`llama-server -np 4` 单路取消隔离与内存 100% 回收通过 |
| **Env-2 HIP**（`Ubuntu 26.04.1 LTS`，RX 7900 XT 20 GiB + 96 GiB RAM） | `b12992` | 通过 | **5/5 常驻 + 5/5 分页** 100% SHA-256（含 3 组故障注入全通过） | **5/5 常驻 + 5/5 分页** 100% SHA-256 | 30B / 80B 精确档 100% SHA-256；80B `llama-server -np 4` 单路取消隔离通过；235B Cold-CPU 协作运行稳定，全程显存未触及安全上限且退出完全归还 |
| **Env-3 CUDA 多卡**（`Linux x86_64`，2 × T4 16 GiB × 2，`-sm layer`） | `b12865`（历史实测） | 通过 | `b12865` 非 NVFP4 多架构验证通过 | 7 个多架构模型按层切分验证通过 | 30B-A3B 单/双卡与强制分页均与原生参考同后端 **100% 逐字节一致**（`b12992` 尚未在 CUDA 2×T4 复跑） |
| **Env-4 Metal UMA**（`macOS 15.8`，M2，16 GiB 统一内存） | `b12992` | 通过 | `NVFP4` **3/3 常驻+分页** & `F8_E4M3` **2/2 常驻** 100% SHA-256（`F8_E4M3` 分页干净 fail-closed） | **5/5 常驻 + 5/5 分页** 100% SHA-256 | 超物理内存 30B-A3B（18.56 GB > 16 GiB）`auto == 4 GiB` 分页 **100% SHA-256**；`llama-server -np 4` 取消隔离与优雅退出通过 |
| **Env-5 CPU + Vulkan UMA**（`Android 16`，Snapdragon 8s Gen 3 / Adreno 735，12 GiB） | `b12992` | 通过 | Adreno 735 Vulkan `NVFP4` & `F8_E4M3` **常驻+分页 100% SHA-256** | Adreno 735 Vulkan `gpt-oss MXFP4` **常驻+分页 100% SHA-256** | 17.3 GiB 30B 纯 CPU 3/3 **100% SHA-256**；Adreno 735 Vulkan + `UnifiedCsTarget` 5/5 **100% SHA-256**，全程温控平稳（峰值 ≤ 36.3 °C） |

> 注：在强制紧分页触发多 `BankClass` 导致 `safe_ubatch_limit = 1` 的混合缩放用例中，经在 `b12992` 下于 Radeon 8060S Vulkan、RX 7900 XT HIP 与 M2 Metal 上对齐相同有效 `ubatch=1` 复核，参考与分页输出均达到 **100% 原始 SHA-256 逐字节一致**。

---

## 4. 实测吞吐基线

以下数据按实际测试引擎基线分别标明版本、运行入口与代表性实测值（均使用开源 `Q4_K_M` 量化模型，默认开启桌面显存安全护航）：

### 4.1 Env-2：RX 7900 XT（20 GiB VRAM）+ Ryzen 9 7950X3D + 96 GiB RAM（`Ubuntu 26.04.1 LTS`，HIP）

| 模型规模（Q4_K_M） | 引擎基线与入口 | 场景与配置 | 实测吞吐 | 关键指标与数值核验 |
|---|---|---|---|---|
| **80B-A3B Hybrid MoE**（~46 GiB） | `b12992`（`ppr-replay`） | Pinned-HS + `sync` 预热精确档（`128p+64d`） | **`109.27 pf / 51.55 dc tok/s`** | 峰值 VRAM `17.83 GiB`，100% SHA-256 精确档 |
| **80B-A3B Hybrid MoE**（~46 GiB） | `b12992`（`llama-server`） | 交互式 `-c 32768 -np 2`（Pinned-HS + `sync` 预热 + 纯 GPU 精确档） | 首轮 100 tokens **`55.06 tok/s`** | 峰值 VRAM `18.00 GiB`；`-np 4` 并发取消隔离通过 |
| **80B-A3B Hybrid MoE**（~46 GiB） | `b12865`（`ppr-replay`） | 精确热态 `-np 1`（`512p+256d`，全量锁页直连 DMA） | **`59.52 tok/s`**（稳态后半程 **`61.27 tok/s`**） | 相对关闭锁页 `hs_copy` 降 **99.4%**，达 GPU 算力上限约 `98.7%`，100% SHA-256 一致 |
| **80B-A3B Hybrid MoE**（~46 GiB） | `b12865`（`ppr-replay`） | 冷启动 `PPR_HS_WARMER=sync` 预热 vs 冷盘（`128p+128d`） | **`48.66`** vs `24.61 tok/s`（**`1.98×`**） | NVMe 随机读盘字节降 **95.0%**，100% SHA-256 一致；`auto` 对活跃推理零干扰（`0.99×`） |
| **80B-A3B Hybrid MoE**（~46 GiB） | `b12865`（`ppr-replay`） | 全自动开箱多并发 `-np 4 / -np 8` | **`64.18`** / **`155.35 agg tok/s`** | 并发联动 Cold-CPU + 锁页 DMA 相对基线默认提升 **`1.99× / 2.27×`** |
| **235B-A22B MoE**（~133 GiB，3 分片） | `b12992` / `b12865` | 三级分页 + Cold-CPU 协作：`b12992` `bs=1` / `b12865` `bs=1`, `-np 2`, `-np 4` | `3.06`（`b12992`）；`3.85` / `1.47` / `1.93 agg tok/s`（`b12865`） | `-np 2 / -np 4` 相对全 GPU 搬运提速 **`+54.3% / +31.2%`**，H2D 降约 **70%**；`-np 4` 未舍入 `min_cosine = 0.988971`、`67/68` argmax 一致、`0` 非有限值 |
| **235B-A22B MoE**（受限 32 GiB RAM） | `b12865`（`ppr-replay`） | `-np 4` 可选跨层预测器 `auto` vs `off` | **`1.079`** vs `1.007 agg tok/s`（**`+7.15%`**） | 独立 **12 槽** `BypassPrefetchRing` 跨流去重命中率 `85.0%`，**0 次 Host HS 驱逐反噬** |

- **显存安全验证（`b12992`）**：桌面常驻基线约 `2.46 GiB` → 80B `-np 4` 峰值 `18.03 GiB` → 235B 峰值 `17.83 GiB` → 进程退出后回落至 `2.47 GiB`（全程低于安全警戒线，显存 100% 归还）。

### 4.2 Env-1：Ryzen AI Max+ 395 / Radeon 8060S + 128 GiB 统一内存（`Ubuntu 26.04.1 LTS`，Vulkan UMA）

| 模型规模（Q4_K_M） | 引擎基线与入口 | 场景与配置 | 实测吞吐 | 关键指标与对比结论 |
|---|---|---|---|---|
| **30B-A3B MoE**（~18.6 GB） | `b12992`（`ppr-replay`） | `auto` 全常驻直通（`128p+64d`） | **`115.5 pf / 80.3 dc tok/s`** | 100% 原始 SHA-256 一致，与原生参考性能齐平 |
| **30B-A3B MoE**（~18.6 GB） | `b12865`（`llama-server`） | `-c 32768` 多并发 `-np 4` / `-np 8` | **`85.04`** / **`103.80 agg tok/s`** | 6 波次长上下文总计 `74,774` prompt tokens 稳定无抖动，单路中途取消零误伤，退出后内存 100% 回收（`b12992` 亦复验 `-np 4` 取消隔离与退出回收通过） |

### 4.3 Env-4：M2 + 16 GiB 统一内存（`macOS 15.8`，Metal UMA）

| 模型规模（Q4_K_M） | 引擎基线与入口 | 场景与配置 | 实测吞吐 | 关键指标与对比结论 |
|---|---|---|---|---|
| **30B-A3B MoE**（18.56 GB > 16 GiB 物理内存） | `b12992`（`ppr-replay`） | `auto` 混合常驻+分页（`128p+64d`，`F_NOCACHE` + 零拷贝） | **`35.62 pf / 8.96 dc tok/s`** | `swapouts = 0`，100% SHA-256 一致 |
| **30B-A3B MoE**（18.56 GB > 16 GiB 物理内存） | `b12865`（`ppr-replay`） | `4 GiB` 全 48 层分页 / `auto` 零拷贝对比（`128p+64d`） | **`29.48 pf / 6.92 dc`** · **`36.83 pf / 9.27 dc tok/s`** | 零拷贝相对同步写入提速 **`+14.0%..+20.0%`**，`h2d_submit` 降至 `0.1 ms`，`swapouts = 0`，`pageouts` 较缓冲读取降 17–80× |
| **30B-A3B MoE**（18.56 GB > 16 GiB 物理内存） | `b12992`（`llama-server`） | `-c 4096 -np 4`（含单路中途取消） | 4 路总耗时 **`16.37 s`** | 单路取消完全隔离，服务退出 `rc=0` |

### 4.4 Env-5：Snapdragon 8s Gen 3 / Adreno 735 + 12 GiB RAM（`Android 16`，`arm64-v8a`）

| 模型 / 场景 | 引擎基线与后端 | 实测效果 | 关键指标与对比结论 |
|---|---|---|---|
| **30B-A3B MoE**（~17.3 GiB） | `b12992`（纯 CPU `SlotPool` 分页） | 相对原生参考提速 **`6–7×`**（紧内存小槽最高 **`17–19×`**，`b12865`） | `VmSwap = 0`，100% 原始 SHA-256 一致；叠加线性预测器进一步提速最高 **`+24%`** |
| **紧凑 MoE**（`Q4_0 + Q6_K`） | `b12992`（Adreno 735 Vulkan UMA + `UnifiedCsTarget`） | **`5.34 → 6.14 (+15.0%) → 6.52 tok/s (+22.1%)`** | 5/5 与原生 Vulkan 100% SHA-256 逐字节一致，**0 次统一内存 CS 驱逐反噬**，电池峰温 `30.5 °C` |

---

## 5. 已知平台与算子边界

- **Metal 分页 `F8_E4M3`**：常驻模式已通过 100% SHA-256 验证；分页模式受上游 Metal 分页 `MUL_MAT_ID` 算子支持度限制，当前自动 fail-closed 拦截。
- **部分移动端闭源 Vulkan 驱动**：个别旧版 Adreno 私有驱动执行 `Q4_K` 矩阵向量着色器可能返回 `VK_ERROR_UNKNOWN`；此类设备可通过同二进制传 `--ngl 0` 走纯 CPU 精确模式，或在 Vulkan 下选用 `Q4_0` / `Q6_K` / `Q8_0` / `NVFP4` / `F8_E4M3` / `MXFP4`。
- **并行与覆盖限制**：多卡支持按层切分（`-sm layer`）；`-sm tensor`（`LLAMA_SPLIT_MODE_TENSOR`）、自定义 `-ot` tensor override 与 `--override-kv` 会显式 fail-closed 拒绝；`-sm row` 不在支持范围内。
