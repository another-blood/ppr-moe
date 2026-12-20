# 编译与部署说明

本文档说明如何从源码构建 PPR-MoE（`v0.6.17`），并部署运行 `llama-server` 与 `llama-cli`。  
当前引擎固定上游基线为 `llama.cpp b13362`（见 [scripts/llama-pin.env](../scripts/llama-pin.env)），默认主线严格维持 **`0 ggml/` diff**（全部 14 份可选编译期 `PPR_GGML_EXT` 扩展严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫），全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 1. 环境前提

| 目标平台与后端 | 最低依赖 | 说明 |
|---|---|---|
| **Linux 通用前提** | `cmake >= 3.20`、`ninja`、`git`、支持 C++17/C++20 的编译器；推荐内核支持 `io_uring`（缺省自动降级 `pread`）；内置便携 SHA-256 | 构建脚本会自动拉取固定上游提交，校验补丁哈希与 `0 ggml/` diff 门禁 |
| **Linux Vulkan** | Vulkan Loader + `glslc` + `SPIRV-Headers` | 推荐用于大内存统一内存平台（UMA）与桌面 GPU；可通过 `Vulkan_GLSLC_EXECUTABLE` / `SPIRV_Headers_DIR` 指定工具链 |
| **Linux AMD ROCm HIP** | ROCm（默认 `/opt/rocm`，可用 `ROCM_PATH` 覆盖；Ubuntu 系统包 ROCm 建议取消 `ROCM_PATH`） | 通过第 4 参数传入目标架构 `AMDGPU_TARGETS`（如独显 `gfx1100`、强 UMA `gfx1151` 等） |
| **Linux NVIDIA CUDA** | CUDA Toolkit（支持 CUDA 12/13） | 通过第 4 参数传入目标算力 `CUDA_ARCHITECTURES`（如 `75`、`80`、`86`、`89`） |
| **Linux 纯 CPU** | x86_64 Linux（推荐 AVX2 / AVX-512） | 零 GPU 依赖，同配置关闭权重重排（`--no-repack`）下与原生 `llama.cpp` 原始 logits 逐位一致 |
| **macOS Apple Silicon（Metal / CPU）** | macOS `arm64` + Xcode Command Line Tools + `cmake >= 3.20`（可选 `ninja`，零 Homebrew 依赖） | 内嵌 Metal 着色器库（`GGML_METAL_EMBED_LIBRARY=ON`）与内置便携 SHA-256，默认启用 `512 MiB` UMA 头寸、Metal `ne02 <= 1024` GEMM 子类拆分、`60%` 强 UMA 保底与共享内存直拷 |
| **Android `arm64-v8a`（CPU / Vulkan）** | Android NDK（`ANDROID_NDK_HOME`）；Vulkan 模式另需宿主提供 `vulkan/vulkan.hpp`（`VULKAN_HPP_INCLUDE_DIR` 或系统 `vulkan-headers`） | 零外部库依赖；采用 `BUILD_SHARED_LIBS=ON`，部署时须将同一次构建输出的全部 `bin/lib*.so`（除 `libllama.so` 与 `libggml*.so` 外，`llama-server` 另依赖 `libllama-server-impl.so`、`libllama-common.so`、`libmtmd.so`，`llama-cli` 另依赖 `libllama-cli-impl.so`）一并推送并设置 `LD_LIBRARY_PATH` |

---

## 2. 一键构建

构建产物默认输出至 `build/` 目录（已被 `.gitignore` 忽略）。默认同时构建已接入 `PPR_EXPERTS=1` 的 `llama-cli` 与 `llama-server`（如需跳过可传 `PPR_BUILD_CLI_SERVER=0`）：

```bash
# 1) Linux Vulkan（默认 core-0diff；可选组合 vulkan:inkling2_fusion,vulkan:kv_quant_warm,vulkan:mmid_small_batch；dGPU Disk-Bound 可加 common:sched,vulkan:async_h2d）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-vulkan ondemand build/vulkan

# 2) Linux AMD ROCm HIP（示例 gfx1100；推荐叠加 hip:fattn_kv_rows,hip:fattn_bias_scan_mask,hip:rdna3_mmvq；Disk-Bound/M3-2 可叠加 common:sched,hip:async_h2d,hip:kv_quant_warm）
PPR_GGML_EXT="common:sched,hip:async_h2d,hip:kv_quant_warm,hip:fattn_kv_rows,hip:fattn_bias_scan_mask,hip:rdna3_mmvq" PPR_BUILD_CLI_SERVER=1 \
  ./scripts/build-linux-hip ondemand build/hip https://github.com/ggml-org/llama.cpp.git gfx1100

# 3) Linux NVIDIA CUDA（示例 75，请按实际 SM 算力替换，如 80 / 86 / 89；可选 common:sched,cuda:async_h2d,cuda:kv_quant_warm）
PPR_GGML_EXT="common:sched,cuda:async_h2d,cuda:kv_quant_warm" PPR_BUILD_CLI_SERVER=1 \
  ./scripts/build-linux-cuda ondemand build/cuda https://github.com/ggml-org/llama.cpp.git 75

# 4) Linux 纯 CPU
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-cpu ondemand build/cpu

# 5) macOS Apple Silicon（默认 core-0diff 推荐 Prefill 优先；紧内存长文/重 Decode 可选 metal:top_k_rows）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-macos ondemand metal build/macos-metal
PPR_GGML_EXT="metal:top_k_rows" PPR_BUILD_CLI_SERVER=1 ./scripts/build-macos ondemand metal build/macos-metal-topk
PPR_BUILD_CLI_SERVER=1 ./scripts/build-macos ondemand cpu build/macos-cpu

# 6) Android arm64-v8a（默认 core-0diff；Adreno Vulkan 运行 Q4_K/Q6_K 推荐加 vulkan:adreno_q4k）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-android ondemand cpu build/android-cpu
PPR_GGML_EXT="vulkan:adreno_q4k" PPR_BUILD_CLI_SERVER=1 \
  ./scripts/build-android ondemand vulkan build/android-vulkan-adreno-q4k
```

### 可选编译期扩展 `PPR_GGML_EXT`
默认不设置（`PPR_GGML_EXT=""`）时严格保持 **`0 ggml/` diff**；启用任意以下 **14 份**可选扩展均严守 **`0 ggml/include/ggml.h` diff** 并配编译期 ABI `#error` 守卫，支持同后端叠加（`scripts/ggml-ext.sh` 显式输出全部 14 项 `ON/OFF` 防止增量重配残留，详见 [scripts/ggml-ext.sh](../scripts/ggml-ext.sh)）：

| 扩展令牌 | 补丁路径 | 用途 |
|---|---|---|
| `common:sched` | `engine/ggml-ext/common/sched-hooks.patch` | 通用调度钩子，配合异步 H2D 自动跳过空热/冷分支 |
| `hip:async_h2d` | `engine/ggml-ext/backends/hip/sched-async-h2d.patch` | ROCm HIP 确定性零预测异步 H2D 重叠与可选单核页锁定同步（`ABI 3`，Disk-Bound `level_2b` 自动启用） |
| `hip:kv_quant_warm` | `engine/ggml-ext/backends/hip/kv-quant-warm.patch` | ROCm HIP 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 4-输入融合 `Warm+Hot -> F16` Gather（`ABI 2`） |
| `hip:fattn_kv_rows` | `engine/ggml-ext/backends/hip/fattn-kv-rows.patch` | ROCm HIP 开放 `FlashAttention over kv_rows`（`ABI 1`，含 AMD WMMA `MMA_F16` Prefill 与 RDNA3 量化优先 `fattn-tile` + CDNA `MFMA` 守卫） |
| `hip:fattn_bias_scan_mask` | `engine/ggml-ext/backends/hip/fattn-bias-scan-mask.patch` | ROCm HIP 在多槽非统一 KV（`-np > 1`, `kv_unified=false`）下为 `bias_indexed` 注意力启用 `KV_max` 早退（`ABI 1`） |
| `hip:rdna3_mmvq` | `engine/ggml-ext/backends/hip/rdna3-mmvq.patch` | ROCm RDNA3（`gfx1100`/`gfx1151`）多 token `MUL_MAT_ID` `B=2..8` 提速（外提 `kbx_row_off` 无内循环分支）并修复 `q4_K`/`q5_K` 偶数行 VGPR 竞争与奇数尾行守卫（`ABI 1`） |
| `cuda:async_h2d` | `engine/ggml-ext/backends/cuda/sched-async-h2d.patch` | CUDA 确定性零预测异步 H2D 重叠与可选单核页锁定同步（`ABI 3`） |
| `cuda:kv_quant_warm` | `engine/ggml-ext/backends/cuda/kv-quant-warm.patch` | CUDA 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 4-输入融合 `Warm+Hot -> F16` Gather（`ABI 2`） |
| `vulkan:async_h2d` | `engine/ggml-ext/backends/vulkan/sched-async-h2d.patch` | 独显 Vulkan 专用传输队列合批异步 H2D（`ABI 2`，UMA 自动静态旁路，Disk-Bound `level_2b` 自动启用） |
| `vulkan:adreno_q4k` | `engine/ggml-ext/backends/vulkan/adreno-q4k.patch` | Adreno Vulkan `ABI 2` 全量化 `unpack8` 统一补丁（含 `Q4_K`/`Q6_K`/`Q8_0`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS`、`Q8_0` FA 与运行期 `min(NUM_COLS, p.ncols)` 闭合 `NUM_COLS=1..8`） |
| `vulkan:inkling2_fusion` | `engine/ggml-ext/backends/vulkan/inkling2-fusion.patch` | Vulkan 移植全部 6 个 `Inkling-2` 融合 GLSL 着色器（含 `VEC4`/`MAX_T=8` 升级与 `ggml_vk_graph_optimize` 原子保护 `0/0` 重分配，配 `GGML_VK_DISABLE_INKLING2_FUSION=1` 开关，`ABI 1`） |
| `vulkan:kv_quant_warm` | `engine/ggml-ext/backends/vulkan/kv-quant-warm.patch` | 纯 Vulkan 1.1 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 2/4-输入融合 `Warm+Hot(F16\|F32) -> F16` Gather（`precise` 非 FMA，`ABI 1`） |
| `vulkan:mmid_small_batch` | `engine/ggml-ext/backends/vulkan/mmid-small-batch.patch` | Vulkan 小批量 MoE 合并单次 3D dispatch 与 `B >= 2` `MUL_MAT_ID_MUL` 融合（`ABI 1`） |
| `metal:top_k_rows` | `engine/ggml-ext/backends/metal/top-k-rows.patch` | Apple Silicon Metal `ABI 1` 片上 SRAM 原生 `ggml_internal_top_k_rows` + `kv_rows + fa_vec` 广播 mask / 内存膨胀修复（128K `comp` 较 `core-0diff` 省 `178.7 MiB`、`+145` 槽且消除 CPU 回退；紧内存长文/重 Decode 推荐，Prefill 优先推默认 `core-0diff`） |

### 2.1 运行零模型 CTest 回归测试
构建完成后可直接运行随仓 6 套零模型 C++17 CTest 测试（不依赖模型权重）：
```bash
# 常规 CTest（自动定位与 scripts/llama-pin.env 匹配的构建目录，也可显式传入 cmake 构建目录）
./scripts/run-tests.sh

# 运行 Normal + ASan/UBSan/LSan + TSan 全量 18 组测试
./scripts/run-tests.sh --all-sanitizers
```

> **离线或镜像仓库构建提示**：若本地已有 `llama.cpp` 仓库副本，可传入本地路径作为仓库参数避免重复网络拉取；将 `<mode>` 设为 `reference` 可构建同提交原生参考基线用于对照验证。

构建完成后，可执行文件与全部运行时共享库（`lib*.so` / `lib*.dylib`，含 `libllama*`、`libggml*`、`libllama-common*`、`libmtmd*`、`libllama-server-impl*`、`libllama-cli-impl*`）位于 `build/<backend>/ondemand/cmake/bin/`：
- `llama-server` / `llama-cli`：OpenAI 兼容 HTTP/SSE 服务与命令行推理入口
- `ppr-inspect`：模型 MoE 结构与专家布局探测工具
- `ppr-typec-probe`：设备后端与分页槽位硬件自检工具
- `ppr-pack-aos`：离线 4 KiB 对齐只读 AoS 侧车打包工具（`PPRAOS01`，用法：`ppr-pack-aos -m <model.gguf> -o <model.gguf.ppr-aos> [--layers 0-7]`）

---

## 3. 部署运行 `llama-server`

在 `llama-server` 中推荐通过命令行参数 `--ppr-preset balanced`（在 `llama-cli` 中请使用环境变量 `PPR_PRESET=balanced`）一键启用场景预设（配置覆盖顺序严格为 `CLI > --config > --config-dir > 环境变量 > --ppr-preset > 默认值`）：
- **`--ppr-preset balanced` / `PPR_PRESET=balanced`（日常推荐）**：自动启用分级 KV 联合规划（`kv=auto`）、弹性 KV 尾段借用（`elastic=auto`）、低覆盖 Cold-CPU（`cold_cpu=auto`）、异步重叠（`async_overlap=auto`, `async_h2d=auto`）、自动投机串联与两阶段 KV 退让（`spec_auto=auto`）、自适应投机步长（`spec_adaptive_d=auto`）与多并发专家感知微批调度（`slot_sched=auto`）。
- **`--ppr-preset exact` / `PPR_PRESET=exact`（严格无损精确档）**：锁定无损 `tier_a`、`kv_auto_exact=1`、关闭 `elastic` / `cold_cpu` / `async_h2d` / `spec_auto` / `pinned_sync`，在**同后端、相同有效 KV 类型、微批、线程及 token 轨迹**的已验证配置下保障逐位一致（纯 CPU 对照须同时加 `--no-repack`，并请核对启动日志 `[ppr-numeric]` 中 `kv_exact=1`、`kv_eff_dtype` 与 `overridden_by`）。
- **`--ppr-preset throughput` / `PPR_PRESET=throughput`（高吞吐档）**：在 `balanced` 基础上启用 `async_overlap=on`、`slot_sched=on` 与 `pinned_sync=1`。

### 3.1 统一内存平台（Type B UMA，Linux Vulkan）

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 32768 -np 4 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

### 3.2 消费级独显 + 大主存运行中超大 MoE（Type C，Linux HIP / CUDA）

```bash
BIN=./build/hip/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/large-moe-q4_k_m-00001-of-00003.gguf \
  -ngl 99 -fit off -fa on \
  -c 131072 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- 分片 GGUF 只需传入首分片路径（如 `-00001-of-00003.gguf`），引擎自动打开全部关联分片。
- 当 `-c 131072` 精确 KV 超出显存预算时，`--ppr-preset balanced` 会自动两阶段退让投机并切入 `L3 M3-2 (q3_ppr)`，将 GPU KV 压至数百 MiB 以保住专家槽位；如需开启活跃冷 KV 磁盘换页，须**同时设置**目录、磁盘配额与正数冷页 RAM 配额，例如：`PPR_KV_DISK_DIR=/path/to/spill PPR_KV_DISK_BUDGET=4G PPR_KV_RAM_BUDGET=512M`（演示数值，请按可用内存与模型调整；仅设目录和磁盘配额只开启 Prompt Cache 磁盘缓存，不会启用 M3-2 活跃冷页换页）。
- 如需整体严格精确档（同时关闭 Cold-CPU、KV 量化与稀疏），请使用 `--ppr-preset exact`（`llama-cli` 用 `PPR_PRESET=exact`）并核对 `[ppr-numeric]`；单设 `PPR_HETERO_COLD_CPU=off` 仅关闭冷专家 CPU 协作，不会自动关闭 KV 自动量化或稀疏候选。

### 3.3 多卡按层切分（Linux CUDA / HIP）

```bash
BIN=./build/cuda/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -sm layer -c 32768 -np 2 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

### 3.4 macOS Apple Silicon（Metal Type B UMA）

```bash
BIN=./build/macos-metal/ondemand/cmake/bin
DYLD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model.gguf \
  -ngl 99 -fit off -fa on \
  -c 65536 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- Apple Silicon Metal 自动归类为 **Type B（`strong_uma_gpu`）**，默认采用 `512 MiB` `macos_windowserver_uma` 头寸（回收 `+1 GiB`）、Metal `max_slots_per_class=1023`（维持 `ne[2] <= 1024` `simdgroup_mm` GEMM Prefill）、`60%` 强 UMA 保底、共享内存直拷零拷贝（`PPR_METAL_DIRECT_SHARED=1`）与低内存分页弹性 KV 尾段借用；
- 推荐搭配 `ppr-pack-aos` 离线 4 KiB AoS 侧车与长上下文 `-ctk q4_0 -ctv q4_0`；`PPR_DIRECT_IO=auto` 在 macOS 默认走 APFS 缓冲读获更高 Decode 吞吐，需严格抑制页缓存/`pageouts` 时显式设 `PPR_DIRECT_IO=on` 启 4 KiB 对齐 `F_NOCACHE` 直读（实测 `pageouts` 降 `-95.7%`）；紧内存长文/重 Decode 可选用 `PPR_GGML_EXT="metal:top_k_rows"` 构建。

### 3.4b 外挂轻量 EAGLE-3 头自动投机（`--spec-auto`）

```bash
BIN=./build/hip/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/target-moe.gguf \
  -md /path/to/eagle3-head.gguf \
  -ngl 99 -ngld 99 -fit off -fa on \
  -c 32768 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- `--ppr-preset balanced`（默认 `--spec-auto auto`）自动探测 `eagle3` 头元数据并串联 `ngram-mod,draft-eagle3`（显式 `-md` 优先外挂头，而 `-hf`/`--models-dir` 自动发现的 sidecar 在目标自带 NextN 时优先让位内置 MTP；`--models-dir` 多 sidecar 按 `mtp- > dspark- > dflash- > eagle3-` 排序）；不兼容目标模型时 `auto` 自动跳过并顺延至内置 `draft-mtp` 或 `ngram-mod`（显式 `--spec-auto on` 严格 fail-closed 报错退出）；预算不足时按三阶退让（外挂 Draft → 轻量内置 `draft-mtp` → 0-VRAM `ngram-mod` → 退让全部投机切入分级 KV）。
- 仅在传入与目标模型架构/隐藏维/词表匹配的 EAGLE-3 权重时启用；`-ngld 0` 可将 EAGLE-3 主体放在 CPU（共享目标 `output.weight` 的 GPU-0 logits 缓冲已纳入次级显存预留）。

### 3.5 Android 移动端（Adreno Vulkan / ARM64 CPU）

```bash
# Adreno Vulkan（使用 PPR_GGML_EXT="vulkan:adreno_q4k" 构建，无需手传 -fa on）
LD_LIBRARY_PATH=./bin PPR_EXPERTS=1 PPR_AUTO_OPT=on \
./bin/llama-server \
  -m /path/to/moe-q4_k_m.gguf \
  -ngl 99 -fit off -t 4 -c 16384 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080

# 纯 ARM64 CPU 精确回退（同二进制直接传 -ngl 0）
LD_LIBRARY_PATH=./bin PPR_EXPERTS=1 PPR_AUTO_OPT=on \
./bin/llama-server \
  -m /path/to/moe-q4_k_m.gguf \
  -ngl 0 -fit off -t 4 -c 4096 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- Adreno Vulkan 自动启用 `safe_ubatch = 8` 与 `-fa auto` F16 FlashAttention 护栏，并将 `auto` 分级 KV 摘要设为 `f16`；使用可选 `PPR_GGML_EXT="vulkan:adreno_q4k"`（`v0.6.7` 升级至 `ABI 2`）可统一修复 `Q4_K`/`Q6_K`/`Q8_0`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS` 及 `Q8_0` FA 的 `unpack8` 精度问题；默认 `core-0diff` 构建启动时会按最终设备放置扫描全模型张量（含非专家 Attention/Output/Embedding 与 MoE 专家权重），对落于 Adreno Vulkan 的未修补量化类型显式告警并建议启用 `vulkan:adreno_q4k` 或改用 `-ngl 0` ARM64 CPU（`-ngl 0` 零误报）。
- **Android 动态库部署提醒**：请将同一次构建产出的整个 `build/android-*/ondemand/cmake/bin/lib*.so` 一并推送至设备 `./bin/` 目录（`llama-server` 至少需要 `libllama.so`、`libggml*.so`、`libllama-server-impl.so`、`libllama-common.so`、`libmtmd.so`；`llama-cli` 另需 `libllama-cli-impl.so`），先运行 `LD_LIBRARY_PATH=./bin ./bin/llama-server --help` 确认链接完整后再加载模型。

### 3.6 OpenAI 兼容接口调用验证

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "用三句话解释稀疏 MoE 的按需专家分页。"}],
    "max_tokens": 128,
    "temperature": 0.0
  }'
```

---

## 4. `llama-cli` 单次推理示例

> 注意：`llama-cli` 不直接解析 `--ppr-preset` 命令行参数，请改用环境变量 `PPR_PRESET=balanced`（或 `exact` / `throughput`）。

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on PPR_PRESET=balanced \
"$BIN/llama-cli" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 32768 \
  -p "请简要介绍稀疏混合专家模型的推理特点：" \
  -n 128 --no-display-prompt --single-turn
```

---

## 5. 常用开关、配置文件键与环境变量速查

> **参数入口区分**：
> - **`llama-server` 专用命令行参数**：`--ppr-preset`、`--config`、`--config-dir`、`--spec-auto`、`--spec-concurrency-gate`、`--mixed-batch-prefill-cap`、`--slot-sched-expert-aware`、`--pinned-sync`、`--kv-unified-per-slot`；
> - **`llama-cli` 与 `llama-server` 通用环境变量**：下表全部 `PPR_*` 环境变量（含 `PPR_PRESET`、`PPR_KV_OFFLOAD_MODE`、`PPR_KV_ELASTIC_BORROW`）；
> - **配置文件键（`--config` / `--config-dir`）**：如 `kv-offload-mode`、`kv-elastic-borrow` 仅用于配置文件，**不能**直接作为 `llama-server` / `llama-cli` 的命令行参数传入。

| 环境变量 / 入口 | 配置文件键（`--config`） | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `PPR_EXPERTS` | — | `0 \| 1` | `0` | 在 `llama-cli` / `llama-server` 中开启 PPR 按需专家引擎 |
| `PPR_PRESET`（`llama-server` 可用 `--ppr-preset`） | `ppr-preset` | `exact \| balanced \| throughput` | 未激活 | 一键场景预设（`llama-cli` 用环境变量 `PPR_PRESET`，`llama-server` 可用 `--ppr-preset`） |
| `PPR_AUTO_OPT` | `auto-opt` | `on \| off` | `on` | 统一配置层默认 `on`，按探测到的硬件内存域（Type A/B/C/CPU）自动应用推荐异构策略；设 `off` 便于手调对照 |
| `PPR_DESKTOP_VRAM_GUARD` / `PPR_DESKTOP_VRAM_MAX_PCT` | `desktop-vram-guard` / `desktop-vram-max-pct` | `auto\|on\|off` / `0\|off\|auto\|none \| 50.0..99.5` | `auto` / 未设 | 桌面合成器显存安全护栏（Linux 独显主卡默认 `1536 MiB`，macOS UMA 默认 `512 MiB`，多卡仅主卡扣减）与可选百分比红线（`0/off/auto/none` 可在高优先级层显式关闭低层百分比覆盖，贯穿 pre-KV、post-KV、B1 与槽池） |
| `PPR_KV_OFFLOAD_MODE` | `kv-offload-mode` | `tier_a \| b1_hybrid \| b2_paged \| auto` | `tier_a`（`balanced` 下 `auto`） | 分级 KV 卸载模式；`auto` 依预算自动选择 `L0` / `auto q8_0` / `L2 M3-1` / `L3–L4 M3-2` / `B1`（`q4_0`/`q3_ppr`/`q2_ppr` 要求 K/V 行宽 32 对齐，`q3_k` 要求 256 对齐） |
| `PPR_KV_ELASTIC_BORROW` | `kv-elastic-borrow` | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | 弹性 `-c` KV 尾段原地借用（支持独显分页 MoE 与低内存分页 Type B UMA） |
| `PPR_KV_STREAMING` / `PPR_KV_STREAMING_GRANULARITY` / `PPR_KV_STREAMING_CS_TOKENS` / `PPR_KV_STREAMING_CS_RATIO` / `PPR_STREAM_KV_PROFILE` | `kv-streaming` / `kv-streaming-granularity` / `kv-streaming-cs-tokens` / `kv-streaming-cs-ratio` / `stream-kv-profile` | `0\|1\|auto\|off\|on` / `low\|medium\|high` / 非负整数（`0` 按比例/默认） / `(0.0, 1.0]` / `0\|1` | `0` / `low`（`G=4`） / `32768` / 未设 / `0` | 原生块稀疏 QSA `Streaming KV`（适用 `Qwen4` 独显单序列及 `-np > 1 --kv-unified` 多槽，UMA 与非统一多流自动旁路；与 `B2/M3`/`Elastic` 互斥；低优先级环境变量不会覆盖高优先级显式 `--kv-offload-mode`） |
| `PPR_KV_DISK_DIR` / `PPR_KV_DISK_BUDGET` / `PPR_KV_RAM_BUDGET` | `kv-disk-dir` / `kv-disk-budget` / `kv-ram-budget` | 路径 / `>= 16M` / 正字节值（如 `512M`） | 空 / `4G` / 未设 | 启用 `KvSpillArena` 磁盘换页；M3-2 活跃冷页换页须**同时设置**非空目录、正数 `PPR_KV_RAM_BUDGET` 与 `>= 16M` 磁盘预算（同步支持 `prompt_cache` `data_spec` `"PSPC"` 落盘） |
| `PPR_KV_SPILL_DIRECT_IO` | `kv-spill-direct-io` | `off \| on \| auto`（兼容 `0 \| 1`） | `off` | 可选 4 KiB 对齐 `O_DIRECT` + `FS_NOCOW_FL` 冷 KV 换页（贯通 Prompt Cache 与 M3-2 B3 Arena；不支持时自动回退缓冲 I/O） |
| `PPR_KV_B3_WARM_DTYPE` / `PPR_KV_PINNED_SCRATCH` | `kv-b3-warm-dtype` / — | `auto\|f16\|q8_0\|quant_ext` / `1\|0` | `auto` / `1`（独显） | M3-2 GPU Warm Cache 存储精度（编入 `{hip,cuda,vulkan}:kv_quant_warm` 时 `auto` 优选 `quant_ext` `-78.1%` VRAM + 融合 Gather；`q8_0` 0-diff 省 `-46.9%` VRAM；Stage 2A 并发共享 Exact-LRU 支持 Prefill 末尾预热）与独显 `<= 16 MiB` 锁页暂存开关 |
| `PPR_AOS_CACHE` / `PPR_AOS_VERIFY` | `aos-cache` / `aos-verify` | `auto \| off \| <path>` / `auto \| full` | `auto` / `auto` | 离线 4 KiB 对齐 AoS 只读侧车（`PPRAOS01 v2`）；`auto` 自动探测同路径 `.ppr-aos` 并校验头/分片纳秒身份/目录尾部 SHA-256 与运行期逐角色 64-bit XXH64，任意损坏或源 GGUF 篡改透明回退源 GGUF；纯 CPU `-ngl 0` 自动跳过 |
| `PPR_SPEC_AUTO` | `spec-auto`（`llama-server` CLI：`--spec-auto`） | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | 自动投机选型/串联（`ngram-mod` / `draft-mtp` / 兼容 EAGLE-3 头时的 `draft-eagle3` / `draft-simple`）：显式 `-md` 优先外挂 Draft、隐式自动发现让位内置 MTP，含前后置兼容性门禁、元数据驱动显存估算、多并发 `n_batch` 限额、`seq_rm/cp/shift` 同步与三阶 KV 退让 |
| `PPR_SPEC_CONCURRENCY_GATE` / `PPR_MIXED_PREFILL_CAP` | `spec-concurrency-gate` / `mixed-batch-prefill-cap`（`llama-server` CLI 同名 `--*`） | `auto\|on\|off` / `auto\|off\|<正整数>` | `auto`（`exact` 设 `off`） | 稀疏 MoE 并发自适应投机门控（`S=1` 全速、`S=2` 限幅 `<= 2`、`S>=3` 跳过 Draft 并延迟追赶 `draft-mtp`）与混合批次解码优先预填充封顶（压降解码 `ITL MAX` `-69.8% ~ -73.7%`） |
| `PPR_SPEC_ADAPTIVE_D` / `PPR_SPEC_SLEEP_MODE` | `spec-adaptive-d` / —（`SLEEP_MODE` 仅环境变量） | `auto \| on \| off` | `auto` | MoE 分页自适应投机步长 `D` 与逐 slot `D=0` 休眠/唤醒控制 |
| `PPR_HETERO_VRAM_POLICY` | `hetero-vram-policy` | `auto \| lru \| freq`（别名 `2q`） | `auto`（`auto-opt off` 时 `lru`） | VRAM 专家槽替换策略（`auto`：`>= 20%` 驻留走 $O(1)$ S3-FIFO `freq` + 分层 Prefill→Decode 频次归一化，`< 20%` 走 `lru`） |
| `PPR_HETERO_COLD_CPU` | `hetero-cold-cpu` | `auto \| on \| off` | `auto`（`auto-opt off` 时 `off`） | Type C 独显小批量 3-Role `SILU` 冷专家 CPU 协作（设 `off` 仅关 Cold-CPU 协作；整体无损精确请用 `--ppr-preset exact` 并核对 `[ppr-numeric]`） |
| `PPR_HS_WARMER` / `PPR_PINNED_HS_CAP_MIB` | —（仅环境变量） | `auto\|on\|off\|sync` / `auto\|0\|<MiB>` | `auto`（`auto-opt off` 时关） | 后台顺序 Host HS 预热器与 HIP/CUDA 锁页直连 DMA 上限 |
| `PPR_HOTSPOT_PROFILE` | —（仅环境变量） | 文件路径 | 空（关闭） | 可选 `PPRHOT01` 热点专家 ID 持久化热启（仅存 ID/权重分布，无明文与权重） |
| `PPR_ASYNC_OVERLAP` / `PPR_ASYNC_H2D` | `async-overlap` / `async-h2d` | `auto \| on \| off` | `auto` | Level-B 零预测异步重叠（仅编译 `ggml-ext` 生效；全后端 `auto` 在 Upload-Bound `level_1` 自动关闭双分支，**仅在 Disk-Bound `level_2b` 自动启用**） |
| `PPR_HIP_PINNED_SYNC` / `PPR_CUDA_PINNED_SYNC` | `pinned-sync`（`llama-server` 可用 `--pinned-sync`） | `0 \| 1` | `0`（`throughput` 下 `1`） | 可选 `ABI 3` 单核页锁定同步（减少同步等待开销） |
| `PPR_SLOT_SCHED_EXPERT_AWARE` | `slot-sched-expert-aware`（`llama-server` 可用 `--slot-sched-expert-aware`） | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | `llama-server` 多并发专家感知三级公平微批调度 |
| `PPR_METAL_DIRECT_SHARED` | — | `1 \| 0` | `1`（Metal 自动探测） | Apple Silicon Metal 共享缓冲直读与直接拷贝开关 |
| `PPR_ADRENO_MAX_UBATCH` | — | `0` 或正整数 | `8`（Adreno Vulkan） | Adreno Vulkan 安全微批上限护栏（锁定在 `mul_mat_vec` `[1, 8]` 安全域） |
| `PPR_IO_ENGINE` / `PPR_DIRECT_IO` | `io-engine` / `direct-io` | `auto\|io_uring\|pread` / `auto\|on\|off` | `auto` | 存储异步 I/O 引擎与超主存 `O_DIRECT` / `F_NOCACHE` 自动门控 |

---

## 6. 不同模型架构 / 量化格式 / 设备拓扑的已验证优化适配指南

下表严格基于已完成端到端实测的组合，说明各类模型与硬件对应的最佳配置与护栏：

### 6.1 按模型架构

| 模型架构类型 | 已验证代表结构 | 推荐启用优化 | 自动旁路 / 边界说明 |
|---|---|---|---|
| **纯 GQA 稀疏 MoE（3-Role）** | `qwen3moe`（30B / 235B）、`glm4moe`（68 GiB）、`qwen2moe`、`olmoe`、`deepseek2` | `--ppr-preset balanced` + `PPR_AUTO_OPT=on`；中长上下文启用弹性 KV 或 `auto` 分级 KV（重分页独显自动选 `L3 M3-2`，推荐 `{hip,cuda}:kv_quant_warm`）；内置 NextN 模型自动串联 `ngram-mod,draft-mtp` 并支持两阶段退让；无内置 NextN 传入兼容 `-md <eagle3.gguf>` 自动串联 `ngram-mod,draft-eagle3`；超主存 Disk-Bound 叠加 `ppr-pack-aos`（IOPS 降 `3×`）+ `PPR_DIRECT_IO=auto` + `async_h2d` + Cold-CPU。 | 不适用 `Streaming KV`（仅限 QSA，自动安全旁路）。 |
| **原生块稀疏 QSA + 内置 NextN** | `qwen4`（35B-A3B `IQ4_XS` / `Q4_K_M` / `Q2_K_XL`） | **独显 64K–512K 超长上下文首选 `PPR_KV_STREAMING=1`**（默认 `G=4`、`CS=32K`、内置 `NOW/AHEAD` 流水线、支持 `draft-mtp`、`-np > 1 --kv-unified` 多槽并发与原生快照），ROCm 独显叠加 `hip:fattn_kv_rows,hip:rdna3_mmvq`（含 WMMA `MMA_F16` Prefill）；短/中上下文或 UMA 直接用原生 `L0` + `ngram-mod,draft-mtp`（或 `-ctk q4_0 -ctv q4_0` + 弹性 KV）。 | `Streaming KV` 适用独显单序列及 `-np > 1 --kv-unified` 统一多槽（UMA 与非统一多流自动旁路），与 `B2/M3`/`Elastic` 互斥；Vulkan 后端量化/BF16 自动回退安全原生合并写入。 |
| **混合线性注意力 / SSM + MoE** | Gated DeltaNet（80B）、Mamba-2 Hybrid（30B） | 注意力层少、KV 轻，中短上下文直走 `L0 F16`；64K+ 磁盘换页自动启用 `Stage 2A`（并发跨层共享 Exact-LRU Host F16 Warm 池 + Prefill 末尾预热，0 VRAM）；完整支持 `-np > 1` 多并发 B2/M3 与 Hybrid Checkpoints 原生快照。 | 12/48 浅注意力层弹性 KV `auto` 的 `10%` 相对门槛会自动拦截防小容量退化；2-Role 布局自动关闭 Cold-CPU；非 QSA 自动旁路 `Streaming KV`。 |
| **2-Role 融合/无门控 & 循环层 MoE** | `gpt-oss`（`MXFP4`）、`nemotron_h_moe`、`inkling2_loop`、`gemma4` | 仅分配 2 份权重缓冲，`paged_floor` 受 `<= 4 GiB/role` 总上限 `6 GiB` 钳位不浪费显存；循环物理层共享 VRAM 槽 + 独立 `slot_map` 且全批大小 `0/0` 零图重分配；`Inkling-2` 在 Vulkan 推荐 `vulkan:inkling2_fusion`（`VEC4`/`MAX_T=8`），在 HIP 非统一多槽推荐 `hip:fattn_bias_scan_mask`；放行常驻 `.bias` 与 F32 `.scale`。 | 自动关闭 Cold-CPU（仅限标准 3-Role `SILU`）；`MXFP4` 跳过 B2/M3 冷 KV 池。 |
| **稠密模型（Dense / `-md` Draft）** | 稠密模型与外挂 `-md` Draft 模型 | MoE 分页自动 `level_0_bypass` 零开销旁路；可独立使用分级 KV（`L0/L2/L3/L4` + Warm Cache + `KvSpillArena`）或作为 `-md` Draft 加载。 | 不分配专家槽池与异步 H2D 队列。 |

### 6.2 按权重与 KV 量化格式

- **`Q4_K_M` / `Q5_K` / `Q6_K`**：AMD RDNA3（`gfx1100`/`gfx1151`）HIP 推荐编入 **`hip:rdna3_mmvq`**（放开 `B=2..8` 并修复 `gfx1100` `q4_K`/`q5_K` 偶数行 VGPR 竞争）；Android Adreno Vulkan 须编入 **`vulkan:adreno_q4k`（`ABI 2`）** 并保持 `safe_ubatch <= 8`（或使用 `-ngl 0` ARM64 CPU）；混量化模型由 `rebalance_bank_class_slots_for_ubatch()` 自动跨类调平槽数避免 `safe_ubatch` 断崖。
- **`Q4_0` / `IQ4_NL` / `IQ4_XS` / `Q2_K_XL` / `Q8_0`**：桌面 Linux 与 macOS Metal 原生精确运行；Android Adreno Vulkan 默认 `core-0diff` 仅可直跑 `Q4_0`/`IQ4_NL`，其余须用 `vulkan:adreno_q4k`（`ABI 2`）或 `-ngl 0` ARM64 CPU。
- **`MXFP4` / `NVFP4` / `F8_E4M3`**：`MXFP4` 全平台 100% 逐字节一致并跳过 B2/M3 冷 KV 池；`NVFP4` / `F8_E4M3` 支持分页 per-expert `.scale`/`.input_scale`，但 **Apple Metal 分页 `F8_E4M3` 自动 fail-closed**（常驻可运行）。
- **KV 格式（`F16` / `Q8_0` / `Q4_0` / `Q3_K` / `q3_ppr` / `q2_ppr`）**：`Q8_0`（显式或经真实 `ggml_backend_dev_supports_op` 探测的有限 `auto q8_0`，Adreno Vulkan 默认黑名单禁止 `auto q8_0`）将 KV 显存减半并保持完整注意力；`Q4_0`/`q3_ppr`/`q2_ppr` 均强检每层 K/V 行宽 **32 对齐**，`Q3_K` 要求 **256 对齐**；ROCm RDNA3 跑 `Q4_0` QSA 推荐 `hip:fattn_kv_rows`（CDNA `MFMA` 具备防 `NO_DEVICE_CODE` 守卫）；Vulkan 后端 Streaming KV 跑量化/BF16 KV 自动回退安全合并直写。

### 6.3 按设备拓扑与后端

- **Type A（全常驻/高覆盖独显）**：全常驻原生直通 `level_0_bypass`；少量分页（`80%–99%`）保留完整 Host HS 池防止回落 NVMe。
- **Type B 强 UMA（128 GiB）**：禁冗余 Host HS / Cold-CPU / Streaming KV / 异步拷贝队列，强 UMA `paged_floor` 提升至 `60%`（按可拆分 bank 上限钳位，全常驻仍走 `level_0_bypass`）。**Vulkan 为稳态吞吐首选**；**ROCm HIP**（小 BIOS carveout 自动按 live 内存/GTT 核算）适合 5.2× 更低冷启动或配合 `hip:kv_quant_warm` / `hip:rdna3_mmvq`。
- **Type B 紧内存桌面 UMA（Apple Silicon Metal）**：默认 `core-0diff` 自动启用 `512 MiB` UMA 头寸、Metal `ne02 <= 1024` GEMM 子类拆分、`60%` 强 UMA 保底、`PPR_METAL_DIRECT_SHARED=1` 与低内存分页弹性 KV 尾段借用，推荐搭配 `ppr-pack-aos` 4 KiB AoS 与 `-ctk q4_0 -ctv q4_0`（抑页缓存时设 `PPR_DIRECT_IO=on` 启 4 KiB `F_NOCACHE`）；紧内存超长文/重 Decode 可选用 `metal:top_k_rows`。
- **Type B 移动端紧内存 UMA（Android Adreno）**：自动启用 `safe_ubatch=8`、`-fa auto` F16 FA 防护、`summary=f16` 与 `paged_floor=25%`；按权重类型选择 `vulkan:adreno_q4k`、`core-0diff`（`Q4_0`/`IQ4_NL`）或 `-ngl 0` ARM64 CPU。
- **Type C 独显（Upload-Bound vs Disk-Bound）**：Upload-Bound 自动提升 `paged_floor` 最高至 `60%` 且 **`level_1` 自动关闭异步 H2D 双分支**消除同步税；Disk-Bound 自动开启 `level_2b` 异步 H2D、`PPR_DIRECT_IO=auto`、离线 `PPRAOS01 v2` 侧车（IOPS 降 `3×`）、Cold-CPU 与 `AUTO L3 M3-2`（配 `kv_quant_warm` 自动解锁 `AUTO W=32`），并将 `paged_floor` 自动守在 `25%` 防越过 Host HS 悬崖。
- **多卡独显（`-sm layer`）**：仅主卡 `d == 0` 扣桌面 `eff_headroom`、副卡禁用近似单卡 `sysfs` 回退；CUDA 推荐 `common:sched,cuda:async_h2d`（`ABI 3`）+ 可选 `cuda:kv_quant_warm`。
- **纯 CPU（`-ngl 0`）**：`core-0diff` 零 GPU 依赖，精确对照加 `--no-repack`，自动旁路 Streaming KV 与未使用 `.ppr-aos` 校验。

---

## 7. 运行边界与常见问题

1. **多并发与换模型**：单模型支持 `-np 1..10` 并发，共享 VRAM CS、Host HS 与非专家权重缓存；单路中途取消仅隔离清理该流。切换不同模型请优雅停止服务进程后冷重载。
2. **明确不支持的组合**：
   - `-sm tensor` / `-sm row` 张量并行（多卡请统一使用 `-sm layer`）；
   - 自定义 `-ot` tensor override 或 `--override-kv`（显式 fail-closed）；
   - 弹性 KV 暂不支持 `-fa off`（转置 V）或非统一多流 KV（自动 fail-closed 旁路）；
   - Metal 分页模式下的 `F8_E4M3`（自动 fail-closed）；
   - 上游 `b13362` EAGLE-3 边界：`-fit on` 无分配拟合跳过共享权重 EAGLE-3（由 PPR `plan_kv_auto` 承担显存预留）；多卡 `-sm layer` 拆分外挂头为保守估算（注：`v0.6.17` 已补齐 `prompt_cache` `data_spec` 内存与 Tier-3 `"PSPC"` 持久化）。
3. **容器 / cgroup 限制**：在 Linux 容器内运行时，引擎自动读取 `cgroup v2` 的 `memory.max` / `memory.current`，配合 `PPR_DIRECT_IO=auto` 与 `PPR_AUTO_OPT=on` 防止触发容器 OOM。
