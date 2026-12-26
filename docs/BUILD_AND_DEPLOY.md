# 编译与部署说明

本文档说明如何从源码构建 PPR-MoE（`v0.7.8`），并部署运行 `llama-server` 与 `llama-cli`。  
当前引擎固定上游基线为 `llama.cpp b13362`（见 [scripts/llama-pin.env](../scripts/llama-pin.env)），核心适配补丁与 `PPR_GGML_EXT=none` 纯主线严格维持 **`0 ggml/` diff**（全部 14 份 `PPR_GGML_EXT` 扩展严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫，其中 3 份后端算子调优扩展支持 ABI 2 每实例冻结切换），统一构建单一共享 `libppr-core.{so,dylib}`，全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 1. 环境前提

| 目标平台与后端 | 最低依赖 | 说明 |
|---|---|---|
| **Linux 通用前提** | `cmake >= 3.20`、`ninja`、`git`、支持 C++17/C++20 的编译器；推荐内核支持 `io_uring`（缺省自动降级 `pread`）；内置便携 SHA-256 | 构建脚本自动拉取固定上游提交，校验补丁哈希与 `0 ggml/`（纯主线）/`0 ggml/include/ggml.h`（扩展）门禁 |
| **Linux Vulkan** | Vulkan Loader + `glslc` + `SPIRV-Headers` | 推荐用于大内存统一内存平台（UMA）与桌面 GPU；可通过 `Vulkan_GLSLC_EXECUTABLE` / `SPIRV_Headers_DIR` 指定工具链 |
| **Linux AMD ROCm HIP** | ROCm（默认 `/opt/rocm`，可用 `ROCM_PATH` 覆盖；Ubuntu 系统包 ROCm 建议取消 `ROCM_PATH`） | 通过第 4 参数传入目标架构 `AMDGPU_TARGETS`（如独显 `gfx1100`、强 UMA `gfx1151` 等） |
| **Linux NVIDIA CUDA** | CUDA Toolkit（支持 CUDA 12/13） | 通过第 4 参数传入目标算力 `CUDA_ARCHITECTURES`（如 `75`、`80`、`86`、`89`） |
| **Linux 纯 CPU** | x86_64 Linux（推荐 AVX2 / AVX-512） | 零 GPU 依赖，同配置关闭权重重排（`--no-repack`）下与原生 `llama.cpp` 原始 logits 逐位一致 |
| **macOS Apple Silicon（Metal / CPU）** | macOS `arm64` + Xcode Command Line Tools + `cmake >= 3.20`（可选 `ninja`，零 Homebrew 依赖） | 内嵌 Metal 着色器库（`GGML_METAL_EMBED_LIBRARY=ON`）与内置便携 SHA-256，内置 `apple_silicon_uma` 比例化三档安全余量（默认 `medium`，偏移 `(-128M, -256M, -256M)`，配合 Metal `recommendedMaxWorkingSetSize` 围栏；16 GiB 机型 `gui_delta` 为 `512 MiB`）、Metal `ne02 <= 1024` GEMM 子类拆分、动态 `paged_floor [55%, 65%]` 与共享内存直拷 |
| **Android `arm64-v8a`（CPU / Vulkan）** | Android NDK（`ANDROID_NDK_HOME`）；Vulkan 模式另需宿主提供 `vulkan/vulkan.hpp`（`VULKAN_HPP_INCLUDE_DIR` 或系统 `vulkan-headers`） | 零外部库依赖；采用 `BUILD_SHARED_LIBS=ON`，部署时须将同一次构建输出的全部 `bin/lib*.so`（除 `libppr-core.so`、`libllama.so` 与 `libggml*.so` 外，`llama-server` 另依赖 `libllama-server-impl.so`、`libllama-common.so`、`libmtmd.so`，`llama-cli` 另依赖 `libllama-cli-impl.so`）一并推送并设置 `LD_LIBRARY_PATH` |

---

## 2. 一键构建

构建产物默认输出至 `build/` 目录（已被 `.gitignore` 忽略）。全部 6 个脚本均默认启用 `PPR_BUILD_CLI_SERVER=1`（同时构建已接入 `PPR_EXPERTS=1` 的 `llama-cli` 与 `llama-server`，如需跳过可显式传 `PPR_BUILD_CLI_SERVER=0`）。在 `ondemand` 模式下**未设置 `PPR_GGML_EXT`（或设 `default`）时，5 个已核准 GPU 目标会自动展开版本化默认表 `v1.0`，无需手动拼写默认扩展列表**；3 个 CPU 目标默认保持 `none`（严格 `0 ggml/` diff）：

```bash
# 1) Linux Vulkan（自动展开 v1.0 默认表：5 项 Vulkan/通用扩展）
./scripts/build-linux-vulkan ondemand build/vulkan

# 2) Linux AMD ROCm HIP（示例 gfx1100；自动展开 v1.0 默认表：6 项 HIP/通用扩展）
./scripts/build-linux-hip ondemand build/hip https://github.com/ggml-org/llama.cpp.git gfx1100

# 3) Linux NVIDIA CUDA（示例 SM 75，请按实际算力替换如 80/86/89；自动展开 v1.0 默认表：3 项 CUDA/通用扩展）
./scripts/build-linux-cuda ondemand build/cuda https://github.com/ggml-org/llama.cpp.git 75

# 4) Linux 纯 CPU（默认 none，严格 0 ggml/ diff）
./scripts/build-linux-cpu ondemand build/cpu

# 5) macOS Apple Silicon（Metal 自动展开 v1.0 默认表 metal:top_k_rows；CPU 默认 none）
./scripts/build-macos ondemand metal build/macos-metal
./scripts/build-macos ondemand cpu build/macos-cpu

# 6) Android arm64-v8a（Vulkan 自动展开 v1.0 默认表 common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm；CPU 默认 none）
./scripts/build-android ondemand vulkan build/android-vulkan
./scripts/build-android ondemand cpu build/android-cpu

# 7) 如需在任一 GPU 目标上构建严格 0 ggml/ diff 纯主线（如对照基准或 macOS 纯 Prefill 优先），显式传 PPR_GGML_EXT=none
PPR_GGML_EXT=none ./scripts/build-macos ondemand metal build/macos-metal-0diff
PPR_GGML_EXT=none ./scripts/build-linux-vulkan ondemand build/vulkan-0diff
```

### 编译期扩展选择器 `PPR_GGML_EXT`（默认表 `v1.0`）
六个跨平台构建入口统一经 [scripts/ggml-ext.sh](../scripts/ggml-ext.sh) 解析 `PPR_GGML_EXT`（仅编译期生效，运行期修改环境变量不影响已编译二进制身份），每次构建均校验缓存一致性并输出 `build-manifest.json`：
- **未设置或 `PPR_GGML_EXT=default`（`ondemand` 模式）**：按目标平台展开版本化默认表 `v1.0`（`reference` 树不展开扩展）：
  - `linux-cpu` / `android-cpu` / `macos-cpu` → **`none`**（严格 `0 ggml/` diff）；
  - `linux-hip` → **`common:sched,hip:async_h2d,hip:kv_quant_warm,hip:fattn_kv_rows,hip:fattn_bias_scan_mask,hip:rdna3_mmvq`**；
  - `linux-vulkan` → **`common:sched,vulkan:async_h2d,vulkan:inkling2_fusion,vulkan:kv_quant_warm,vulkan:mmid_small_batch`**；
  - `android-vulkan` → **`common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm`**；
  - `macos-metal` → **`metal:top_k_rows`**；
  - `linux-cuda` → **`common:sched,cuda:async_h2d,cuda:kv_quant_warm`**。
- **`PPR_GGML_EXT=none` 或 `off`**（显式空串 `""` 兼容旧行为并提示改用 `none`）：关闭全部扩展与开关，严格维持 **`0 ggml/` diff**；
- **`PPR_GGML_EXT=base,fix` / `base,fix,tuning` / 显式标识列表**：按分类或显式列表替换默认表（注意显式列表会完整替代默认表，禁止混写模式/分类/标识；含 `fix+tuning` 混合项的 `hip:rdna3_mmvq` 拒收纯 `base,fix` 部分分类请求以防静默丢修复或夹带调优）；以下全部 **14 份**扩展均严守 **`0 ggml/include/ggml.h` diff** 并配编译期 ABI `#error` 守卫：

| 扩展令牌 | 补丁路径 | 用途 |
|---|---|---|
| `common:sched` | `engine/ggml-ext/common/sched-hooks.patch` | 通用调度钩子，配合异步 H2D 自动跳过空热/冷分支 |
| `hip:async_h2d` | `engine/ggml-ext/backends/hip/sched-async-h2d.patch` | ROCm HIP 确定性零预测异步 H2D 重叠与可选单核页锁定同步（`ABI 3`：`Q2` 与 `Q3` 小专家自动单流 H2D，`Q3` 大专家或 `cold_cpu` 启用双分支） |
| `hip:kv_quant_warm` | `engine/ggml-ext/backends/hip/kv-quant-warm.patch` | ROCm HIP 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 4-输入融合 `Warm+Hot -> F16` Gather（`ABI 2`） |
| `hip:fattn_kv_rows` | `engine/ggml-ext/backends/hip/fattn-kv-rows.patch` | ROCm HIP 开放 `FlashAttention over kv_rows`（`ABI 1`，含 AMD WMMA `MMA_F16` Prefill 与 RDNA3 量化优先 `fattn-tile` + CDNA `MFMA` 守卫） |
| `hip:fattn_bias_scan_mask` | `engine/ggml-ext/backends/hip/fattn-bias-scan-mask.patch` | ROCm HIP 在多槽非统一 KV（`-np > 1`, `kv_unified=false`）下为 `bias_indexed` 注意力启用 `KV_max` 早退（`ABI 1`） |
| `hip:rdna3_mmvq` | `engine/ggml-ext/backends/hip/rdna3-mmvq.patch` | ROCm RDNA3/3.5（`gfx1100`/`gfx1151`）多 token `MUL_MAT_ID` `B=2..8` 提速与 `q4_K`/`q5_K` 偶数行 VGPR 竞争修复（**`ABI 2`**：`fix` 永驻不可关闭，支持每实例经 `[pass.backend.kernel_tuning]` 切换 `standard` / `tuned` 2 项发射表） |
| `cuda:async_h2d` | `engine/ggml-ext/backends/cuda/sched-async-h2d.patch` | CUDA 确定性零预测异步 H2D 重叠与可选单核页锁定同步（`ABI 3`：`Q2` 与 `Q3` 小专家自动单流 H2D，`Q3` 大专家或 `cold_cpu` 启用双分支） |
| `cuda:kv_quant_warm` | `engine/ggml-ext/backends/cuda/kv-quant-warm.patch` | CUDA 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 4-输入融合 `Warm+Hot -> F16` Gather（`ABI 2`） |
| `vulkan:async_h2d` | `engine/ggml-ext/backends/vulkan/sched-async-h2d.patch` | 独显 Vulkan 专用传输队列合批异步 H2D（`ABI 2`，UMA 自动静态旁路；`Q2` 与 `Q3` 小专家自动单流 H2D，`Q3` 大专家或 `cold_cpu` 启用双分支） |
| `vulkan:adreno_q4k` | `engine/ggml-ext/backends/vulkan/adreno-q4k.patch` | Adreno Vulkan `ABI 2` 全量化 `unpack8` 统一补丁（含 `Q4_K`/`Q6_K`/`Q8_0`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS`、`Q8_0` FA 与运行期 `min(NUM_COLS, p.ncols)` 闭合 `NUM_COLS=1..8`） |
| `vulkan:inkling2_fusion` | `engine/ggml-ext/backends/vulkan/inkling2-fusion.patch` | Vulkan 移植全部 6 个 `Inkling-2` 融合 GLSL 着色器（**`ABI 2`**：含 `VEC4`/`MAX_T=8` 升级与 `0/0` 重分配保护；引入每实例 `ppr_inkling2_fusion_override` 优先经 `[pass.backend.kernel_tuning]` 控制，未绑定时兼容回退只读环境变量 `GGML_VK_DISABLE_INKLING2_FUSION`） |
| `vulkan:kv_quant_warm` | `engine/ggml-ext/backends/vulkan/kv-quant-warm.patch` | 纯 Vulkan 1.1 量化 Warm Cache（`GGML_TYPE_I8` `-78.1%` VRAM，0 CPU 解码）+ 2/4-输入融合 `Warm+Hot(F16\|F32) -> F16` Gather（`precise` 非 FMA，`ABI 1`） |
| `vulkan:mmid_small_batch` | `engine/ggml-ext/backends/vulkan/mmid-small-batch.patch` | Vulkan 小批量 MoE 合并单次 3D dispatch 与 `B >= 2` `MUL_MAT_ID_MUL` 融合（**`ABI 2`**：零新增着色器经高位标志每实例开关 `vk_mmid_small_batch`） |
| `metal:top_k_rows` | `engine/ggml-ext/backends/metal/top-k-rows.patch` | Apple Silicon Metal `ABI 1` 片上 SRAM 原生 `ggml_internal_top_k_rows` + `kv_rows + fa_vec` 广播 mask / 内存膨胀修复（128K `comp` 较 `PPR_GGML_EXT=none` 省 `178.7 MiB`、`+145` 槽且消除 CPU 回退；已含于 `macos-metal` `v1.0` 默认表，纯 Prefill 优先对照可显式传 `PPR_GGML_EXT=none`） |

### 2.1 运行零模型 CTest 回归测试
构建完成后可直接运行随仓 6 套零模型 C++17 CTest 测试（不依赖模型权重）：
```bash
# 常规 CTest（自动定位与 scripts/llama-pin.env 匹配的构建目录，也可显式传入 cmake 构建目录）
./scripts/run-tests.sh

# 运行 Normal + ASan/UBSan/LSan + TSan 全量 18 组测试
./scripts/run-tests.sh --all-sanitizers
```

> **离线或镜像仓库构建提示**：若本地已有 `llama.cpp` 仓库副本，可传入本地路径作为仓库参数避免重复网络拉取；将 `<mode>` 设为 `reference` 可构建同提交原生参考基线用于对照验证。

构建完成后，可执行文件与全部运行时共享库（`lib*.so` / `lib*.dylib`，含 **`libppr-core*`**、`libllama*`、`libggml*`、`libllama-common*`、`libmtmd*`、`libllama-server-impl*`、`libllama-cli-impl*`）位于 `build/<backend>/ondemand/cmake/bin/`，完整构建指纹与补丁清单位于 `build/<backend>/ondemand/build-manifest.json`：
- `llama-server` / `llama-cli`：OpenAI 兼容 HTTP/SSE 服务与命令行推理入口
- `ppr-inspect`：模型 MoE 结构与专家布局探测工具
- `ppr-typec-probe`：设备后端与分页槽位硬件自检工具
- `ppr-pack-aos`：离线 4 KiB 对齐只读 AoS 侧车打包工具（`PPRAOS01 v2`，用法：`ppr-pack-aos -m <model.gguf> -o <model.gguf.ppr-aos> [--layers 0-7]`）

---

## 3. 部署运行 `llama-server`

`llama-server` 与 `llama-cli` **共享同一 PPR 参数预处理器**，均推荐直接通过命令行参数 `--ppr-preset balanced`（或等效环境变量 `PPR_PRESET=balanced`）一键启用场景预设（7 层配置覆盖顺序严格为 `CLI > --config > --config-dir > rule_load > 环境变量 > --ppr-preset > 默认值`；`PPR_AUTO_OPT` 默认已为 `on`，以下示例中 `-fit off` 用于固定显存规划口径，默认 `-fit on` 同样完整支持）：
- **`--ppr-preset balanced` / `PPR_PRESET=balanced`（日常推荐）**：自动启用分级 KV 联合规划（`kv=auto`）、弹性 KV 尾段借用（`elastic=auto`）、低覆盖 Cold-CPU（`cold_cpu=auto`）、异步重叠（`async_overlap=auto`, `async_h2d=auto`）、自动投机串联与**三阶 KV 自动退让**（`spec_auto=auto`）、自适应投机步长（`spec_adaptive_d=auto`）与多并发专家感知微批调度（`slot_sched=auto`）。
- **`--ppr-preset exact` / `PPR_PRESET=exact`（严格无损精确档）**：锁定无损 `tier_a`、`kv_auto_exact=1`、关闭 `elastic` / `cold_cpu` / `async_h2d` / `spec_auto` / `pinned_sync`，在**同后端、相同有效 KV 类型、微批、线程及 token 轨迹**的已验证配置下保障逐位一致（纯 CPU 对照须同时加 `--no-repack`，并请核对启动日志 `[ppr-numeric]` 中 `kv_exact=1`、`kv_eff_dtype` 与 `overridden_by`）。
- **`--ppr-preset throughput` / `PPR_PRESET=throughput`（高吞吐档）**：在 `balanced` 基础上启用 `async_overlap=on`、`slot_sched=on` 与 `pinned_sync=1`。

### 3.1 统一内存平台（Type B UMA，Linux Vulkan）

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 32768 -np 4 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

### 3.2 消费级独显 + 大主存运行中超大 MoE（Type C，Linux HIP / CUDA）

```bash
BIN=./build/hip/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-server" \
  -m /path/to/large-moe-q4_k_m-00001-of-00003.gguf \
  -ngl 99 -fit off -fa on \
  -c 131072 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- 分片 GGUF 只需传入首分片路径（如 `-00001-of-00003.gguf`），引擎自动打开全部关联分片。
- 当 `-c 131072` 精确 KV 超出显存预算时，`--ppr-preset balanced` 会自动执行**三阶 KV 退让**并切入 `L3 M3-2 (q3_ppr)`，将 GPU KV 压至数百 MiB 以保住专家槽位；如需开启活跃冷 KV 磁盘换页，须**同时设置**目录、磁盘配额与正数冷页 RAM 配额，例如：`PPR_KV_DISK_DIR=/path/to/spill PPR_KV_DISK_BUDGET=4G PPR_KV_RAM_BUDGET=512M`（仅设目录和磁盘配额只开启 Prompt Cache 磁盘缓存，不会启用 M3-2 活跃冷页换页）。
- 如需整体严格精确档（同时关闭 Cold-CPU、KV 量化与稀疏），请直接传 `--ppr-preset exact`（`llama-server` 与 `llama-cli` 通用）并核对 `[ppr-numeric]`；单设 `PPR_HETERO_COLD_CPU=off` 仅关闭冷专家 CPU 协作，不会自动关闭 KV 自动量化或稀疏候选。

### 3.3 多卡按层切分（Linux CUDA / HIP）

```bash
BIN=./build/cuda/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -sm layer -c 32768 -np 2 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

### 3.4 macOS Apple Silicon（Metal Type B UMA）

```bash
BIN=./build/macos-metal/ondemand/cmake/bin
DYLD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-server" \
  -m /path/to/moe-model.gguf \
  -ngl 99 -fit off -fa on \
  -c 65536 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- Apple Silicon Metal 自动归类为 `apple_silicon_uma`（内置比例化三档余量，默认 `medium` 档、偏移 `(-128M, -256M, -256M)`，配合 Metal `recommendedMaxWorkingSetSize` 硬围栏；16 GiB 机型 `gui_delta` 恰好为 `512 MiB`，更大内存机型随 `T_eff` 按比例缩放），同时自动启用 Metal `max_slots_per_class=1023`（维持 `ne[2] <= 1024` `simdgroup_mm` GEMM Prefill）、`Q4a` 动态 `paged_floor [55%, 65%]`（`Q4b` 守 `25%`）、共享内存直拷零拷贝（`PPR_METAL_DIRECT_SHARED=1`）与低内存分页弹性 KV 尾段借用；
- 推荐搭配 `aos_cache="auto_pack"`（或离线 `ppr-pack-aos`）与长上下文 `-ctk q4_0 -ctv q4_0`；`PPR_DIRECT_IO=auto` 在 macOS 默认走 APFS 缓冲读，需严格抑制页缓存/`pageouts` 时显式设 `PPR_DIRECT_IO=on` 启 4 KiB 对齐 `F_NOCACHE` 直读（实测 `pageouts` 降 `-95.7%`）；`macos-metal` 默认构建已含 `metal:top_k_rows`（纯 Prefill 优先对照可显式用 `PPR_GGML_EXT=none` 构建）。

### 3.4b 外挂轻量 EAGLE-3 头自动投机（`--spec-auto`）

```bash
BIN=./build/hip/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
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
# Adreno Vulkan（默认 android-vulkan 构建已含 common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm，无需手传 -fa on）
LD_LIBRARY_PATH=./bin PPR_EXPERTS=1 \
./bin/llama-server \
  -m /path/to/moe-q4_k_m.gguf \
  -ngl 99 -fit off -t 4 -c 16384 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080

# 纯 ARM64 CPU 精确回退（同二进制直接传 -ngl 0）
LD_LIBRARY_PATH=./bin PPR_EXPERTS=1 \
./bin/llama-server \
  -m /path/to/moe-q4_k_m.gguf \
  -ngl 0 -fit off -t 4 -c 4096 -np 1 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080
```

- Adreno Vulkan 自动启用 `safe_ubatch = 8` 与 `-fa auto` F16 FlashAttention 护栏，并将 `auto` 分级 KV 摘要设为 `f16`；`android-vulkan` 默认构建已编入 `vulkan:adreno_q4k`（`ABI 2`），统一修复 `Q4_K`/`Q6_K`/`Q8_0`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS` 及 `Q8_0` FA 的 `unpack8` 精度问题；若显式以 `PPR_GGML_EXT=none` 构建纯主线，启动时会按最终设备放置扫描全模型张量，对落于 Adreno Vulkan 的未修补量化类型显式告警并建议启用默认扩展表或改用 `-ngl 0` ARM64 CPU（`-ngl 0` 零误报）。
- **Android 动态库部署提醒**：请将同一次构建产出的整个 `build/android-*/ondemand/cmake/bin/lib*.so` 一并推送至设备 `./bin/` 目录（含 `libppr-core.so`、`libllama.so`、`libggml*.so`、`libllama-server-impl.so`、`libllama-common.so`、`libmtmd.so` 及 `libllama-cli-impl.so`），先运行 `LD_LIBRARY_PATH=./bin ./bin/llama-server --help` 确认链接完整后再加载模型。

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

`llama-cli` 与 `llama-server` 共享同一 PPR CLI 解析器，可直接传入 `--ppr-preset`、`--config`、`--ppr-dry-run`、`--desktop-vram-headroom-tier` 等全部 17 项共享参数（也可使用等效环境变量如 `PPR_PRESET=balanced`）：

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-cli" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 32768 --ppr-preset balanced \
  -p "请简要介绍稀疏混合专家模型的推理特点：" \
  -n 128 --no-display-prompt --single-turn
```

---

## 5. 声明式 TOML 1.0 配置、跨平台规则与 Dry-Run 审计

`--config` / `--config-dir` 同时支持旧式扁平 `.cfg` 与严格 **TOML 1.0 Pass 配置**（`schema_version = 1`、`[match]`、`[plan]`、`[pass.*]`、`[obs.telemetry]`、`[[rule]]`；字节值须使用严格整数单位如 `"1536MiB"` / `"2GiB"`）。仓库随附 **14 份**开箱即用模板，详见 [profiles/README.md](../profiles/README.md)；如需编写自定义 Pass 或扩展参数，请参阅 [Pass 编写规范与优化项分层绑定手册](PASS_AUTHORING_AND_OPT_DISPATCH.md)。

### 5.1 跨平台 TOML 1.0 配方模板（可直接复制使用，对应 [profiles/xplat-uma-headroom-and-io.toml](../profiles/xplat-uma-headroom-and-io.toml)）

```toml
schema_version = 1

[plan]
passes = ["balanced"]

[pass.guard.desktop_vram]
headroom_tier = "medium"   # "auto" | "low" | "medium" | "high"（low 须受信任策略授权）

[pass.io.storage_engine]
aos_cache = "auto_pack"    # 显式 opt-in：仅盘读分页象限触发，dry-run 严格 0 写盘
aos_pack_scope = "all_moe"
aos_pack_min_free_bytes = "2GiB"

[[rule]]
name = "macos_tight_uma_io"
stage = "load"
when = 'facts.os == "macos" && facts.host_ram_total_mib <= 16384'
[rule.set.io.storage_engine]
direct_io = "on"

[[rule]]
name = "android_mobile_io_threads"
stage = "load"
when = 'facts.os == "android"'
[rule.set.io.storage_engine]
direct_io = "on"
io_threads = 6
```

- **规则约束**：`facts.os`（`"linux"|"macos"|"android"|"windows"|"other"`）、`facts.uma_platform`（按主设备解析）与 `facts.host_ram_total_mib`（容器自动按嵌套 `cgroup v2` 截断）在 `stage = "load"` 与 `stage = "runtime"` 中**均只读可读**，且编译期对枚举字面量执行合法域校验；`stage = "runtime"` 规则必须声明 `cooldown_steps > 0` 或 `hold_ms > 0`，严禁 Pass 级 `enable`/`disable`（加载期报错 `rule_runtime_pass_toggle_forbidden`）且仅允许写入运行期白名单字段（`pass.spec.runtime_control.concurrency_gate`、`pass.sched.slot_batching.mixed_prefill_cap`）。

### 5.2 Dry-Run 审计与 `--ppr-passes` 快捷覆写

```bash
BIN=./build/vulkan/ondemand/cmake/bin

# 1) 零权重加载快速 Dry-Run 预览完整预算/策略/扩展指纹（绝对 0 写盘）
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-cli" \
  -m /path/to/moe-model-q4_k_m.gguf -ngl 99 -c 32768 \
  --config profiles/xplat-uma-headroom-and-io.toml \
  --ppr-dry-run --ppr-dump-plan-json /tmp/ppr_plan.json

# 2) 使用 --ppr-passes 在命令行快速覆写单个 Pass 键（示例：显式选择 ABI 2 后端调优变体）
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf -ngl 99 -c 32768 --ppr-preset balanced \
  --ppr-passes '+backend.kernel_tuning(vk_mmid_small_batch=on)'
```

### 5.3 两类审计 JSON 入口边界说明
- **`--ppr-dump-plan-json <path>`（完整规划与启动审计）**：导出 `build_identity`（含上游提交、目标平台、扩展请求、默认表版本与 `ext_caps`）、`pool_budgets[]` / `per_device[]`（含 `headroom_tier_{requested,effective}`、`platform_offset_{floor,gui,uma}_bytes`、`tier_formula_version`）、`expert_cache_policy.{planned_prefill_protect_decode_hot, prefill_protect_origin}`、`aos_autopack_plan`、`aos_sidecar_receipt`（注：`--ppr-dry-run` 下 `populated=false`，实跑加载后为 `true`）、`instance_ops_bindings`、`kernel_tuning_bindings` 与 `post_load_ledger.ledger_audit.strict_ok`。
- **`GET /ppr/v1/plan`（运行期热切换控制面视图，须在 `llama-server` 显式传入 `--ppr-hot-switch-api=true`）**：导出顶层 `ledger_strict_ok`、`instance_ops_bindings`、`kernel_tuning_bindings`、`aos_autopack_plan`、`aos_sidecar_receipt`、`runtime_counters`、`active_pass_set_fingerprint` 与 `rule_set_fingerprint`（不含 `build_identity`、`pool_budgets[]`、`per_device[]` 或 `expert_cache_policy`）。

### 5.4 受信任策略授权 `headroom_tier = "low"`（`/etc/ppr/policy.toml`）
普通用户 TOML 与 `--ppr-policy-file` 无法自授 `allow_uma_relax = true`（未授权请求 `headroom_tier = "low"` 时安全回落 `medium`）。在系统级策略文件 `/etc/ppr/policy.toml`（`TrustedSystem`）或经宿主 API `ppr::set_process_trusted_host_policy_files()`（`TrustedHost`）授予权限的最小策略片段如下：

```toml
schema_version = 1

[pass.guard.desktop_vram]
allow_uma_relax = true
```

---

## 6. 常用开关、配置文件键与环境变量速查

> **参数入口三类区分**：
> 1. **`llama-server` 与 `llama-cli` 共享 PPR CLI 参数（全部 17 项）**：`--ppr-preset`、`--ppr-passes`、`--ppr-entry-mode`、`--ppr-entry-pass`、`--ppr-dump-recipe`、`--ppr-dump-plan-json`、`--ppr-dry-run`、`--config`、`--config-dir`、`--ppr-policy-file`、`--desktop-vram-headroom-tier`、`--profile-match-os`、`--spec-auto`、`--spec-concurrency-gate`、`--mixed-batch-prefill-cap`、`--slot-sched-expert-aware`、`--pinned-sync`（后四项多槽调度仅对服务并发场景生效）。另注：`--ppr-hot-switch-api` 仅 `llama-server` 生效，`--kv-unified-per-slot` 为上游 `llama-server` 参数。
> 2. **通用 `PPR_*` 环境变量**：下表全部 `PPR_*` 环境变量均对 `llama-cli` 与 `llama-server` 通用。
> 3. **配置文件 / TOML 键**：下表“旧式 `.cfg` 键 / TOML 1.0 键”须经 `--config`、`--config-dir` 或 `--ppr-passes` 传入，**不能**直接作为 `llama-server`/`llama-cli` 的顶层命令行标志。

| 环境变量 / CLI 入口 | 旧式 `.cfg` 键 / 推荐 TOML 1.0 键 | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `PPR_EXPERTS` | — | `0 \| 1` | `0` | 在 `llama-cli` / `llama-server` 中开启 PPR 按需专家引擎 |
| `PPR_PRESET` / `--ppr-preset` | `ppr-preset` / `[plan] passes` | `exact \| balanced \| throughput` | 未激活 | 一键场景预设（`llama-server` 与 `llama-cli` 均原生支持 `--ppr-preset`；TOML `[plan]` 中写作 `passes = ["balanced"]`） |
| `PPR_AUTO_OPT` | `auto-opt` / `[plan] auto_opt` | `on \| off` | `on` | 按硬件内存域自动应用推荐异构策略；设 `off` 便于手调对照 |
| `PPR_DESKTOP_VRAM_GUARD` / `PPR_DESKTOP_VRAM_HEADROOM_TIER`（`--desktop-vram-headroom-tier`） / `PPR_DESKTOP_VRAM_MAX_PCT` | `desktop-vram-{guard,headroom-tier,max-pct}` / `[pass.guard.desktop_vram]` `{guard,headroom_tier,max_pct}` | `auto\|on\|off` / `auto\|low\|medium\|high` / `0\|off\|auto\|none \| 50.0..99.5` | `auto` / `auto`（UMA→`medium`，独显→`auto`） / 未设 | 比例化三档 UMA 余量与桌面显存护栏：`medium` 默认 `8%/4%/11%/88%` + 平台偏移，`high` 免授权，`low` 须受信任 `allow_uma_relax=true` 否则 fail-soft 回落 `medium`；独显维持 `256 MiB` 驱动底线 + `1536 MiB` 桌面头寸 0 漂移；`max_pct` 输入范围 `50.0..99.5`，超过 `98.0` 时运行期安全硬顶自动钳位至 `98.0%` 并记录告警 |
| `--profile-match-os` | `[match] os`（与 `[[rule]]` `facts.{os,uma_platform,host_ram_total_mib}`） | `linux \| macos \| android \| windows \| other` | 未设 | 预加载 OS fail-closed 匹配键及 `load`/`runtime` 两阶段只读静态平台事实（枚举字面量编译期校验） |
| `PPR_KV_OFFLOAD_MODE` | `kv-offload-mode` / `[pass.cap.joint_solver] kv_offload_mode` | `off \| tier_a \| b1_hybrid \| b2_paged \| auto`（兼容 `0`） | `tier_a`（`balanced` 下 `auto`） | 分级 KV 卸载模式；`auto` 依预算自动选择 `L0` / `auto q8_0` / `L2 M3-1` / `L3–L4 M3-2` / `B1`（`q4_0`/`q3_ppr`/`q2_ppr` 要求 32 对齐，`q3_k` 要求 256 对齐） |
| `PPR_KV_ELASTIC_BORROW` | `kv-elastic-borrow` / `[pass.kv.elastic_tail] borrow` | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | 弹性 `-c` KV 尾段原地借用（支持独显分页 MoE 与低内存分页 Type B UMA） |
| `PPR_KV_STREAMING` / `PPR_KV_STREAMING_GRANULARITY` / `PPR_KV_STREAMING_CS_TOKENS` / `PPR_KV_STREAMING_CS_RATIO` / `PPR_STREAM_KV_PROFILE` | `kv-streaming*`, `stream-kv-profile` / `[pass.kv.streaming_qsa]` `{mode,granularity,cs_tokens,cs_ratio}`, `[obs.telemetry] stream_kv_profile` | `0\|1\|auto\|off\|on` / `low\|medium\|high` / 非负整数 / `(0.0, 1.0]` / `0\|1` | `0` / `low`（`G=4`） / `32768` / 未设 / `0` | 原生块稀疏 QSA `Streaming KV`（适用 `Qwen4` 独显单序列及 `-np > 1 --kv-unified` 多槽，UMA 与非统一多流自动旁路；与 `B2/M3`/`Elastic` 互斥；低优先级环境变量不会覆盖 `--config` / `--ppr-passes` 中更高优先级的 `kv-offload-mode`） |
| `PPR_KV_DISK_DIR` / `PPR_KV_DISK_BUDGET` / `PPR_KV_RAM_BUDGET` | `kv-disk-{dir,budget}`, `kv-ram-budget` / `[pass.kv.disk_spill]` `{dir,budget}`, `[pass.cap.joint_solver] kv_ram_budget` | 路径 / `>= 16M` / 正字节值（如 `512M`） | 空 / `4G` / 未设 | 启用 `KvSpillArena` 磁盘换页；M3-2 活跃冷页换页须**同时设置**非空目录、正数 `PPR_KV_RAM_BUDGET` 与 `>= 16M` 磁盘预算（同步支持 `prompt_cache` `data_spec` `"PSPC"` 落盘） |
| `PPR_KV_SPILL_DIRECT_IO` | `kv-spill-direct-io` / `[pass.kv.disk_spill] direct_io` | `off \| on \| auto`（兼容 `0 \| 1`） | `off` | 可选 4 KiB 对齐 `O_DIRECT` + `FS_NOCOW_FL` 冷 KV 换页（贯通 Prompt Cache 与 M3-2 B3 Arena；不支持时自动回退缓冲 I/O） |
| `PPR_KV_B3_WARM_DTYPE` / `PPR_KV_PINNED_SCRATCH` | `kv-b3-warm-dtype` / `[pass.kv.warm_cache] dtype`, `[pass.kv.tiered_m3] pinned_scratch` | `auto\|f16\|q8_0\|quant_ext` / `1\|0` | `auto` / `1`（独显） | M3-2 GPU Warm Cache 存储精度（编入 `{hip,cuda,vulkan}:kv_quant_warm` 时 `auto` 优选 `quant_ext` `-78.1%` VRAM + 融合 Gather；`q8_0` 0-diff 省 `-46.9%` VRAM；并发共享 Exact-LRU Host Warm 池支持 Prefill 末尾预热）与独显 `<= 16 MiB` 锁页暂存开关 |
| `PPR_AOS_CACHE` / `PPR_AOS_VERIFY` / `PPR_AOS_CACHE_DIR` / `PPR_AOS_PACK_SCOPE` / `PPR_AOS_PACK_MIN_FREE_BYTES` | `aos-{cache,verify,cache-dir,pack-scope,pack-min-free-bytes}` / `[pass.io.storage_engine]` | `auto\|auto_pack\|off\|<path>` / `off\|on\|auto\|full` / 路径 / `all_moe\|paged_only` / 整数字节（如 `2GiB`） | `auto` / `auto` / 平台缓存目录 / `all_moe` / `2GiB` | 4 KiB 对齐 AoS 只读侧车（`PPRAOS01 v2`）；`auto` 只读探测、`auto_pack` 仅在盘读分页态（`Q3`/`Q4a`/`Q4b`）配 5 道护栏于加载期自动打包至缓存目录（`--ppr-dry-run` 零写盘、空间/权限不足 fail-soft 回退源 GGUF、`flock` 互斥、已有校验命中直接跳过）；纯 CPU `-ngl 0` 自动跳过 |
| `PPR_HETERO_PREFILL_PROTECT_DECODE_HOT` | `hetero-prefill-protect-decode-hot` / `[pass.moe.vram_policy] prefill_protect_decode_hot` | `0 \| 1 \| true \| false` | `false`（`Q3`/`Q4a`/`Q4b` `freq_2q` 下 `auto` 自动启用 `true`） | 禁止 Prefill 批次在 `freq_2q` 策略中驱逐/降级既有 Decode Protected 热槽位；未显式设置时在盘读分页象限按每设备自动开启，`Q1`/`Q2`/`lru` 严守 `false`，用户显式覆盖严格优先 |
| `PPR_SPEC_AUTO` / `--spec-auto` | `spec-auto` / `[pass.spec.auto_select] mode` | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | 自动投机选型/串联（`ngram-mod` / `draft-mtp` / 兼容 EAGLE-3 头时的 `draft-eagle3` / `draft-simple`）：显式 `-md` 优先外挂 Draft、隐式自动发现让位内置 MTP，含前后置兼容性门禁、元数据驱动显存估算、多并发 `n_batch` 限额、`seq_rm/cp/shift` 同步与三阶 KV 退让 |
| `PPR_SPEC_CONCURRENCY_GATE`（`--spec-concurrency-gate`） / `PPR_MIXED_PREFILL_CAP` 或 `PPR_MIXED_BATCH_PREFILL_CAP`（`--mixed-batch-prefill-cap`） | `spec-concurrency-gate`, `mixed-batch-prefill-cap` / `[pass.spec.runtime_control]`, `[pass.sched.slot_batching]` | `auto\|on\|off` / `auto\|off\|<正整数>` | `auto`（`exact` 设 `off`） | 稀疏 MoE 并发自适应投机门控（`S=1` 全速、`S=2` 限幅 `<= 2`、`S>=3` 跳过 Draft 并延迟追赶 `draft-mtp`）与混合批次解码优先预填充封顶（压降解码 `ITL MAX` `-69.8% ~ -73.7%`；两同义环境变量冲突时 fail-closed） |
| `PPR_SPEC_ADAPTIVE_D` / `PPR_SPEC_SLEEP_MODE` | `spec-adaptive-d` / `[pass.spec.runtime_control]` `{adaptive_d,sleep_mode}` | `auto \| on \| off` | `auto` | MoE 分页自适应投机步长 `D` 与逐 slot `D=0` 休眠/唤醒控制（`sleep_mode` 在旧式 `.cfg` 中无扁平键，TOML 1.0 具备正式键） |
| `PPR_HETERO_VRAM_POLICY` | `hetero-vram-policy` / `[pass.moe.vram_policy] policy` | `auto \| lru \| freq`（别名 `2q`） | `auto`（`auto-opt off` 时 `lru`） | VRAM 专家槽替换策略（`auto`：`>= 20%` 驻留走 $O(1)$ S3-FIFO `freq` + 分层 Prefill→Decode 频次归一化，`< 20%` 走 `lru`） |
| `PPR_HETERO_COLD_CPU` | `hetero-cold-cpu` / `[pass.moe.cold_cpu] mode` | `auto \| on \| off` | `auto`（`auto-opt off` 时 `off`） | Type C 独显小批量 3-Role `SILU` 冷专家 CPU 协作（设 `off` 仅关 Cold-CPU 协作；整体无损精确请用 `--ppr-preset exact` 并核对 `[ppr-numeric]`） |
| `PPR_HS_WARMER` / `PPR_PINNED_HS_CAP_MIB` | TOML `[pass.moe.vram_policy] hs_warmer` / `[pass.moe.async_pipeline] pinned_hs_cap_mib` | `auto\|on\|off\|sync` / `auto\|0\|<MiB>` | `auto`（`auto-opt off` 时关） | 后台顺序 Host HS 预热器与 HIP/CUDA 锁页直连 DMA 上限（旧式 `.cfg` 无对应键，TOML 1.0 具备正式键） |
| `PPR_HOTSPOT_PROFILE` | TOML `[pass.moe.vram_policy] hotspot_profile` | 文件路径 | 空（关闭） | 可选 `PPRHOT01` 热点专家 ID 持久化热启（仅存 ID/权重分布，无明文与权重） |
| `PPR_ASYNC_OVERLAP` / `PPR_ASYNC_H2D` | `async-overlap`, `async-h2d` / `[pass.moe.async_pipeline]` | `auto \| on \| off` | `auto` | 零预测异步重叠（仅编译对应 `ggml-ext` 生效）：`auto` 在 `Q2` 与 `Q3` 小专家（`<= 8 MiB/expert` 且未开 `cold_cpu`）自动启用单流异步 H2D（关闭双分支），仅在 `Q3` 大专家（`> 8 MiB/expert`）或 `cold_cpu` 激活时启用双分支流水线；`Q1`/`Q4a`/`Q4b` 自动关闭 |
| `PPR_HIP_PINNED_SYNC` / `PPR_CUDA_PINNED_SYNC` / `--pinned-sync` | `pinned-sync` / `[pass.moe.async_pipeline] pinned_sync` | `0 \| 1` | `0`（`throughput` 下 `1`） | 可选 `ABI 3` 单核页锁定同步（减少同步等待开销） |
| `PPR_SLOT_SCHED_EXPERT_AWARE` / `--slot-sched-expert-aware` | `slot-sched-expert-aware` / `[pass.sched.slot_batching] expert_aware` | `off \| auto \| on` | `off`（`balanced` 下 `auto`） | `llama-server` 多并发专家感知三级公平微批调度 |
| `PPR_METAL_DIRECT_SHARED` | TOML `[pass.guard.hw_compat] metal_direct_shared` | `1 \| 0` | `1`（Metal 自动探测） | Apple Silicon Metal 共享缓冲直读与直接拷贝开关 |
| `PPR_ADRENO_MAX_UBATCH` | TOML `[pass.guard.hw_compat] adreno_max_ubatch` | `0` 或正整数 | `8`（Adreno Vulkan） | Adreno Vulkan 安全微批上限护栏（锁定在 `mul_mat_vec` `[1, 8]` 安全域） |
| `PPR_IO_ENGINE` / `PPR_DIRECT_IO` | `io-engine`, `direct-io` / `[pass.io.storage_engine]` `{io_engine,direct_io}` | `auto\|io_uring\|pread` / `off\|on\|prefill\|auto` | `pread`（`auto-opt=on` 提为 `auto`） / `off`（`auto-opt=on` 且模型专家超主机可用内存时自动提为 `auto`） | 存储异步 I/O 引擎与超主存 `O_DIRECT` / `F_NOCACHE` 门控（`prefill` 仅在 Prefill 阶段启用直连 I/O） |

---

## 7. 不同模型架构 / 量化格式 / 设备拓扑的已验证优化适配指南

下表严格基于已完成端到端实测的组合，说明各类模型与硬件对应的最佳配置与护栏：

### 7.1 按模型架构

| 模型架构类型 | 已验证代表结构 | 推荐启用优化 | 自动旁路 / 边界说明 |
|---|---|---|---|
| **纯 GQA 稀疏 MoE（3-Role）** | `qwen3moe`（30B / 235B）、`glm4moe`（68 GiB）、`qwen2moe`、`olmoe`、`deepseek2` | `--ppr-preset balanced`；中长上下文启用弹性 KV 或 `auto` 分级 KV（重分页独显自动选 `L3 M3-2`，推荐默认表内的 `{hip,cuda}:kv_quant_warm`）；内置 NextN 模型自动串联 `ngram-mod,draft-mtp` 并支持**三阶自动退让**；无内置 NextN 传入兼容 `-md <eagle3.gguf>` 自动串联 `ngram-mod,draft-eagle3`；超主存 Disk-Bound 叠加 `aos_cache="auto_pack"`（或离线 `ppr-pack-aos`，IOPS 降 `3×`）+ `PPR_DIRECT_IO=auto` + `async_h2d` + Cold-CPU。 | 不适用 `Streaming KV`（仅限 QSA，自动安全旁路）。 |
| **原生块稀疏 QSA + 内置 NextN** | `qwen4`（35B-A3B `IQ4_XS` / `Q4_K_M` / `Q2_K_XL`） | **独显 64K–512K 超长上下文首选 `PPR_KV_STREAMING=1`**（默认 `G=4`、`CS=32K`、内置 `NOW/AHEAD` 流水线、支持 `draft-mtp`、`-np > 1 --kv-unified` 多槽并发与原生快照），ROCm 独显默认表已含 `hip:fattn_kv_rows,hip:rdna3_mmvq`（含 WMMA `MMA_F16` Prefill）；短/中上下文或 UMA 直接用原生 `L0` + `ngram-mod,draft-mtp`（或 `-ctk q4_0 -ctv q4_0` + 弹性 KV）。 | `Streaming KV` 适用独显单序列及 `-np > 1 --kv-unified` 统一多槽（UMA 与非统一多流自动旁路），与 `B2/M3`/`Elastic` 互斥；Vulkan 后端量化/BF16 自动回退安全原生合并写入。 |
| **混合线性注意力 / SSM + MoE** | Gated DeltaNet（80B）、Mamba-2 Hybrid（30B） | 注意力层少、KV 轻，中短上下文直走 `L0 F16`；64K+ 磁盘换页自动启用并发跨层共享 Exact-LRU Host F16 Warm 池 + Prefill 末尾预热（0 VRAM）；完整支持 `-np > 1` 多并发 B2/M3 与 Hybrid Checkpoints 原生快照。 | 12/48 浅注意力层弹性 KV `auto` 的 `10%` 相对门槛会自动拦截防小容量退化；2-Role 布局自动关闭 Cold-CPU；非 QSA 自动旁路 `Streaming KV`。 |
| **2-Role 融合/无门控 & 循环层 MoE** | `gpt-oss`（`MXFP4`）、`nemotron_h_moe`、`inkling2_loop`、`gemma4` | 仅分配 2 份权重缓冲，`paged_floor` 受 `<= 4 GiB/role` 总上限 `6 GiB` 钳位不浪费显存；循环物理层共享 VRAM 槽 + 独立 `slot_map` 且全批大小 `0/0` 零图重分配；`Inkling-2` 在 Vulkan 默认表已含 `vulkan:inkling2_fusion`（`VEC4`/`MAX_T=8`，可经 `[pass.backend.kernel_tuning]` 按实例开关），在 HIP 默认表已含 `hip:fattn_bias_scan_mask`；放行常驻 `.bias` 与 F32 `.scale`。 | 自动关闭 Cold-CPU（仅限标准 3-Role `SILU`）；`MXFP4` 跳过 B2/M3 冷 KV 池。 |
| **稠密模型（Dense / `-md` Draft）** | 稠密模型与外挂 `-md` Draft 模型 | MoE 分页自动 `level_0_bypass` 零开销旁路；可独立使用分级 KV（`L0/L2/L3/L4` + Warm Cache + `KvSpillArena`）或作为 `-md` Draft 加载。 | 不分配专家槽池与异步 H2D 队列。 |

### 7.2 按权重与 KV 量化格式

- **`Q4_K_M` / `Q5_K` / `Q6_K`**：AMD RDNA3（`gfx1100`/`gfx1151`）HIP 默认表已含 **`hip:rdna3_mmvq`**（放开 `B=2..8` 并修复 `gfx1100` `q4_K`/`q5_K` 偶数行 VGPR 竞争）；Android Adreno Vulkan 默认表已含 **`vulkan:adreno_q4k`（`ABI 2`）** 并保持 `safe_ubatch <= 8`（或使用 `-ngl 0` ARM64 CPU）；混量化模型由 `rebalance_bank_class_slots_for_ubatch()` 自动跨类调平槽数避免 `safe_ubatch` 断崖。
- **`Q4_0` / `IQ4_NL` / `IQ4_XS` / `Q2_K_XL` / `Q8_0`**：桌面 Linux 与 macOS Metal 原生精确运行；Android Adreno Vulkan 若显式以 `PPR_GGML_EXT=none` 构建纯主线则仅可直跑 `Q4_0`/`IQ4_NL`，其余须使用默认表内的 `vulkan:adreno_q4k`（`ABI 2`）或 `-ngl 0` ARM64 CPU。
- **`MXFP4` / `NVFP4` / `F8_E4M3`**：`MXFP4` 全平台 100% 逐字节一致并跳过 B2/M3 冷 KV 池；`NVFP4` / `F8_E4M3` 支持分页 per-expert `.scale`/`.input_scale`，但 **Apple Metal 分页 `F8_E4M3` 自动 fail-closed**（常驻可运行）。
- **KV 格式（`F16` / `Q8_0` / `Q4_0` / `Q3_K` / `q3_ppr` / `q2_ppr`）**：`Q8_0`（显式或经真实 `ggml_backend_dev_supports_op` 探测的有限 `auto q8_0`，Adreno Vulkan 默认黑名单禁止 `auto q8_0`）将 KV 显存减半并保持完整注意力；`Q4_0`/`q3_ppr`/`q2_ppr` 均强检每层 K/V 行宽 **32 对齐**，`Q3_K` 要求 **256 对齐**；ROCm RDNA3 跑 `Q4_0` QSA 默认表已含 `hip:fattn_kv_rows`（CDNA `MFMA` 具备防 `NO_DEVICE_CODE` 守卫）；Vulkan 后端 Streaming KV 跑量化/BF16 KV 自动回退安全合并直写。

### 7.3 按设备拓扑与后端

- **Type A（全常驻/高覆盖独显）**：全常驻原生直通 `level_0_bypass`；少量分页（`80%–99%`）保留完整 Host HS 池防止回落 NVMe。
- **Type B 强 UMA（96–128 GiB & `cgroup v2` 容器）**：自动归类为 `linux_desktop_uma`（偏移 `(0,0,0)`），`T >= 96 GiB` 省略 `pct_default` 保持全常驻零回归；在 `cgroup v2` 限额容器内自动遍历嵌套祖先链并按宿主机/容器分域缩放底线与可用上限防容器 OOM；禁冗余 Host HS / Cold-CPU / Streaming KV / 异步拷贝队列，强 UMA `paged_floor` 采用动态 `[55%, 65%]`（全常驻仍走 `level_0_bypass`）。**Vulkan 为稳态吞吐首选**；**ROCm HIP**（小 BIOS carveout 自动按 live 内存/GTT 核算）适合更低冷启动或配合默认表内的 `hip:kv_quant_warm` / `hip:rdna3_mmvq`。
- **Type B 紧内存桌面 UMA（Apple Silicon Metal）**：自动归类为 `apple_silicon_uma`（偏移 `(-128M,-256M,-256M)`，配合 Metal 工作集硬件围栏），默认 `headroom_tier="medium"` 即可释放紧内存容量且后台脏页压测零 swap 抖动（`TrustedSystem`/`TrustedHost` 授 `allow_uma_relax=true` 后开 `headroom_tier="low"` 可安全直达 Metal 上限）；同时启用 Metal `ne02 <= 1024` GEMM 子类拆分、`Q4a` 动态 `paged_floor [55%, 65%]`（`Q4b` 守 `25%`）、`PPR_METAL_DIRECT_SHARED=1`、低内存分页弹性 KV 尾段借用与 `Q4a/Q4b` 自动 `prefill_protect_decode_hot`，推荐搭配 `aos_cache="auto_pack"`（或离线 `ppr-pack-aos`）与长文 `-ctk q4_0 -ctv q4_0`（抑页缓存设 `PPR_DIRECT_IO=on` 启 4 KiB `F_NOCACHE`）；`macos-metal` 默认表已含 `metal:top_k_rows`（纯 Prefill 优先对照可用 `PPR_GGML_EXT=none`）。
- **Type B 移动端紧内存 UMA（Android Adreno）**：自动归类为 `android_mobile_uma`（偏移 `(+512M,0,+768M)` + `med >= 1.50 GiB` 保底 + 动态 `lmkd` 头寸贯穿 Phase 2/5 与纯 CPU 路径），自动启用 `safe_ubatch=8`、`-fa auto` F16 FA 防护、`summary=f16`、`paged_floor=25%` 与 `Q4b` 自动 `prefill_protect_decode_hot`；推荐搭配 `aos_cache="auto_pack"` + `direct_io="on"` + `io_threads=6`（32K 量化 KV 须显式同传 `-fa on -ctk q4_0 -ctv q4_0` 对齐 FA 状态；非 root 设备如需 `headroom_tier="low"` / `allow_uma_relax` 须经宿主 `TrustedHost` API 授予）；默认表已含 `vulkan:adreno_q4k`，跑 `Q4_0`/`IQ4_NL` 亦可显式传 `PPR_GGML_EXT=none` 或 `-ngl 0` 走 ARM64 CPU。
- **Type C 独显（Upload-Bound vs Disk-Bound）**：Upload-Bound（`q2_typec_upload`）与 Disk-Bound（`q3_typec_disk`）均采用工作集动态 `paged_floor`（`[55%, 65%]`，实测 `>65%` 单调退化，支持 TOML `[pass.moe.paged_pool] paged_floor_pct` 覆盖）；在 `Q2` 与 `Q3` 小专家（`<= 8 MiB/expert` 且未启用 `cold_cpu`）下优先采用单流异步 H2D（`single_stream_async_h2d`，规避双分支图分裂税），`Q3` 自动启用 `prefill_protect_decode_hot`（`Q2` 严守关闭），大专家（`> 8 MiB/expert`）Disk-Bound 保留完整双分支异步 H2D、`PPR_DIRECT_IO=auto`、`aos_cache="auto_pack"`（或离线 `PPRAOS01 v2`，IOPS 降 `3×`）、Cold-CPU 与 `AUTO L3 M3-2`（配 `kv_quant_warm` 自动解锁 `AUTO W=32`）；紧 VRAM 投机优先零显存 `ngram-mod`，长文允许量化时优先 `-fa on -ctk q4_0 -ctv q4_0` 保专家池。
- **多卡独显（`-sm layer`）**：规划器对每张独立 GPU 按各自独立物理池与逐卡显示状态核算保护头寸（并在传统单卡近似 `sysfs` 回退路径中仅对主卡 `d == 0` 扣减桌面头寸，避免副卡误判）；CUDA 默认表已含 `common:sched,cuda:async_h2d,cuda:kv_quant_warm`。
- **纯 CPU（`-ngl 0`）**：默认 `none`（严格 `0 ggml/` diff）零 GPU 依赖，精确对照加 `--no-repack`，自动旁路 Streaming KV 与未使用 `.ppr-aos` 校验。

---

## 8. 运行边界与常见问题

1. **多并发与换模型**：单模型支持 `-np 1..10` 并发，共享 VRAM CS、Host HS 与非专家权重缓存；单路中途取消仅隔离清理该流。切换不同模型请优雅停止服务进程后冷重载。
2. **明确不支持的组合**：
   - `-sm tensor` / `-sm row` 张量并行（多卡请统一使用 `-sm layer`）；
   - 自定义 `-ot` tensor override 或 `--override-kv`（显式 fail-closed）；
   - 弹性 KV 暂不支持 `-fa off`（转置 V）或非统一多流 KV（自动 fail-closed 旁路）；
   - Metal 分页模式下的 `F8_E4M3`（自动 fail-closed）；
   - 上游 `b13362` EAGLE-3 边界：`-fit on` 无分配拟合跳过共享权重 EAGLE-3（由 PPR `plan_kv_auto` 承担显存预留）；多卡 `-sm layer` 拆分外挂头为保守估算（`prompt_cache` `data_spec` 内存与 Tier-3 `"PSPC"` 持久化均已支持）。
3. **容器 / cgroup 限制**：在 Linux 容器内运行时，引擎自动遍历嵌套 `cgroup v2` 祖先链读取最严 `memory.max` / `memory.high` 与 `memory.current`，将宿主机域与容器域分域缩放底线并对两域可用上限取最小交集，配合 `PPR_DIRECT_IO=auto` 与 `PPR_AUTO_OPT=on` 防止触发容器 OOM。
