# 编译与部署说明

本文档说明如何从源码构建 PPR-MoE，并部署运行 `llama-server`、`llama-cli` 及 `ppr-replay`。  
当前引擎固定上游基线为 `llama.cpp b12992`（见 [scripts/llama-pin.env](../scripts/llama-pin.env)），主线严格维持 **`0 ggml/` diff**。

---

## 1. 环境前提

| 目标平台与后端 | 最低依赖 | 说明 |
|---|---|---|
| **Linux 通用前提** | `cmake >= 3.20`、`ninja`、`git`、支持 C++17/C++20 的编译器、`libsqlite3-dev`（必需）；可选 `libssl-dev`（缺失时自动回退内置便携 SHA-256）；推荐内核支持 `io_uring`（缺省自动降级 `pread`） | 构建脚本会自动拉取固定上游提交，校验补丁哈希与 `0 ggml/` diff 门禁 |
| **Linux Vulkan** | Vulkan Loader + `glslc` + `SPIRV-Headers` | 推荐用于大内存统一内存平台（UMA）与桌面 GPU；可通过 `Vulkan_GLSLC_EXECUTABLE` / `SPIRV_Headers_DIR` 显式指定工具链 |
| **Linux AMD ROCm HIP** | ROCm（默认 `/opt/rocm`，可用 `ROCM_PATH` 覆盖） | 通过第 4 参数传入目标架构 `AMDGPU_TARGETS`（如 `gfx1100` 等） |
| **Linux NVIDIA CUDA** | CUDA Toolkit（支持 CUDA 12/13） | 通过第 4 参数传入目标算力 `CUDA_ARCHITECTURES`（如 `75`、`80`、`86`、`89`） |
| **Linux 纯 CPU** | x86_64 Linux（推荐 AVX2 / AVX-512） | 零 GPU 依赖，输出与原生 `llama.cpp` 原始 SHA-256 逐字节一致 |
| **macOS Apple Silicon（Metal / CPU）** | macOS `arm64` + Xcode Command Line Tools + `cmake >= 3.20`（可选 `ninja`，零 Homebrew 硬依赖） | 内嵌 Metal 着色器库、复用系统 SDK SQLite3 与内置便携 SHA-256 |
| **Android `arm64-v8a`（CPU / Vulkan）** | Android NDK（`ANDROID_NDK_HOME`）；Vulkan 模式另需宿主提供 `vulkan/vulkan.hpp`（`VULKAN_HPP_INCLUDE_DIR` 或系统 `vulkan-headers`） | 构建脚本自动下载并校验固定 SQLite 源码包与内置便携 SHA-256（无 OpenSSL/系统 SQLite 外部依赖）；采用 `BUILD_SHARED_LIBS=ON`，部署时需将同目录生成的 `libllama.so` 与 `libggml*.so` 一并推送 |

---

## 2. 一键构建

构建产物默认输出至 `build/` 目录（已被 `.gitignore` 忽略）。设置 `PPR_BUILD_CLI_SERVER=1` 会同时编译已接入 `PPR_EXPERTS=1` 的 `llama-cli` 与 `llama-server`：

```bash
# 1) Linux Vulkan
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-vulkan ondemand build/vulkan

# 2) Linux AMD ROCm HIP（示例 gfx1100，请按实际 GPU ISA 替换第 4 参数）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-hip ondemand build/hip https://github.com/ggml-org/llama.cpp.git gfx1100

# 3) Linux NVIDIA CUDA（示例 75，请按实际 SM 算力替换第 4 参数，如 80 / 86 / 89）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-cuda ondemand build/cuda https://github.com/ggml-org/llama.cpp.git 75

# 4) Linux 纯 CPU
PPR_BUILD_CLI_SERVER=1 ./scripts/build-linux-cpu ondemand build/cpu

# 5) macOS Apple Silicon（Metal UMA 或纯 CPU）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-macos ondemand metal build/macos-metal
PPR_BUILD_CLI_SERVER=1 ./scripts/build-macos ondemand cpu build/macos-cpu

# 6) Android arm64-v8a（纯 CPU 或移动端 Vulkan UMA；如需 llama-cli/llama-server 请带上 PPR_BUILD_CLI_SERVER=1）
PPR_BUILD_CLI_SERVER=1 ./scripts/build-android ondemand cpu build/android-cpu
PPR_BUILD_CLI_SERVER=1 ./scripts/build-android ondemand vulkan build/android-vulkan
```

> **离线或镜像仓库构建提示**：若本地已有 `llama.cpp` 仓库副本，可传入本地路径避免重复拉取网络：
> - `scripts/build-linux-* <mode> <build_dir> [llama_repo]`（第 3 参数）
> - `scripts/build-macos <mode> <backend> <build_dir> [llama_repo]`（第 4 参数）
> - `scripts/build-android <mode> <backend> <build_dir> [llama_repo]`（第 4 参数）
>
> 将 `<mode>` 设为 `reference` 可构建同提交原生参考基线用于逐字节对照验证。

构建完成后，可执行文件与共享库（`libllama.*`、`libggml*.*`）位于 `build/<backend>/ondemand/cmake/bin/`：
- `ppr-replay`：固定 token 回放、性能基准与数值一致性验证工具（全平台默认构建）
- `ppr-inspect`：模型 MoE 结构与专家布局探测工具（全平台默认构建）
- `ppr-train`：可选跨层路由预测器离线训练工具（全平台默认构建）
- `ppr-typec-probe`：设备后端与分页槽位硬件自检工具（Vulkan / HIP / CUDA / macOS / Android 脚本默认构建；`build-linux-cpu` 默认不含此目标）
- `llama-server` / `llama-cli`：OpenAI 兼容 HTTP/SSE 服务与命令行推理工具（传入 `PPR_BUILD_CLI_SERVER=1` 时构建）

---

## 3. 部署运行 `llama-server`

在 `llama-server` / `llama-cli` 中启用 PPR-MoE 按需专家分页需要**两个必备参数**：
1. 环境变量 `PPR_EXPERTS=1`
2. 启动参数 `-fit off`（关闭上游整模型自动拟合，改由 PPR 统一核算 KV Cache、专家显存常驻区 CS、主机暂存区 HS 与安全余量）

### 3.1 统一内存平台（Type B UMA，Linux Vulkan）

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 \
PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 32768 -np 4 \
  --host 127.0.0.1 --port 8080
```

- 统一内存平台自动归类为 **Type B（UMA）**：自动禁用冗余主机双份拷贝与 Cold-CPU，以单池同后端精确模式运行。
- `-np` 支持 **`1..10`** 并发（`-c` 为总上下文池容量）。

### 3.2 消费级独显 + 大主存运行超大 MoE（Type C，Linux HIP / CUDA）

```bash
BIN=./build/hip/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 \
PPR_AUTO_OPT=on \
PPR_DESKTOP_VRAM_GUARD=auto \
"$BIN/llama-server" \
  -m /path/to/large-moe-q4_k_m-00001-of-00003.gguf \
  -ngl 99 -fit off -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c 16384 -np 4 \
  --host 127.0.0.1 --port 8080
```

- 分片 GGUF 只需传入首分片路径（如 `-00001-of-00003.gguf`），引擎自动发现并打开全部关联分片。
- `PPR_AUTO_OPT` 默认为 `on`，会自动核算安全容量、在低显存覆盖率下启用小批量 Cold-CPU 协作与有界锁页直连 DMA，并自动感知 Linux `cgroup v2` 内存上限。
- 推荐在长上下文场景启用 `-ctk q8_0 -ctv q8_0`，压缩 KV Cache 显存占用同时保留 VRAM 高带宽。
- 如需强制全 GPU 同后端逐字节精确模式（关闭 Cold-CPU 协作），显式添加 `PPR_HETERO_COLD_CPU=off`。

### 3.3 多卡按层切分（Linux CUDA / HIP）

```bash
BIN=./build/cuda/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 \
PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -sm layer \
  -c 16384 -np 2 \
  --host 127.0.0.1 --port 8080
```

> 注意：多卡异构模式支持按层切分（`-sm layer`）；`-sm tensor`（`LLAMA_SPLIT_MODE_TENSOR`）会被引擎显式 fail-closed 拒绝；`-sm row`（`LLAMA_SPLIT_MODE_ROW`）不在 PPR 异构验证与支持范围内，请始终使用 `-sm layer`。

### 3.4 macOS Apple Silicon（Metal Type B UMA）

```bash
BIN=./build/macos-metal/ondemand/cmake/bin
DYLD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 \
PPR_AUTO_OPT=on \
PPR_BACKEND=metal \
PPR_DIRECT_IO=auto \
PPR_DESKTOP_VRAM_GUARD=auto \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -c 4096 -np 4 \
  --host 127.0.0.1 --port 8080
```

- Apple Silicon Metal 自动归类为 **Type B（UMA）**，通过 Mach `host_statistics64` 核算实时可用内存并预留系统桌面余量；
- `PPR_DIRECT_IO=auto` 自动启用 `F_NOCACHE` + `F_RDAHEAD=0`，防止超物理内存模型导致系统页缓存膨胀或频繁换出；
- 自动经安全探针启用 `PPR_METAL_DIRECT_SHARED=1` 共享缓冲直读零拷贝。

### 3.5 纯 CPU 精确回退

纯 CPU 构建或 GPU 构建传入 `-ngl 0` 均可运行纯 CPU 精确按需模式（零 VRAM 触碰）：

```bash
BIN=./build/cpu/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 \
PPR_AUTO_OPT=on \
"$BIN/llama-server" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 0 -fit off \
  -c 8192 -np 4 \
  --host 127.0.0.1 --port 8080
```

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

## 4. `llama-cli` 与 `ppr-replay` 用法

### 4.1 `llama-cli` 单次推理

```bash
LD_LIBRARY_PATH="$BIN" \
PPR_EXPERTS=1 PPR_AUTO_OPT=on \
"$BIN/llama-cli" \
  -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fit off -fa on \
  -p "请简要介绍稀疏混合专家模型的推理特点：" \
  -n 128 --no-display-prompt
```

### 4.2 `ppr-replay` 固定序列回放与验证

命令行格式：`ppr-replay MODEL NEW_OUTPUT_DIR PREFILL_IDS DECODE_IDS [options]`（前 4 个为固定位置参数：`PREFILL_IDS` 与 `DECODE_IDS` 为逗号分隔的 token ID 列表，输出目录须为尚不存在的新目录；其余选项从第 5 参数起传入）：

```bash
LD_LIBRARY_PATH="$BIN" \
"$BIN/ppr-replay" \
  /path/to/moe-model-q4_k_m.gguf \
  /tmp/ppr-replay-out \
  1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  17,18,19,20,21,22,23,24 \
  --ngl 99 \
  --auto-opt on \
  --desktop-vram-guard auto
```

如需启用可选跨层预测器（默认关闭）：

```bash
LD_LIBRARY_PATH="$BIN" \
"$BIN/ppr-replay" \
  /path/to/moe-model-q4_k_m.gguf \
  /tmp/ppr-replay-pred \
  1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  17,18,19,20,21,22,23,24 \
  --ngl 99 \
  --auto-opt on \
  --linear-predictor /path/to/weights.pprf12l2 \
  --linear-predictor-gate auto
```

---

## 5. 常用环境变量速查

| 环境变量 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `PPR_EXPERTS` | `0 \| 1` | `0` | 在 `llama-cli` / `llama-server` 中开启 PPR 按需专家引擎（须配合 `-fit off`） |
| `PPR_AUTO_OPT` | `on \| off` | **`on`** | 默认开启，按探测到的硬件内存域（Type A/B/C/CPU）自动应用推荐预设；若在低覆盖 Type C 下需要同后端精确档，请显式设 `PPR_HETERO_COLD_CPU=off`（或 `PPR_AUTO_OPT=off`） |
| `PPR_DESKTOP_VRAM_GUARD` | `auto \| on \| off` | `auto` | 检测到桌面合成器或显示输出时自动预留显存安全余量，避免桌面卡顿或黑屏 |
| `PPR_VRAM_CS_BUDGET` | 十进制字节数 | 自动 | 手动指定 GPU VRAM 专家常驻区预算（别名 `PPR_CS_BUDGET`） |
| `PPR_HOST_HS_BUDGET` | 十进制字节数 | 自动 | 手动指定主机 RAM 专家暂存区预算（别名 `PPR_HS_BUDGET`；Type B UMA 默认不启冗余 Host HS） |
| `PPR_HETERO_COLD_CPU` | `auto \| on \| off` | `auto`（`auto-opt on` 下仅低覆盖 Type C 触发；`auto-opt off` 时 `off`） | 控制 Type C 独显 Cold-CPU 冷专家协作（`auto` 阈值：`-np 1` 驻留 `< 25%`，`-np >= 2` 驻留 `< 55%`）；设 `off` 强制全 GPU 同后端精确模式 |
| `PPR_HETERO_COLD_THREADS` | `0..64` | `0`（自动：`-np 1` ≤ 6，`-np >= 2` ≤ 8） | 指定 Cold-CPU 协作计算线程数 |
| `PPR_HS_WARMER` | `auto \| on \| off \| sync` | `auto`（`auto-opt off` 时 `off`） | P2 低优先级后台顺序 Host HS 预热器（0 驱逐、遇活跃推理自动让路；`sync` 在启动期同步预热） |
| `PPR_PINNED_HS_CAP_MIB` | `auto \| 0 \| <MiB>` | `auto`（`auto-opt off` 时 `0`） | Type C HIP/CUDA 独显的有界锁页 Host HS 直连 GPU DMA 上限（遇驱动限制自动回退 staging，设 `0` 禁用） |
| `PPR_METAL_DIRECT_SHARED` | `1 \| 0` | `1`（Metal 自动探测） | Apple Silicon Metal 共享缓冲直读零拷贝开关（经探针验证后跳过临时 `MTLBuffer` 与 GPU blit） |
| `PPR_IO_ENGINE` | `auto \| io_uring \| pread` | `auto` | 存储 I/O 引擎；优先 `io_uring`，不支持时自动回退 `pread` |
| `PPR_DIRECT_IO` | `auto \| on \| off` | `auto` | Linux 走 `O_DIRECT`、macOS 走 `F_NOCACHE` + `F_RDAHEAD=0`，避免 OS 页缓存膨胀 |
| `PPR_LINEAR_PREDICTOR` | `.pprf12l2` 路径 | 空（关闭） | 可选跨层路由预测器权重路径（默认关闭，强校验模型指纹） |
| `PPR_LINEAR_PREDICTOR_GATE` | `auto \| on \| off` | `auto` | 预测器收益门控：高驻留或存储满载时自动静默退避 |

---

## 6. 运行边界与常见问题

1. **多并发与换模型**：单模型支持 `-np 1..10` 并发，所有请求共享 VRAM CS、Host HS 与非专家权重缓存；单路客户端中途取消/断连仅隔离清理该流，不影响同进程其余请求。切换不同模型请优雅停止服务进程后冷重载，确保显存与主存完全回收。
2. **明确不支持的组合**：
   - `-sm tensor`（`LLAMA_SPLIT_MODE_TENSOR`，引擎显式 fail-closed 报错拒绝）；`-sm row`（`LLAMA_SPLIT_MODE_ROW`）同样不在支持与验证范围内，多卡请统一使用 `-sm layer`；
   - 自定义 `-ot` tensor override 或 `--override-kv`（触发 fail-closed 报错）；
   - Metal 分页模式下的 `F8_E4M3`（受上游后端分页算子能力限制，自动拒绝而非静默错误输出）。
3. **桌面环境显存保守控制**：保持默认 `PPR_DESKTOP_VRAM_GUARD=auto` 即可保护桌面环境；若需进一步收紧显存占用，可通过 `PPR_VRAM_CS_BUDGET` 显式限制专家显存槽位上限。
4. **容器 / cgroup 限制**：在 Linux 容器内运行时，引擎会自动读取 `cgroup v2` 的 `memory.max` 与 `memory.current`，配合 `PPR_DIRECT_IO=auto` 与 `PPR_AUTO_OPT=on` 可避免触发容器 OOM。
