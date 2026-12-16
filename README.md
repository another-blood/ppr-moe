# PPR-MoE

面向稀疏混合专家（MoE）大模型的 `llama.cpp` 专家粒度分页、分级 KV 卸载、弹性 KV 借用与异构协同推理扩展。基于上游 `llama.cpp`（当前基线 `b12992`）构建，默认主线严格维持 **`0 ggml/` diff**，支持以 `PPR_EXPERTS=1` 直接接入 `llama-server` 与 `llama-cli`（默认 `-fit on` 与 `-fit off` 均已完整适配），覆盖 Linux（CPU / Vulkan / HIP / CUDA）、macOS Apple Silicon（Metal / CPU）与 Android（CPU / Vulkan），全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 核心能力（`v0.6.7`）

- **按需专家分页与多级缓存**：支持单/多片 GGUF 路由专家按需加载、S3-FIFO 防乒乓、有界锁页直连 DMA、`PPRHOT01` 热点画像热启与低覆盖独显 Cold-CPU 协作；支持多架构（`qwen3moe` / `qwen3next` / `qwen2moe` / `glm4moe` / `gpt-oss MXFP4` / `olmoe` / Mamba-2 Hybrid）与缩放专家（`NVFP4` / `F8_E4M3`）。
- **分级 KV 卸载、Warm Cache 加速与弹性 `-c` KV 尾段借用**：启动期联合规划自动落档（`L0` 原生 / 有限 `auto q8_0` / `L2 M3-1 q4_0|q3_k` GPU 零切图 / `L3–L4 M3-2 q3_ppr|q2_ppr` + 可选 `KvSpillArena` 磁盘换页），重分页独显自动优选 `L3 M3-2` 归还 2–3 GiB 专家显存（支持多卡两阶段对称规划），Stage 2B 步后采用持久线程池 + 复用缓冲 + `ggml_backend_tensor_set_n` 批上传；支持独显与低内存分页 UMA 原地借用空闲 KV 尾段作 L2 专家槽，全面支持 `-np > 1` 多并发。
- **自动投机串联与两阶段 KV 退让**：`--ppr-preset balanced|throughput` 自动按模型能力选入 `ngram-mod`、`ngram-mod,draft-mtp`（内置 NextN）或 `ngram-mod,draft-simple`（外挂 `-md`），支持逐 slot `D=0` 休眠/唤醒与超预算两阶段自动退让至 `L3/L4` 长上下文。
- **可选编译期 `PPR_GGML_EXT` 扩展（默认全关闭，严守 `0 ggml/include/ggml.h` diff）**：支持 `common:sched`、`hip:async_h2d`、`cuda:async_h2d`、`vulkan:async_h2d`（确定性零预测异步 H2D 重叠）与 `vulkan:adreno_q4k`（`ABI 2`，移动端 Adreno Vulkan 全量化 `unpack8` 与 `Q8_0` FA 统一修复，闭合 `NUM_COLS=1..8`）。

---

## 项目导航

### 文档
- [编译与部署说明](docs/BUILD_AND_DEPLOY.md)：环境依赖、跨平台与 `PPR_GGML_EXT` 构建命令、`--ppr-preset` 场景预设、`llama-server` / `llama-cli` 启动示例与环境变量速查。
- [系统架构说明](docs/ARCHITECTURE.md)：硬件内存域分类（Type A/B/C/CPU）、引擎适配机制、分级与弹性 KV、自动投机协同、异构 Cold-CPU 协作与可选 `ggml-ext` 扩展边界。
- [测试与验证结果](docs/BENCHMARKS_AND_VALIDATION.md)：跨平台数值一致性（SHA-256 逐字节对比 / 精度门禁）、多架构矩阵与典型硬件配置长上下文/多模型实测吞吐。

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
