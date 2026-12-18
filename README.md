# PPR-MoE

面向稀疏混合专家（MoE）大模型的 `llama.cpp` 专家粒度分页、分级 KV 卸载、弹性 KV 借用与异构协同推理扩展。基于上游 `llama.cpp`（当前基线 `b13362`）构建，默认主线严格维持 **`0 ggml/` diff**，支持以 `PPR_EXPERTS=1` 直接接入 `llama-server` 与 `llama-cli`（默认 `-fit on` 与 `-fit off` 均已完整适配），覆盖 Linux（CPU / Vulkan / HIP / CUDA，含大内存 UMA 原生 `GGML_HIP`）、macOS Apple Silicon（Metal / CPU）与 Android（CPU / Vulkan），全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 核心能力（`v0.6.12`）

- **按需专家分页、多级缓存、自适应 `paged_floor` 与 4K AoS 侧车**：支持单/多片 GGUF 路由专家按需加载、$O(1)$ S3-FIFO 防乒乓与分层 Prefill→Decode 频次归一化、拓扑/RAM/4 GiB 分块上限自适应 `paged_floor`（独显 Upload-Bound 最高 `60%` 消除长文 H2D 抖动，UMA/紧 RAM 守 `25%`）、跨 `BankClass` 整层阈值槽位重排、有界锁页直连 DMA、`PPRHOT01` 热点画像热启、离线 4 KiB 对齐只读 AoS 侧车（`ppr-pack-aos` / `PPRAOS01 v2` / `PPR_AOS_CACHE`，逐角色 64-bit XXH64 运行期校验与源 GGUF 纳秒身份绑定，单专家 1 次读降 `3×` IOPS）与低覆盖独显 Cold-CPU 协作；支持多架构（`qwen3moe` / `qwen3next` / `qwen2moe` / `qwen4` / `glm4moe` / `gpt-oss MXFP4` / `olmoe` / Mamba-2 Hybrid / 2-Role 融合与循环层）与缩放专家（`NVFP4` / `F8_E4M3`）。
- **分级 KV 卸载、原生块稀疏 `Streaming KV` 与弹性 `-c` KV 尾段借用**：
  - 统一启动期联合规划自动落档（`L0` 原生 / 有限 `auto q8_0` / `L2 M3-1 q4_0|q3_k` GPU 零切图 / `L3–L4 M3-2 q3_ppr|q2_ppr` + 可选 `KvSpillArena` 4 KiB `O_DIRECT` 磁盘换页），重分页独显自动优选 `L3 M3-2` 归还 2–3 GiB 专家显存；热路径全面池化（`std::shared_mutex` 并发读、锁外磁盘回读/编码、独显 `<= 16 MiB` 锁页暂存、全路径 `get_n`/`set_n` 批传输）；支持 Stage 3A `Q8_0` 0-diff 压缩 Warm Cache（`-46.9%` VRAM）与弹性 `-c` KV 尾段借用，全面支持 `-np > 1` 多并发；
  - 新增面向原生块稀疏注意力（`Qwen4` QSA 独显单序列）的 **`Streaming KV`（`PPR_KV_STREAMING=1`）**：默认 `G=4` 粒度、Pinned Staging 批上传 + GPU Scatter（Vulkan 量化/BF16 自动走安全原生写入）、S3-FIFO + $O(N)$ `EvictCursors`、`NOW/AHEAD` Ping-Pong 异步打包流水线、投机解码与原生完整快照支持（与 `B2/M3`、`Elastic KV` 互斥，UMA 与 `-np > 1` 自动旁路）。
- **自动投机串联与两阶段 KV 退让**：`--ppr-preset balanced|throughput` 自动按模型能力选入 `ngram-mod`、`ngram-mod,draft-mtp`（内置 NextN）或 `ngram-mod,draft-simple`（外挂 `-md`），支持逐 slot `D=0` 休眠/唤醒与超预算两阶段自动退让至 `L3/L4` 长上下文。
- **可选编译期 `PPR_GGML_EXT` 扩展（默认全关闭，全部 9 份均严守 `0 ggml/include/ggml.h` diff 并配编译期 ABI 守卫）**：支持 `common:sched`、`{hip,cuda,vulkan}:async_h2d`（确定性零预测异步 H2D 重叠，Disk-Bound `level_2b` 自动启用）、`vulkan:adreno_q4k`（`ABI 2` 移动端 Adreno Vulkan 全量化 `unpack8` 与 `Q8_0` FA 修复）、`{hip,cuda}:kv_quant_warm`（`ABI 2` GPU 量化 Warm Cache + 4-输入融合 `Warm+Hot -> F16` Gather，Warm VRAM & H2D 降 `-78.1%`）、**`hip:fattn_kv_rows`**（AMD HIP `FlashAttention over kv_rows` + RDNA3 量化优先 `fattn-tile` + CDNA 守卫）与 **`hip:rdna3_mmvq`**（RDNA3 `B=2..8` 多 token `MUL_MAT_ID` 提速与 `gfx1100` `q4_K`/`q5_K` 偶数行竞争修复）。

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
