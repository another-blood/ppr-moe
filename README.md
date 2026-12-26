# PPR-MoE

面向稀疏混合专家（MoE）大模型的 `llama.cpp` 专家粒度分页、分级 KV 卸载、弹性 KV 借用、统一 Pass 规划、每实例冻结分派、`ppr-aos` 启动期自动打包、UMA 比例化三档安全余量与异构协同推理扩展。基于上游 `llama.cpp`（当前基线 `b13362`）构建，核心适配补丁（`router-trace.patch`、`llama-cpu-ondemand.patch`）与 `PPR_GGML_EXT=none` 纯主线严格维持 **`0 ggml/` diff**；全部 14 份编译期 `PPR_GGML_EXT` 扩展严守 **`0 ggml/include/ggml.h` diff** 并配编译期 ABI 守卫（其中 3 份后端算子调优扩展支持每实例冻结切换）。支持以 `PPR_EXPERTS=1` 直接接入 `llama-server` 与 `llama-cli`（默认 `-fit on` 与 `-fit off` 均已完整适配，且两者共享全部 PPR 命令行参数），覆盖 Linux（CPU / Vulkan / ROCm HIP / CUDA，含大内存 UMA 与 `cgroup v2` 容器）、macOS（Metal / CPU）与 Android（CPU / Vulkan），全平台零 SQLite3 / OpenSSL 外部依赖。

---

## 快速开始（3 步运行）

```bash
# 1) 按目标平台一键构建（GPU 目标默认自动展开实测核准的 v1.0 扩展表；如需严格 0 ggml/ diff 纯主线请加 PPR_GGML_EXT=none）
./scripts/build-linux-vulkan ondemand build/vulkan
# 其他平台：build-linux-hip / build-linux-cuda / build-linux-cpu / build-macos / build-android（详见 docs/BUILD_AND_DEPLOY.md）

# 2) 启动 OpenAI 兼容推理服务（推荐 --ppr-preset balanced；llama-cli 同样直接支持 --ppr-preset 等全部共享参数）
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
  "$BIN/llama-server" -m /path/to/moe-model-q4_k_m.gguf \
  -ngl 99 -fa on -c 32768 -np 4 --ppr-preset balanced \
  --host 127.0.0.1 --port 8080

# 3) 验证接口（或在不加载完整权重的情况下先用 --ppr-dry-run --ppr-dump-plan-json 预览显存与缓存规划）
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"用三句话解释稀疏 MoE 的按需专家分页。"}],"max_tokens":128,"temperature":0.0}'
```

---

## 核心能力

### 1. 按需专家分页、多级存储与 4K AoS 侧车
- **五类物理内存象限与动态 `paged_floor`**：统一将设备归类为 `q1_full_res`（全常驻，0%）、`q2_typec_upload`（独显 Upload-Bound）、`q3_typec_disk`（独显 Disk-Bound）、`q4a_uma_mid`（中驻留 UMA $\rho \ge 20\%$）与 `q4b_uma_low`（低驻留 UMA $\rho < 20\%$）。非移动端 `Q2/Q3/Q4a` 按微批活跃工作集期望动态推算分页保底 `[55%, 65%]`（`Q4b` 与移动端守住 `25%` 止血底线），支持 `pass.moe.paged_pool.paged_floor_pct`（`0`=`auto` 或 `[20..95]`）显式覆盖；混量化模型自动执行跨 `BankClass` 整层阈值槽位重排，Metal 活跃分页层自动按 `max_slots_per_class=1023` 拆分守住 GEMM Prefill 快路径。
- **缓存替换、盘读热保护与异构传输**：$O(1)$ S3-FIFO 防乒乓 `freq_2q` 替换加分层 Prefill→Decode 频次归一化，支持非 Cold-CPU 路径防抖系数（`promo_hysteresis` / `evict_cooldown` / `promo_grace` / `max_promo_per_layer`）显式调优；在盘读分页象限（`Q3`/`Q4a`/`Q4b` 且分页层 `> 0` 且 `policy == freq_2q`）按每设备自动启用 **`prefill_protect_decode_hot`**（禁止 Prefill 冲刷既有 Decode Protected 热槽，多轮/长文盘读提速 **`+2.8% ~ +62.6%`**，`Q1`/`Q2`/`lru` 严守关闭，显式覆盖严格优先）。异步传输在 `Q2` 与 `Q3` 小专家（`<= 8 MiB/expert` 且未开 `cold_cpu`）下自动启用单流异步 H2D（规避双分支图分裂税），在 `Q3` 大专家（`> 8 MiB/expert`）或 `cold_cpu` 激活时启用双分支流水线，`Q1`/`Q4a`/`Q4b` 自动关闭。
- **4 桶物理非专家分桶与 4K AoS 侧车（`PPRAOS01 v2`）**：GGUF 扫描按物理张量谓词拆分四互斥守恒桶（独立隔离 Host 驻留 PLE/Engram 大查表与 NextN MTP 尾层权重），独显 Dry-Run 非专家估算偏差 `<= 0.001%`（UMA 继续 100% 计入统一池并保持超限 Fail-Closed）。支持离线打包（`ppr-pack-aos`）与显式 opt-in 启动期自动打包（`aos_cache="auto_pack"`，5 道护栏：仅 `Q3`/`Q4a`/`Q4b` 盘读分页触发、`--ppr-dry-run` 严格零写盘并导出 `aos_autopack_plan`、`statvfs` 空间/权限预检 fail-soft、`flock` 并发互斥与死 PID 临时文件清理、不可变克隆只读视图零竞态挂载），将单专家 3 角色离散读收敛为精确 `1.000` 次 4K 连续读（IOPS 降 `3.0×`）。支持有界锁页直连 DMA、`PPRHOT01` 热点画像热启、低覆盖独显 Cold-CPU 协作、多主流 MoE 架构及 `NVFP4` / `F8_E4M3` 缩放专家。

### 2. 分级 KV、弹性 `-c` 尾段借用与原生块稀疏 `Streaming KV`
- **启动期联合自动落档**：统一权衡显存、专家保底、投机预留与逐层对齐/算子能力，在 `L0` 原生 / 有限 `auto q8_0` / `L2 M3-1`（GPU 原生零切图 `q4_0` / `q3_k`）/ `L3–L4 M3-2`（0 GPU 冷显存 Host `q3_ppr`/`q2_ppr` + SIMD/NEON 编解码 + 可选 `KvSpillArena` 4 KiB `O_DIRECT` 磁盘换页与 `"PSPC"` `prompt_cache` `data_spec` 持久化）间自动选档，重分页独显自动优选 `L3 M3-2` 归还 2–3 GiB 专家显存；热路径具备并发跨层共享 Exact-LRU Host Warm 池 + Prefill 末尾预热（`+8.4%..+12.6%`）、`Q8_0` 0-diff 压缩 GPU Warm Cache（`-46.9%` VRAM）与可选量化融合 Gather（`-78.1%` Warm VRAM）。
- **弹性 `-c` KV 尾段借用（`ElasticKvTail`）与原生块稀疏 `Streaming KV`**：空闲 KV 尾段按整数物理行原地借作同设备分页专家 L2 缓存（0 碎片、支持独显分页 MoE、低内存分页 UMA 与 `-np > 1 --kv-unified`）；面向原生块稀疏注意力（`Qwen4` QSA 独显单序列及 `-np > 1 --kv-unified` 多槽并发）提供 `Streaming KV`（默认 `G=4`、`CS=32K`、Pinned Staging 批上传 + GPU Scatter、`NOW/AHEAD` 异步打包流水线、支持 `draft-mtp` 与原生快照；在触发正向拐点时自动反推最大合法离散 `cs_ratio ∈ {0.50, 0.35, 0.25}`，低内存 UMA 严守纯内存护栏自动旁路）。

### 3. 统一 Pass 规划、比例化三档 UMA 余量与每实例冻结分派
- **UMA 比例化三档安全余量与跨平台细分**：以静态有效总内存 `T_eff`（Linux 容器自动遍历嵌套 `cgroup v2` 祖先链并执行宿主机/容器分域独立缩放与可用量交集防穿底，零双重扣减）为基数，按 64 MiB 对齐先加内置平台有符号偏移再按绝对上下限截断（`low 5%/2.5%/7%/92%`、`medium 8%/4%/11%/88%`、`high 12%/6%/16%/82%`，`T_eff >= 96 GiB` 省略 `pct_default`；显式 `max_pct` 语法接受 `50.0..99.5` 并在运行期强制钳制至 `<= 98.0%` 安全硬顶）。内置 5 类自动探测 UMA 平台（涵盖桌面与移动端平台偏移及移动端动态 LMKD 压力保留，枚举详情见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）+ 独立 0 漂移 `discrete_gpu` 分支（`headroom_tier_effective = "auto"`），与显示探测维度 `DisplayProbeState` 正交解耦。`[pass.guard.desktop_vram]` 提供 `headroom_tier = "auto"|"low"|"medium"|"high"`（`medium`/`high` 免授权；**`low` 档须经系统 `/etc/ppr/policy.toml`（`TrustedSystem`）或宿主 API（`TrustedHost`）授予 `allow_uma_relax = true`**，未授权 fail-soft 钳制回 `medium` 且 `recommended_r_bytes` 锚定 `Medium`/`High`，Recipe 导出严禁带出 `allow_uma_relax = true`）。
- **声明式 TOML 1.0 配置、跨平台规则与执行账本**：支持扁平 `.cfg` 与严格 TOML 1.0（`schema_version = 1`），`[[rule]]` 在加载期与运行期均开放只读静态平台事实 `facts.os` / `facts.uma_platform`（按主设备解析） / `facts.host_ram_total_mib`（受 `cgroup v2` 截断）并对枚举字面量做编译期校验，`[match].os`（`--profile-match-os`）提供预加载 fail-closed 匹配。`stage = "runtime"` 规则禁止 Pass 级 `enable`/`disable` 并在加载期直接拒收非白名单字段（运行期可写白名单严格限定为 `pass.spec.runtime_control.concurrency_gate` 与 `pass.sched.slot_batching.mixed_prefill_cap`）。统一单一共享核心库 `libppr-core.{so,dylib}` 分离模型根与上下文根所有权账本，在 `--ppr-dump-plan-json` 导出完整构建指纹、预算、缓存与实绑审计，在 `GET /ppr/v1/plan`（须开启 `--ppr-hot-switch-api=true`）导出运行期热切换视图。
- **每实例冻结分派与底层 ABI 2 算子调优**：在上下文初始化阶段一次性不可逆冻结四组 POD 策略函数表（`MoeEvictOps`、`MoeTransferOps`、`KvStreamMoveOps`、`KvWarmGatherOps`），加载终检强制核验 `Declared == Bound && frozen == true`；`[pass.backend.kernel_tuning]`（`manual-only` `G4`，禁入 `auto` 与运行期白名单）支持在同进程多上下文间独立切换 3 项 ABI 2 后端算子调优变体（`hip:rdna3_mmvq` `fix` 永驻 + `standard`/`tuned` 切换、`vulkan:inkling2_fusion` 每实例覆盖优先并仅在未绑定时兼容回退只读环境变量、`vulkan:mmid_small_batch` 零新增着色器高位标志门控），跨后端或缺失扩展 fail-closed。

### 4. 自动投机串联、轻量 EAGLE-3、三阶 KV 退让与并发治理
- **自动投机与三阶 KV 退让**：`--ppr-preset balanced|throughput` 按模型能力自动选入 `ngram-mod`、`ngram-mod,draft-mtp`（内置 NextN）、`ngram-mod,draft-eagle3`（兼容外挂 EAGLE-3 头）或 `ngram-mod,draft-simple`，区分显式 `-md`（外挂优先）与 `-hf`/`--models-dir` 自动发现 sidecar（自带 NextN 时自动让位内置 MTP）；EAGLE-3 具备前后置双层门禁、元数据驱动显存估算、未锁定自动 Draft 驻留悬崖剪枝、混合架构 `spec_ckpt` 回放与 `prompt_cache` `data_spec` 持久化；显存不足时按**三阶 KV 自动退让**（外挂 Draft → 内置 `draft-mtp` → 0-VRAM `ngram-mod` → 退让投机切入分级 KV）保障上下文可用。
- **高并发服务调度治理**：`--spec-concurrency-gate auto` 按活跃解码槽数 `S` 调控 Draft（`S=1` 全速、`S=2` 限幅 `<= 2`、`S>=3` 跳过并触发 `draft-mtp` 延迟追赶，4 并发提速 `+23.2%..+34.6%`）；`--mixed-batch-prefill-cap auto` 在存在活跃解码槽时收紧混批预填充上限，解码最长卡顿（`ITL MAX`）直降 `-69.8% ~ -73.7%`。

### 5. 编译期 `PPR_GGML_EXT` 选择器与零模型回归测试
- 六个跨平台构建脚本统一经 `scripts/ggml-ext.sh` 解析 `PPR_GGML_EXT`（仅编译期生效，生成 `build-manifest.json`）：`PPR_GGML_EXT=none` 与全部 CPU 目标严守 **`0 ggml/` diff**；5 个已核准 GPU 目标在 `ondemand` 缺省下按版本化默认表 `v1.0` 自动展开实测核准的扩展组合（全部 14 份扩展严守 **`0 ggml/include/ggml.h` diff** 并配编译期 ABI 守卫）。
- 随仓附带 6 套零模型 C++17 CTest 回归套件（`-DPPR_BUILD_TESTS=ON` / `scripts/run-tests.sh --all-sanitizers`，Normal / ASan+UBSan+LSan / TSan **18/18** 全绿）。

---

## 性能实测与对应优化开关说明

> 下表均已移除具体整机/芯片硬件型号，仅按**内存域分类与显存/内存容量**呈现；全部桌面端测试均在 `PPR_DESKTOP_VRAM_GUARD=auto` 安全护栏下完成（20 GiB 独显全程 100ms 采样显存占用严守 `< 94%` / `< 19,200 MiB`）。**注：下表右侧列出的各 GPU `PPR_GGML_EXT` 扩展均已包含在对应目标平台的 `v1.0` 默认构建表中**（默认直接构建即可启用，仅在需要严格 `0 ggml/` diff 对照基线时显式传 `PPR_GGML_EXT=none`）。完整跨平台一致性矩阵与详尽数据见 [docs/BENCHMARKS_AND_VALIDATION.md](docs/BENCHMARKS_AND_VALIDATION.md)。

### 1. Type C 独显 + 大主存（20 GiB VRAM + 96 GiB RAM，Linux ROCm HIP）

| 模型规模与场景 | Prefill (`tok/s`) | Decode (`tok/s`) | 关键收益 / 精度核验 | 对应优化开关与编译扩展（已含于默认表） |
|---|---:|---:|---|---|
| **35B-A3B QSA MoE**（29.8 GiB，内置 NextN）`4K+256` / `Q3` 多轮 | — | **`61.0`**（`nospec`） / **`82.5`**（`draft-mtp`）；`Q3` 多轮 **`+19.3%..+21.1%`** | 零双分支税；`Q3` 自动 `prefill_protect_decode_hot` 显著压降误驱逐 | 默认 `--ppr-preset balanced`（动态 `paged_floor [55%, 65%]` + $O(1)$ `freq` + 1536 MiB 护栏）+ `hip:fattn_kv_rows,hip:rdna3_mmvq` |
| **35B-A3B QSA MoE** `108K F16`（`-c 131072`） | **`800.1`** / **`810.2`**（MTP） | **`50.5`** / **`73.3`**（MTP） | 图分裂 `81 → 48/55`；4 组探针（含 917K 驱逐）**16/16 0-bit 一致**，原生快照 15/15 0-diff | **`PPR_KV_STREAMING=1`**（默认 `G=4`、`CS=32K`、内置 `NOW/AHEAD` 流水线）+ `hip:fattn_kv_rows,hip:rdna3_mmvq` |
| **35B-A3B QSA MoE** `200K Q8_0 (MTP)` / `512K Q4_0` / `-np 2 --kv-unified` | **`775.5`** / **`727.7`** | **`65.1`** / **`46.7`** | 省 **`1.8–2.7 GiB` VRAM**（专家常驻 `+12%..+21%`），`Q4_0` `+50.6%`；多槽 8K×2 零溢出且单路续跑 100% 一致 | **`PPR_KV_STREAMING=1`** + `-ctk/-ctv q8_0\|q4_0`（多槽加 `--kv-unified`）+ `hip:fattn_kv_rows,hip:rdna3_mmvq` |
| **30B-A3B MoE**（17.3 GiB）`8K` / `128K (32K ctx)` / `B1 & B4` | **`773.1`** / **`786.0`** | **`77.16`** / **`29.92`**；`B1/B4`: **`117.93 (+12.2%)`** / **`215.68 (+17.2%)`** | `128K` 借用 `1,536` 槽（`5.21 GiB`），2/2 NIAH PASS；`hip:rdna3_mmvq` B1/B4 提速且 0 竞争；三档余量对独显 0 字节漂移 | `--ppr-preset balanced`（自动分级 KV + 弹性借槽 + 自动投机）+ `hip:rdna3_mmvq` |
| **循环层 2-Role MoE**（非均衡 4 并发 `256..2048`） | — | **`90.42 agg`**（`0/0` 图重分配） | 消除变长批重分配，多槽非统一 KV `bias_indexed` `KV_max` 早退 | `PPR_EXPERTS=1` + `hip:fattn_bias_scan_mask,hip:rdna3_mmvq` |
| **80B-A3B Hybrid MoE**（45.2 GiB）`8K` / `64K` / `Q3` 长文与多轮 | `113.3` / **`822.9`** | **`68.88`**（热态） / **`12.30`**（`34K`）；`Q3` 长文 **`+62.6%`** | `34K` NIAH PASS；`Q3` 自动热保护 P95 **`-38.0%`**，多轮 **`+22.5%..+27.6%`** | `--ppr-preset balanced`（Host HS 温热缓存 + 磁盘换页并发共享 Warm + `Q3` 自动热保护） |
| **68 GiB MoE**（内置 NextN）`48K` / `53K` / `128K` | `128K`: **`38.7`**（较 `48K` **`4.25×`**） | `48K`: `6.23`；`53K AUTO`: 延迟 **`-8.5%`** | `128K` 保 `814` 槽（DRM `89.8%`）；4K AoS 侧车 IOPS 降 **`3.0×`**（`pp +7.7%`）；跨类重排热 Prefill **`11.72×`** | `--ppr-preset balanced`（三阶退让 → `L3 M3-2`）+ **`ppr-pack-aos` / `aos_cache="auto_pack"`** + `hip:kv_quant_warm` |
| **235B-A22B MoE**（133 GiB）`8K` / `36K` / `128K` | `128K`: **`18.65`** | `8K`: `1.77`；`36K AUTO`: 延迟 **`-16.7%`**（`P95 -22.1%`） | 超主存 Disk-Bound 稳跑 `128K`（保 `838` 槽、NIAH PASS），Warm VRAM 降 **`-78.1%`** | `--ppr-preset balanced`（自动 Cold-CPU + `O_DIRECT` + `L3 M3-2`）+ `common:sched,hip:async_h2d,hip:kv_quant_warm` |

### 2. 统一内存（Type B UMA）与多卡独显实测

| 硬件域与内存规格 | 模型规模与上下文 | 实测吞吐与验证结果 | 对应优化开关与编译扩展（已含于默认表） |
|---|---|---|---|
| **高带宽桌面 UMA（128 GiB & 16 GiB `cgroup v2` 容器，Linux Vulkan / HIP）** | `30B-A3B` / `35B-A3B QSA` / 循环层 2-Role MoE（单/多并发、`16K M3-2` Warm、双上下文隔离、16G 容器三档） | **Vulkan**：`30B 8K/32K/64K` `78.58 / 46.87 / 31.76 tg`；并发共享 Host Warm **`+8.4%..+12.6%`**，`vulkan:kv_quant_warm` Warm VRAM **`-78.1%`**、128-tok TG **`+27.5%`**；`35B` 4 并发门控+延迟追赶 **`+23.2%..+34.6%`**，混批 `ITL MAX` **`-69.8%`**；循环层模型每实例调优 `-np 1 +17.9%` / `-np 4 InkOnly +16.4%`（`0/0` 重分配，双上下文 16 步逐 token 一致）；**HIP**：`35B 16K Q8_0` WMMA **`PP 698.87 (+14.2%) / TG 37.63 (+32.1%)`**；`30B 16K` `hip:kv_quant_warm` **`+36.5%`**；`hip:rdna3_mmvq` 每实例切换 `30B -np 1 Standard (+10.4%)`、`-np 6 Tuned (+17.7%)`（双上下文 16 步逐 token 一致）；**16 GiB `cgroup v2` 容器**：比例余量 `high 28.85 → medium 32.10 (+11.3%) → low 34.75 (+20.5%) tg`、`memory.events` **`oom_kill=0`**，原生大内存省略 `pct_default` 零回归 | 稳态吞吐首选 **Vulkan** + `--ppr-preset balanced`（支持 `[pass.backend.kernel_tuning]` 每实例开关 `vk_inkling2_fusion` / `vk_mmid_small_batch`）；**HIP** 默认表已含全部 6 扩展并按负载并发在 `[pass.backend.kernel_tuning]` 选 `standard`/`tuned` |
| **双 16 GiB 多卡独显 + 30 GiB RAM（Linux CUDA）** | `30B` / `80B` / `235B` 多卡切层、16K `M3-2` 量化 Warm、`1×16 GiB Q3` 单流异步与热保护 | **`cuda:kv_quant_warm`** 48/48 层命中、Warm VRAM **`132 → 28.88 MiB (-78.1%)`**、TG **`34.30 → 45.63 (+33.0%)`**；并发共享 Host Warm **`17.79 → 24.01 (+35.0%)`**；单卡 `Q3` 自动启用单流异步 H2D（`+5.0%..+6.2%`）与 `prefill_protect_decode_hot`（长文 **`+12.44%`**，与双卡全常驻逐位一致）；双卡 `30B balanced` 热态 **`238.53 tg / 1,421.47 pp`**；锁页同步全词表 `151,936` logits **`byte_exact=true, max_abs_diff=0`**；双卡支持 **`320K auto`** 分级 KV | `-sm layer --ppr-preset balanced` + 默认 3 扩展（`common:sched,cuda:async_h2d,cuda:kv_quant_warm`）+ `--pinned-sync 1` |
| **桌面紧内存 UMA（16 GiB，macOS ARM64 Metal）** | 超物理内存 `30B-A3B`（17.3 GiB）与 `35B-A3B`（25.78 GiB，内置 NextN），含 `+2.5 GiB` 后台压力 | **比例三档实测（21/21 臂）**：`30B` `direct_io="auto"` `high 9.55 → medium 11.95 (+25.1%) → low 12.90 (+35.1%) tg`，`direct_io="on"` `11.40 → 12.45 (+9.2%) → low 12.90 (+13.2%) tg`（安全直达 Metal `10.666 GiB` 硬顶），`35B` `19.00~20.10 tg`；30B/35B `+2.5 GiB` 后台脏页压测全矩阵 **`swap+ = 0.0 MiB`、`pageouts <= 27`**、内存清扫延迟 `p50=0.89 / p95=4.15 ms`；`Q4a` 自动热保护 `30B` 长文 **`+19.1%..+26.9%`**；`35B`（+4K AoS）`4K` `93.84 pp / 29.78 tg`、`64K/128K Q4_0` NVMe `-46.9% / -55.8%`（全 NIAH PASS）；默认 `metal:top_k_rows` 98/98 算子通过、128K `comp` 省 `178.7 MiB`（`+145` 槽）；16 KiB 页 18/18 三模 CTest 全绿 | 默认 **macOS Metal 构建**已含 `metal:top_k_rows`（纯 Prefill 优先对照可传 `PPR_GGML_EXT=none`）；搭配 `--ppr-preset balanced` + `aos_cache="auto_pack"`（或离线 `ppr-pack-aos`），自动启用比例三档 UMA 余量、`ne02 <= 1024` 拆槽、动态 `paged_floor [55%, 65%]` 与共享内存直拷；抑页缓存设 `PPR_DIRECT_IO=on` |
| **移动端紧内存 UMA（12 GiB，Android ARM64）** | 超机身总内存 `30B-A3B Q4_K_M`（17.3 GiB）`4K` / `16K` / `32K (q4_0 KV)` | **比例三档实测（10 轮）**：`4K` 命中率 `40.12% → 49.36% (+9.24 pp) → 55.49% (+15.37 pp)`（盘读 `-15.3% ~ -25.5%`）、`32K q4_0` 命中率 `40.84% → 48.92% (+8.08 pp) → 53.16% (+12.32 pp)`（盘读 `-14.2% ~ -20.7%`），全窗口 `logcat` 核验 **`0/0` LMKD**、电池温升 `26.4 → 30.5 °C`（单臂最大 `+1.6 °C`）；`4K balanced` **`1.02 tg`**（`auto ngram-mod +70%`）与 `16K` NIAH 精确召回 | 默认 **Android Vulkan 构建**已含 `common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm`（跑 `Q4_0`/`IQ4_NL` 亦可传 `PPR_GGML_EXT=none`）；搭配 `--ppr-preset balanced`（自动 `safe_ubatch=8`、`-fa auto` 与移动端动态 LMKD 头寸；精确对照可 `-ngl 0` 走 ARM64 CPU） |
| **四平台轻量 EAGLE-3 `--spec-auto` 与三阶退让核验** | CPU / 128 GiB Vulkan UMA / 20 GiB HIP 独显 / 16 GiB Metal UMA（规范合成 EAGLE-3 头，含真实 30B / 30B Hybrid / 68G NextN 目标） | 四平台 16 项功能/负测/生命周期用例、`-ngld 0/1/2/99` 放置校准、Hybrid `spec_ckpt` 回放、`--models-dir` 自动发现让位内置 MTP / 显式 `-md` 覆盖、三阶退让（外挂 EAGLE-3 → 内置 MTP → `ngram-mod` → 退让投机）及三模 Sanitizer 全通（仅作功能/显存/生命周期验证，不声称合成权重吞吐提速） | `--ppr-preset balanced -md <eagle3.gguf>`（或 `--models-dir` / `--spec-auto auto\|on`；纯主线 `PPR_GGML_EXT=none` 即完整支持） |

### 3. 核心优化开关与场景预设速查

| 类别 | 开关 / 入口 | 作用与推荐场景 |
|---|---|---|
| **一键预设与自动投机** | `--ppr-preset balanced\|exact\|throughput`、`--spec-auto off\|auto\|on`（`llama-server` 与 `llama-cli` 均原生支持，亦可用 `PPR_PRESET=...`） | **`balanced`（推荐默认）**：自动联开 `auto` 分级 KV、弹性 KV、自动投机串联（`ngram-mod` / `draft-mtp` / 兼容 `-md` 时 `draft-eagle3` 或 `draft-simple`，超预算三阶自动退让）与专家感知微批调度；**`exact`**：同后端逐字节无损对照（关闭 Cold-CPU、有损 KV 降级与自动投机，纯 CPU 另加 `--no-repack`）；**`throughput`**：在 `balanced` 上开启锁页同步（`pinned-sync=1`） |
| **比例三档 UMA 余量与显存护栏** | `PPR_AUTO_OPT=on\|off`、`PPR_DESKTOP_VRAM_GUARD=auto\|on\|off`、`--desktop-vram-headroom-tier` / `PPR_DESKTOP_VRAM_HEADROOM_TIER=auto\|low\|medium\|high`、`PPR_DESKTOP_VRAM_MAX_PCT` | 默认 `PPR_AUTO_OPT=on` 按物理象限自动选定动态 `paged_floor`（非移动端 `Q2/Q3/Q4a` 区间 `[55%, 65%]`，`Q4b`/移动端守 `25%`）与 $O(1)$ `freq` 替换；UMA 按 `T_eff` 执行三档比例曲线（`medium` 默认 `8%/4%/11%/88%` + 平台偏移，`high` 免授权收紧，`low` 须经 `TrustedSystem`/`TrustedHost` 授予 `allow_uma_relax=true` 否则 fail-soft 回落 `medium`；独显保持 `256 MiB` 驱动底线 + `1536 MiB` 桌面头寸 0 漂移）；`max_pct` 输入范围 `50.0..99.5`，超过 `98.0` 时运行期安全硬顶自动钳位至 `98.0%` 并记录告警 |
| **声明式 TOML 1.0 与跨平台规则** | `--config <file.toml>`、`--ppr-passes`、`--ppr-dry-run --ppr-dump-plan-json`、`--profile-match-os` / `[match] os`、`[[rule]]`（`facts.os` / `facts.uma_platform` / `facts.host_ram_total_mib`） | 跨平台单一 TOML 配方按平台自动切换 `direct_io` / `aos_cache` / `io_threads` 等参数；`facts.*` 在 `load` 与 `runtime` 两阶段均只读可用并对枚举字面量执行编译期校验；`--ppr-dump-plan-json` 导出完整规划与构建审计，`GET /ppr/v1/plan`（须 `--ppr-hot-switch-api=true`）导出运行期热切换视图 |
| **高并发投机门控与混批治理** | `--spec-concurrency-gate auto\|on\|off`、`--mixed-batch-prefill-cap auto\|off\|N` | 默认 `auto`（`exact` 设 `off`）：按活跃解码槽 `S` 调控 Draft（`S>=3` 跳过并延迟追赶 `draft-mtp`，4 并发提速 `+23.2%..+34.6%`）；混批存在活跃解码槽时收紧预填充上限，解码 `ITL MAX` 降 `-69.8% ~ -73.7%` |
| **原生块稀疏 `Streaming KV`** | `PPR_KV_STREAMING=1`、`PPR_KV_STREAMING_GRANULARITY=low\|medium\|high`、`PPR_KV_STREAMING_CS_TOKENS` | 面向 `Qwen4` QSA 独显单序列及 `-np > 1 --kv-unified` 多槽 64K–512K 超长上下文（默认 `low` `G=4`、`CS=32K` + `NOW/AHEAD` 流水线，支持 `draft-mtp` 与原生快照）；UMA 与非统一多流自动旁路，与 `B2/M3`/`Elastic` 互斥 |
| **分级 / 弹性 KV 与磁盘换页** | `PPR_KV_OFFLOAD_MODE=off\|auto\|tier_a\|b1_hybrid\|b2_paged`、`PPR_KV_ELASTIC_BORROW=auto`、`PPR_KV_B3_WARM_DTYPE=auto\|q8_0\|quant_ext`、`PPR_KV_SPILL_DIRECT_IO=on` | `balanced` 自动按预算切入 `L0 / auto q8_0 / L2 M3-1 / L3–L4 M3-2` 与弹性尾段借用；支持并发跨层共享 Exact-LRU Host Warm 池与 Prefill 末尾预热；配合 `PPR_KV_DISK_DIR` + `PPR_KV_RAM_BUDGET` + `PPR_KV_DISK_BUDGET` 启用 `KvSpillArena` 磁盘换页（`O_DIRECT` + `"PSPC"` `data_spec` 落盘） |
| **4K AoS 侧车、自动打包与直连 I/O** | `ppr-pack-aos`、`PPR_AOS_CACHE=auto\|auto_pack\|off\|<path>`、`PPR_AOS_CACHE_DIR`、`PPR_DIRECT_IO=off\|on\|prefill\|auto` | 离线或启动期按需将 3 角色打包为单次 4K 读（IOPS 降 `3.0×`、`PPRAOS01 v2` 运行期逐角色 XXH64 校验）；`auto_pack` 仅在盘读分页态（`Q3`/`Q4a`/`Q4b`）配 5 道护栏自动落盘至缓存目录（`--ppr-dry-run` 零写盘、空间/权限不足 fail-soft 回退源 GGUF、已有直接复用跳过）；`PPR_DIRECT_IO` 默认 `off`（`auto-opt=on` 且模型专家超出主机可用内存时切 `auto`），macOS 抑页缓存显式设 `on` 启 `F_NOCACHE` |
| **盘读热保护与防抖微调** | `PPR_HETERO_PREFILL_PROTECT_DECODE_HOT` / TOML `[pass.moe.vram_policy]`（`prefill_protect_decode_hot`、`promo_hysteresis`、`evict_cooldown`、`promo_grace`、`max_promo_per_layer`） | `Q3`/`Q4a`/`Q4b` 盘读分页 `freq_2q` 下由 `auto` 按每设备自动开启 `prefill_protect_decode_hot`（禁止 Prefill 冲刷既有 Decode Protected 热槽，`Q1`/`Q2` 零误触，用户显式值严格优先）；防抖系数支持显式 opt-in 调优 |
| **每实例后端算子调优（ABI 2）** | TOML `[pass.backend.kernel_tuning]`（`hip_rdna3_mmvq_mode`、`vk_inkling2_fusion`、`vk_mmid_small_batch`） | `manual-only` `G4` 上下文创建期冻结（禁入 `auto` 与运行期白名单，`fix` 修复永不关闭），支持同进程多上下文独立切换后端调优变体，导出 `kernel_tuning_bindings` 并在跨后端/缺扩展时 fail-closed |
| **编译期扩展选择器（14 份）** | `PPR_GGML_EXT="default\|none\|base,fix\|..."`（编译期传入） | `PPR_GGML_EXT=none` 与 CPU 目标严守 `0 ggml/` diff；已核准 GPU 目标在 `ondemand` 缺省下按 `v1.0` 默认表自动展开扩展（全部 14 份严守 `0 ggml/include/ggml.h` diff），同时支持显式列表与分类选择并生成 `build-manifest.json` |

> 完整构建矩阵、TOML 1.0 跨平台配方模板、Dry-Run 审计命令与**按模型架构 / 量化格式 / 设备拓扑分类的优化适配指南**请参见 [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)。

---

## 项目导航

### 文档
- [编译与部署说明](docs/BUILD_AND_DEPLOY.md)：环境依赖、跨平台与 `PPR_GGML_EXT` 构建命令、`llama-server` / `llama-cli` 启动示例、声明式 TOML 1.0 配置与 Dry-Run 审计、配置速查表与模型/格式/拓扑适配指南。
- [系统架构说明](docs/ARCHITECTURE.md)：硬件内存域分类（Type A/B/C/CPU）、比例化三档 UMA 余量与 6 平台偏移模型、分级/弹性/原生稀疏 KV、自动投机与三阶退让、Pass 规划与每实例冻结分派及 `ggml-ext` 扩展边界。
- [Pass 编写规范与优化项分层绑定手册](docs/PASS_AUTHORING_AND_OPT_DISPATCH.md)：物理谓词分流、防争抢红线、每实例冻结分派（`OpsTable` / ABI 2 `KernelTuningFlag`）、新增 Pass/参数 9 触点接线清单与最小代码骨架。
- [测试与验证结果](docs/BENCHMARKS_AND_VALIDATION.md)：跨平台数值一致性（SHA-256 逐字节对比 / 0-bit 探针 / 精度门禁）、四平台比例余量实测、多架构矩阵、长上下文与并发基准及已知边界说明。
- [TOML 1.0 Pass 配方模板（14 份）](profiles/README.md)：跨平台自适应配方、10 份模型架构与并发形态通用模板及 3 份显式 Opt-In 激进优化配方。

### 目录结构
- `src/`、`include/ppr/`：按需专家加载、多级槽位池、分级与弹性 KV、自适应投机控制、微批调度、Pass 规划与规则引擎、每实例冻结分派及设备后端实现。
- `profiles/`：14 份通过 `tomllib` 与 `--ppr-dry-run` 双校验的 TOML 1.0 Pass 配方模板与索引说明（[profiles/README.md](profiles/README.md)）。
- `engine/`：上游 `llama.cpp` 核心 `0 ggml/` diff 适配补丁（`router-trace.patch`、`llama-cpu-ondemand.patch`）及 14 份可选编译期扩展 `engine/ggml-ext/`（严守 `0 ggml/include/ggml.h` diff）。
- `scripts/`：跨平台构建脚本（`build-linux-{cpu,vulkan,hip,cuda}`、`build-macos`、`build-android`）、零模型回归入口（`run-tests.sh`）、可选扩展解析脚本（`ggml-ext.sh`）与上游固定版本清单（`llama-pin.env`）。
- `tests/`：6 套零模型 C++17 CTest 回归测试（`CMakeLists.txt` + `test_*.cpp`，支持 Normal / ASan+UBSan+LSan / TSan）。
- `CMakeLists.txt`：跨平台 CMake 构建配置。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。

---

## 写在最后

闲暇时间 vibe 出来的练手项目，感谢哈基米大人和防御龙大人的神力。  
越往后做越发现，一开始的不少设想都是闭门造车，最后能真正跑通落地的，兜兜转转还是前人走过很多遍的路子。
