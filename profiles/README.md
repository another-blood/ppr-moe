# PPR-MoE TOML 1.0 Pass 配方模板索引

本目录提供 **14 份**已通过严格 TOML 1.0 语法（`tomllib`）与引擎 `--ppr-dry-run` 双校验的 Pass 配置模板，均采用 `schema_version = 1`，不绑定具体模型名或机器路径，可直接配合 `--config <profile.toml>` 传给 `llama-server` 或 `llama-cli` 使用。

> 关于 TOML 1.0 配置优先级、跨平台 `[[rule]]` 语法与 `--ppr-dry-run --ppr-dump-plan-json` 审计用法，请参阅 [编译与部署说明 §5](../docs/BUILD_AND_DEPLOY.md#5-声明式-toml-10-配置跨平台规则与-dry-run-审计)；关于编写自定义 Pass 与新增配置项，请参阅 [Pass 编写规范与优化项分层绑定手册](../docs/PASS_AUTHORING_AND_OPT_DISPATCH.md)。

---

## 1. 跨平台自适应配方（推荐起点，1 份）

| 模板文件 | 适用场景 | 关键能力与安全边界 |
|---|---|---|
| [xplat-uma-headroom-and-io.toml](xplat-uma-headroom-and-io.toml) | 全平台默认起点（Linux 桌面/容器、macOS 桌面 UMA、Android 移动 UMA、独显） | 使用默认 `headroom_tier = "medium"` 比例化余量，经 `[[rule]]` 读取 `facts.os` / `facts.uma_platform` / `facts.host_ram_total_mib` 自动按平台配置 `direct_io`、`aos_cache = "auto_pack"` 与 `io_threads`；不含特权放宽键，普通用户可直接安全使用 |

---

## 2. 按模型架构与并发形态分类的通用配方（10 份）

| 分级 | 模板文件 | 目标架构 / 负载特征 | 说明 |
|---|---|---|---|
| **常规基线** | [A01-gqa-dense-or-moe-baseline.toml](A01-gqa-dense-or-moe-baseline.toml) | 常规 GQA Dense / MoE（Type A / B / C） | 基于 `balanced` 预设与运行时物理象限自动选档 |
| **高并发投机** | [A02-sparse-moe-concurrent-spec.toml](A02-sparse-moe-concurrent-spec.toml) | 高稀疏 MoE（$E \ge 32$）+ 多并发（`-np > 1`）+ 投机解码 | 启用并发自适应投机门控、自适应投机步长与专家感知微批调度 |
| **多模态安全** | [A03-multimodal-serving-safe.toml](A03-multimodal-serving-safe.toml) | 多模态（VL / Omni / `mmproj`）在线服务 | 默认精确原生 KV，禁用不兼容近似冷池与混批 prefill 截断 |
| **QSA + MTP** | [B01-qsa-recurrent-mtp-hybrid.toml](B01-qsa-recurrent-mtp-hybrid.toml) | 原生块稀疏注意力（QSA）+ 循环状态层 + 内置 MTP | 独显长上下文优先 `kv.streaming_qsa` + 内置 MTP，显式排除 `tiered_m3` / `elastic_tail` |
| **循环物理层** | [B02-looped-weights-swa-moe.toml](B02-looped-weights-swa-moe.toml) | 循环物理权重（Looped Transformer）+ 滑窗（SWA）+ MoE 分页 | 物理权重共享建池、展开逻辑槽独立计费，默认精确原生 KV |
| **大查表分页** | [B03-ple-engram-typec-paged-moe.toml](B03-ple-engram-typec-paged-moe.toml) | 超大按需查表（PLE / Engram）+ Type C 分页 MoE | 4 桶物理非专家分桶隔离 Host 查表，配 `aos_cache` / `direct_io` 与 `hs_warmer` |
| **三混合骨架** | [C01-hybrid-full-swa-ssm-or-dual-state.toml](C01-hybrid-full-swa-ssm-or-dual-state.toml) | 全量 + 滑窗 + SSM 三混合 / 同层双状态 | 安全精确原生透传骨架，显式禁用未验跨状态近似路径 |
| **MLA / DSA** | [C02-mla-dsa-and-compressed-kv.toml](C02-mla-dsa-and-compressed-kv.toml) | MLA + MoE / DSA 稀疏索引 / 多压缩比注意力 | 保留原生精确 MLA 与索引缓存，显式禁止误用 `kv.streaming_qsa` |
| **共享 KV 源** | [C03-shared-kv-source-layers.toml](C03-shared-kv-source-layers.toml) | 跨层共享 KV 源层（YOCO / CLA） | 保留原生精确共享 KV，禁用未验分级冷池与弹性尾段 |
| **扩散 MoE** | [C04-noncausal-diffusion-moe.toml](C04-noncausal-diffusion-moe.toml) | 非因果扩散模型 + MoE | 默认禁用自回归 KV 缓存与投机路径，提供安全直通骨架 |

---

## 3. 显式 Opt-In 激进优化配方（3 份，严禁放入自动加载目录）

> **安全边界提醒**：以下 3 份配方涉及放宽 OS 内存保留头寸（`max_pct` / `uma_reserve`），**永久不进入默认 `auto`**。普通用户配置无法自授 `allow_uma_relax = true`——在未配置受信任策略时，引擎会自动 fail-soft 钳制回默认安全预算；仅在管理员或宿主显式授权后，方可在硬顶 `H_eff` 以内释放额外池空间。

| 模板文件 | 适用场景 | 放宽策略与配套护栏 |
|---|---|---|
| [optin-typeb-low-uma-m2-aggressive.toml](optin-typeb-low-uma-m2-aggressive.toml) | 16 GiB macOS ARM64 紧内存 UMA | `max_pct = 92.0`、`uma_reserve = "1536MiB"`，强制配合 `direct_io = "on"`（`F_NOCACHE`）+ `aos_cache = "auto_pack"` + `prefill_protect_decode_hot = true`（严守 Metal 工作集上限） |
| [optin-typeb-low-uma-android-aggressive.toml](optin-typeb-low-uma-android-aggressive.toml) | 12 GiB Android 移动端紧内存 UMA | `max_pct = 86.0`、`uma_reserve = "1GiB"`、`io_threads = 6`，配合 `direct_io = "on"` + `aos_cache = "auto_pack"` + `prefill_protect_decode_hot = true`（须同传 `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` 与 `-ub 8`，严守 `0 lmkd`） |
| [optin-typec-tight-q3-disk-aggressive.toml](optin-typec-tight-q3-disk-aggressive.toml) | 紧 VRAM / 紧 Host 独显 Disk-Bound（`Q3`） | `max_pct = 94.0`（仍严守 `driver_floor` 与显示器激活保护）、`direct_io = "on"`、`aos_cache = "auto_pack"`、`prefill_protect_decode_hot = true`、偏好零显存 `ngram-mod` |

### 受信任策略授权方式（仅激进 UMA 放宽或 `headroom_tier = "low"` 需要）

1. **Linux / macOS 系统级策略（`TrustedSystem`）**：由 root 创建无软链文件 `/etc/ppr/policy.toml`（权限 `0644`）：
   ```toml
   schema_version = 1

   [pass.guard.desktop_vram]
   allow_uma_relax = true
   ```
2. **Windows 系统级策略（`TrustedSystem`）**：由管理员创建受 ACL 保护的 `<SysDrive>\ProgramData\ppr\policy.toml`（同上内容）。
3. **非 root 嵌入式/移动端宿主（`TrustedHost`）**：由宿主程序经 C++ 公开接口 `ppr::set_process_trusted_host_policy_files({ "<policy.toml>" })` 显式传入。

---

## 4. 快速预检（Dry-Run）

```bash
BIN=./build/vulkan/ondemand/cmake/bin
LD_LIBRARY_PATH="$BIN" PPR_EXPERTS=1 \
  "$BIN/llama-cli" -m /path/to/model.gguf -ngl 99 -c 4096 \
  --config profiles/xplat-uma-headroom-and-io.toml \
  --ppr-dry-run --ppr-dump-plan-json /tmp/ppr_plan.json
```
