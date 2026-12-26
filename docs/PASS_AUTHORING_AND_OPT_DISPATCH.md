# Pass 编写规范与优化项分层绑定手册

> 本手册收口自 PPR-MoE Pass 架构全栈工程实践，既是新增或修订 Pass、参数、求解策略及底层 `ggml-ext` 扩展的**设计原则与合同参考**（§1–§3），也是可直接照单施工的**端到端工程接线与验收手册**（§4–§5 与附录 A）。

---

## 1. Pass 编写核心原则与防争抢红线

### 1.1 按物理特征分流，严禁按模型名或消费机型硬分叉

- 所有策略与能力判定必须表达为**物理或结构谓词**：路由稀疏度 $(E, K)$、是否原生块稀疏 QSA、有效微批 $ub_{\text{eff}}$、专家毛驻留率 $\rho = B_{\text{exp}} / E_{\text{tot}}$、五类物理内存象限 `Q1`–`Q4b`、`ExtCaps` 编译期真实 ABI，以及内置探测的 6 类 OS/内存管理域平台 `UmaBudgetPlatform` 与只读静态事实 `facts.os` / `facts.uma_platform` / `facts.host_ram_total_mib`。
- 禁止在 Pass 或求解器中按模型名称字符串或消费设备营销型号写特判，亦**禁止在各 Pass Schema 中堆砌 `macos_*` / `linux_*` / `android_*` 前缀参数**；跨平台差异统一通过内置物理模型偏移或声明式 `[[rule]]` 规则覆写表达。
- **`[match].os` 与 `[[rule]]` 静态事实的分工**：
  - `[match].os`（CLI `--profile-match-os`，`G6_BuildImmutable`）是预加载阶段的 **fail-closed 匹配断言**，不匹配时直接拒绝应用该配置档案（`--config-dir` 下跳过，显式 `--config`/CLI 下报错退出）；
  - `rule_field_registry()` 中的全部 27 个静态只读事实 `facts.*`（含 `facts.os`、`facts.uma_platform`、`facts.host_ram_total_mib`）均标记为 `runtime_only = false`，即**同时允许在 `stage = "load"` 与 `stage = "runtime"` 的 `when` 条件中读取**（仅 10 个 `telemetry.*` 字段为 `runtime_only = true`）；其中 `facts.host_ram_total_mib` 在 Linux `cgroup v2` 容器内自动按 `min(MemTotal, cgroup_max)` 截断，`facts.os` 与 `facts.uma_platform` 的字符串字面量在编译期强制校验合法枚举域。

### 1.2 防双向争抢与 `auto` 聚焦止悬崖

- **区分两类交互**：
  - **互斥冲突（由 `pass_composition.{hpp,cpp}` 冲突图拦截）**：同一实例内禁止同时激活的路线（例如 `kv.streaming_qsa` / `kv.tiered_m3` / `kv.elastic_tail`；`strict_exact` 与有损 KV 或 Cold-CPU）。
  - **共存资源博弈（由 `pass_joint_solver.{hpp,cpp}` 统一报价）**：同一实例内必须共存的基础维度（如专家分页池 + 胜出的单一 KV 路径 + 防悬崖的投机退让），共享同一物理池授权预算 `D`。
- **克制设计红线**：
  1. 默认 `auto` 入口与联合容量求解仅承载少量**必需共存、物理边界清晰**的核心维度，目标聚焦于**止悬崖**（不 OOM、不击穿活跃工作集 `paged_floor`、不将 Upload-Bound 反推入 Disk-Bound、不引发极低驻留抖动），不在 `auto` 中为边际局部最优叠加多层互相抢占资源的激进策略。
  2. 若某项新优化与同池既有 Pass 存在剧烈双向争抢（如低内存 UMA 下 `Streaming KV` 磁盘后备与 MoE 专家随机读争抢同一 NVMe/UFS 队列，已由双平台实测验证裁定 `NO-GO`），须实现为**独立的两路 Pass**（在冲突图中标记互斥或标为 `auto_enumerable = false`），仅由用户通过显式入口（`--ppr-passes`、`entry_pass`、`manual` 或 TOML 配方）按需指定。

### 1.3 不可违背的既有边界

- **用户显式意图优先**：自动决策严格让位于 `ValueIntentState::ExplicitValue`（包括显式 `-md` / `DraftSourceKind::ExplicitExternalPath`、`--spec-type`、`paged_floor_pct`、KV 路径与异步硬锁）；`entry_mode = "manual"` 严禁暗中附加或改写可选 Pass；`strict_exact` 严禁破例。
- **运行期规则收紧不变**：`stage = "load"` 支持完整 `enable` / `disable` / `[rule.set.*]`；`stage = "runtime"` 严禁 Pass 级 `enable` / `disable`（加载期直拒 `rule_runtime_pass_toggle_forbidden`），且写目标严格受限于运行期白名单（当前仅 `pass.spec.runtime_control.concurrency_gate` 与 `pass.sched.slot_batching.mixed_prefill_cap`），运行期热切换保持零堆分配与不可变指纹。

### 1.4 物理/OS 内置模型与安全余量信任边界

- **正交维度解耦**：`UmaBudgetPlatform`（OS/内存管理域）与 `DisplayProbeState`（`Active` / `ConfirmedHeadless` / `Unknown`）严格正交，禁止在平台枚举中混入显示状态。
- **6 类平台与保守并集序**：
  - 5 类 UMA 平台在多设备同物理池合并时遵循严格保守序：**`AndroidMobileUma > WindowsDesktopUma > OtherUma > LinuxDesktopUma > AppleSiliconUma`**（保留 `DesktopUma = LinuxDesktopUma` 源码兼容别名），`headroom_tier` 遵循最严并集序 **`High > Medium > Low`**；
  - **`DiscreteGpu`** 为独立零漂移分支，不套用 UMA 比例曲线，`tier_formula_version = "discrete_gpu"` 且 `headroom_tier_effective = "auto"`；
  - 宿主机物理域与 Linux `cgroup v2`（含嵌套祖先层级 `cgroup_v2_levels`）各自独立计算比例余量、百分比增量上限与 post-model 保护底线（`host_reserved_floor_bytes` 与 `cgroup_reserved_floor_bytes` 分离），再取交集。
- **`headroom_tier` 信任门禁与防洗白 5 条合同**：
  1. `auto` 解析为 `medium`，`medium` 与 `high` 免授权直接生效；
  2. `low` 档必须经 `TrustedSystem`（POSIX `/etc/ppr/policy.toml` 无软链/root-only；Windows `<SysDrive>\ProgramData\ppr\policy.toml` 管理员 ACL）或 `TrustedHost`（`ppr::set_process_trusted_host_policy_files()`）授予 `allow_uma_relax = true`；
  3. 未授权请求 `low`（含容量未知场景）必须 fail-soft 钳制回 `medium` 并记录 `uma_headroom_tier_low_blocked_by_policy`，且多设备合并回落时严禁残留矛盾的 `uma_headroom_tier_low_applied` 告警；
  4. `recommended_r_bytes` 始终锚定 `Medium`（请求 `High` 收紧时锚定 `High`），禁止因授权放宽而抬高审计基准；
  5. `export_editable_recipe_toml()` 允许保留 `headroom_tier`，但**严禁导出 `allow_uma_relax = true` 或 `allow_headless_override = true`**，确保配方跨主机复用不洗白权限。

---

## 2. 三层职责划分、元数据速查与扩展准入（`base` / `fix` / `tuning`）

| 层级 | 所在位置与核心 C++ 符号 | 唯一职责 | 严禁越界 |
|---|---|---|---|
| **底层实现层（编译期确定）** | `engine/ggml-ext/`（14 份扩展，严守 `0 ggml/include/ggml.h` diff + ABI `#error` 守卫） | 提供安全、解耦的原子算子、传输与修复实现；核心补丁与 `PPR_GGML_EXT=none` 严守 `0 ggml/` diff | 不写业务调度策略、不读 TOML/CLI、不私自做跨模型启发式开关 |
| **中层接口与账本层** | `OpBridge` / `ExtCaps`（`ggml_ext_bridge.hpp`）、`action_contracts.{hpp,cpp}`、`execution_ledger.{hpp,cpp}`（`ModelRootOwnershipLedger`、`verify_alloc_roots_and_views`、`verify_binding_contracts`、`verify_capability_receipts`）、`runtime_coordinator.{hpp,cpp}`（`RouterPoolAdmissionCoordinator`、`ScopedContextAttemptBinding`） | 报告真实编译/设备/ABI 能力、统一物理池根/视图计费、执行硬锁与安全点检查、维护每实例状态与回执 | 不替代上层决定收益排序、不伪造实绑回执、不引入进程全局可变策略状态 |
| **上层 Pass 与求解层** | `pass_registry.{hpp,cpp}`、`pass_composition.{hpp,cpp}`（`builtin_pass_dependency_edges`、`validate_and_expand_dependency_graph`、`capability_provider_catalog`、`evaluate_candidate_capabilities`）、`pass_joint_solver.{hpp,cpp}`（`JointCapacityInput`/`JointCapacityPlan`）、`pass_planner.{hpp,cpp}`（`PlanSession`、`ConflictValidator`）、`rule_engine.{hpp,cpp}`（`RuntimeRuleEvaluator`、`evaluate_load_stage_rules`） | 按物理特征与授权预算选择入口、展开依赖/冲突、排序候选并声明本实例选用的能力与变体 | 不触发真实资源分配、不绕过安全检查或硬顶预算、不直接触碰上游私有布局 |

### 2.1 Pass 元数据枚举速查（区分 `PassPhase` 与执行规划阶段）

| 枚举类型（`include/ppr/pass_registry.hpp`） | 合法值与语义 |
|---|---|
| **`PassClass`**（3 级） | `Foundation = 1`（底座安全/护栏） · `AbstractDimensional = 2`（通用物理谓词策略） · `Specialized = 3`（专用/架构特定策略） |
| **`PassPhase`**（静态编排序，6 级） | `Phase0_Meta`（入口/预设） → `Phase1_Guard`（护栏/兼容） → `Phase2_Capacity`（联合容量） → `Phase3_SubStrategy`（子策略/调优） → `Phase4_Scheduling`（调度） → `Phase5_Verify`（校验） |
| **`MutabilityGranularity`**（安全点，7 级） | `G0_TokenStep`（单步 token 边界） · `G1_BatchBoundary`（微批边界，运行期安全点） · `G2_RequestBoundary`（请求边界） · `G3_SlotBoundary`（槽位空闲边界） · `G4_ContextReload`（重建 `llama_context`） · `G5_ModelReload`（重载模型权重） · `G6_BuildImmutable`（编译期或启动不可变） |

> **术语消歧**：`PassPhase`（`Phase0_Meta..Phase5_Verify`）描述 Pass 在静态拓扑中的编排顺序；后文 §3.3 的 **规划生命周期 Phase 2–5** 描述单次会话从报价（Phase 2）→ 裁决（Phase 3）→ 绑定冻结（Phase 4）→ 实绑终检发布（Phase 5）的执行生命周期，两者含义不同，编写日志与文档时须明确上下文。

### 2.2 按扩展用途划分 Pass 控制权

| 类别 | 定位与示例 | 是否交由 Pass 开关控制 |
|---|---|---|
| **`fix`（正确性/兼容性修复）** | 如 `vulkan:adreno_q4k`、`hip:rdna3_mmvq` 中的 `nrows_x` 越界/VGPR 竞争修复 | **严禁交由 Pass 关闭**。编入二进制即无条件生效；未编入且触及不安全路径时必须按能力裁决 fail-closed 拒执行或显式告警。 |
| **`base`（基础能力机制）** | 如 `common:sched`、`{hip,cuda,vulkan}:async_h2d`、`{hip,cuda,vulkan}:kv_quant_warm`、`metal:top_k_rows` | **由 Pass 按负载象限和能力裁决声明是否使用**；缺能力时显式硬锁区分 `capability_missing_g6_rebuild_required` 与 `capability_device_inapplicable`，未锁定时优雅降级。 |
| **`tuning`（性能调优实现）** | 如 `vulkan:inkling2_fusion`、`vulkan:mmid_small_batch`、`hip:rdna3_mmvq` 的高 `rows_per_block` 变体 | 跨代表模型普遍正收益且无回归时保持单一路径默认启用；一旦出现跨模型快慢权衡，须按 §3 抽象为每实例可声明变体，并确保 `fix` 与 `tuning` 物理分离。 |

---

## 3. 每实例冻结绑定设计（Per-Instance Dispatch）

### 3.1 核心铁律：每实例冻结，严禁进程全局可变函数表

在 `llama-server` Router 模式或直接 C API 多上下文并发场景下，同一进程可能同时承载不同模型与不同配置。因此，策略函数指针表与后端调优位掩码**必须归属单个推理实例（`llama_context` / 实例绑定对象）并在初始化期一次性冻结**，严禁使用进程级全局可变函数指针表或在运行期修改全局环境变量切换算子链路。

### 3.2 两种标准落地形态

1. **PPR 自有中/上层链路 → Per-Instance `OpsTable`（[instance_dispatch.hpp](../include/ppr/instance_dispatch.hpp)，`0 ggml/` diff）**：
   - 四组零堆分配 POD 策略表（**四组均支持 `"mock"` 单测注入**）：
     - `MoeEvictOps`（每设备 `DeviceState` 冻结：`lru` / `freq_2q` / `none` / `mock`）；
     - `MoeTransferOps`（每实例 `HeteroExperts` 冻结：`sync_ordinary` / `single_stream_async_h2d` / `dual_branch_ordinary_add` / `dual_branch_sched_skip` / `mock`）；
     - `KvStreamMoveOps`（每实例 `StreamingKvPool` 冻结：`packed_h2d_gpu_scatter` / `direct_merged_copy` / `metal_shared_direct` / `disabled` / `mock`）；
     - `KvWarmGatherOps`（每实例 `KvPagedPool` 冻结：`warm_none` / `warm_host_s2a` / `warm_gpu_f16_q8_lag1` / `warm_gpu_quant_ext_fused` / `mock`）。
   - Phase 4 初始化期注册一次并调用不可逆 `InstanceDispatchTable::freeze()`（冻结后二次变更直接 fail-closed 返回 `false`），热路径直接经函数指针表调用并在 Phase 5 导出 `instance_ops_bindings`。
2. **底层 `ggml-ext` 后端算子 → Per-Instance `KernelTuningFlag` 位掩码 + 最小分叉点（ABI 2，`0 ggml/include/ggml.h` diff）**：
   - 严禁将上游数百行宿主函数整份复制为两套维护；
   - 通过 `enum KernelTuningFlag : std::uint32_t`（`include/ppr/instance_dispatch.hpp`）、`DeclaredInstanceDispatch::kernel_tuning_flags` / `kernel_tuning_flags_enforced`、`InstanceDispatchTable::bind_kernel_tuning_flags()` 与 `BoundInstanceDispatchReceipt::kernel_tuning_bound_flags` 串联，由 [ggml_ext_bridge.hpp](../include/ppr/ggml_ext_bridge.hpp) 的 `OpBridge::bind_backend_tuning()` / `query_backend_tuning()` 与 `manual-only` `G4` Pass `[pass.backend.kernel_tuning]` 对接，导出 `kernel_tuning_bindings` 审计回执：
     - **`hip:rdna3_mmvq`（ABI 2）**：`Q4_K`/`Q5_K` `scales32` 与 `nrows_x`/`kbx_row_off` `fix` 无条件常驻不可关闭；`tuning` 仅按每上下文 `ctx.ppr_rdna3_mmvq_tuning_flags` 在 Host `max_batch` 与 2 项静态核发射表 `kLaunchers[2]`（`[Standard, Tuned]`）间分派；
     - **`vulkan:inkling2_fusion`（ABI 2）**：在 `ggml_backend_vk_context` 维护每实例 `ppr_inkling2_fusion_override`（默认 `-1`；显式绑定 `0/1` 时优先覆盖，仅在未绑定 `-1` 时兼容回退只读环境变量 `GGML_VK_DISABLE_INKLING2_FUSION`）；
     - **`vulkan:mmid_small_batch`（ABI 2）**：在独立私有头 `ggml-vulkan-ppr-mmid.h` 暴露接口（与 `inkling2-fusion.patch` 零冲突），经 `MAT_VEC_FUSION_FLAGS_PPR_COALESCED_MMID = 0x10000` 高位标志实现零新增着色器的每实例开关。

### 3.3 规划生命周期 Phase 2 → Phase 5 接线合同与去重键不变式

1. **Phase 2（只读报价）**：仅查询编译期 `ExtCaps` 与设备能力，禁止触发分配、写盘或虚构缺席能力的收益。
2. **Phase 3（能力与冲突裁决）**：经 `pass_composition.{hpp,cpp}` 与 `ConflictValidator` 确认本实例 Pass 集合、依赖、`DeclaredInstanceDispatch` 与 `kernel_tuning_flags` 声明，生成确定性 `execution_dedup_key`：
   - 除基础模式字段外，当前 `build_execution_dedup_key()`（`src/pass_planner.cpp`）确定性拼接 `|pfloor=`（5% 桶化保底）、`|devlocks=`（按 `stable_device_id` 排序的逐卡常驻/分页层数）、`|ktune=`（`kernel_tuning_flags`）与 `|htier=p<pool_id>:<tier>`（按 `mem_pool_id` 排序的每个物理池最终生效档位）；
   - **纳入准则**：凡会改变物理分配、缓存形态、算子变体或安全预算档位的新增字段，必须按稳定标识（`stable_device_id` / `mem_pool_id`，严禁依赖逻辑设备下标）排序纳入 `execution_dedup_key`，防止同会话重试误去重不同配置。
3. **Phase 4（每实例冻结绑定）**：一次性冻结 `InstanceDispatchTable` 并经 `OpBridge::bind_backend_tuning()` 写入各 GPU 后端上下文；失败按试次清理并释放独有资源，零跨实例污染。
4. **Phase 5（实绑回执终检）**：采集实际绑定的 `BoundInstanceDispatchReceipt` 与 `OpBridge::query_backend_tuning()` 多卡一致性回读写入 `PostLoadLedger`，经 `verify_instance_dispatch_receipt()`（`src/instance_dispatch.cpp`）核验：
   - `frozen == true`、非通配精确声明与实绑一致、通配声明（`auto` / `auto_async_h2d` / `auto_streaming`）落入合法实现集合、全常驻旁路合法性（`all_devices_resident && bound ∈ {sync_ordinary, none}`）、逐卡 `per_device_evict_bound` 与 `DeviceMoEReceipt::effective_vram_policy` 一致、以及 `kernel_tuning_bound_flags` 符合声明；全部通过后方发布 `model_load_epoch`。

---

## 4. 新增 Pass / 新增参数 / 新增 `ggml-ext` 端到端工程接线清单

### 4.1 新增 Pass 或参数的 9 个必检触点

新增任何 Pass 或配置参数时，必须按以下 9 个触点逐项核对，否则会在编译、合同自检或静态门禁中 fail-closed 拦截：

| # | 触点文件 | 必改事项与自动化门禁约束 |
|---|---|---|
| 1 | `include/ppr/pass_registry.hpp`<br>`src/pass_registry.cpp` | 新增 Pass：向 `PassId`（`Count` 前）与 `pass_id_name()` 注册，在 `pass_registry()` 添加 `PassDescriptor`（`PassClass`、`PassPhase`、`MutabilityGranularity`、`is_meta_pass`、`is_non_bypassable_core`、`participates_in_auto`、`preferred_rank`）。新增参数：在对应 `PassDescriptor::params`（或 `match`/`plan`/`obs.telemetry` schema）登记 `PassParamSchema`，显式核对 `auto_enumerable`（默认 `false` = `manual-only`）；如需支持 `.cfg`/环境变量，同步登记 `legacy_alias_table()`。 |
| 2 | `src/action_contracts.cpp` | 为每个已注册字段添加完整 8 维度 `FieldContractBinding`；`verify_action_contract_coverage()` 强检 `pass_fields_bound == pass_fields_registered` 与 `legacy_g_grade == schema.max_mutability`。**运行期白名单硬锁**：`whitelisted_runtime_fields == 2u`，非白名单字段设 `external_writable_whitelist = false`；确需扩充运行期白名单须同步修改 `rule_engine.{hpp,cpp}`（`CompiledRuntimeFieldKind` / `compile_runtime_rule_patch`）与 `hot_switch_controller.cpp`。 |
| 3 | `include/ppr/runtime_config.hpp`<br>`src/runtime_config.cpp`<br>`src/execution_facts.cpp` | **严禁在核心源码中散落 `std::getenv("PPR_*")`**，新环境变量统一收口至 `runtime_config.cpp`；区分仅配置文件解析（`RuntimeOptions::parse_option()`）与 `llama-server`/`llama-cli` 共享 CLI 解析（`preprocess_ppr_cli_args()` + 重复异值 `cli_same_tier_conflict` 校验 + `router_passthrough` + `ppr_cli_usage_text()`），并同步维护 `ResolvedRuntimeConfig`、`Sources`、`merge_runtime_options()`、`to_options()`、`write_json()`。 |
| 4 | `src/toml_config.cpp`<br>`src/hot_switch_controller.cpp` | 更新 `merge_config_layers()`、`build_requested_config_from_legacy_layers()` 及设备子表映射；维护 `export_editable_recipe_toml()`（仅导出 CLI+配置文件、`<= 16 KiB`、**严禁导出 `allow_uma_relax=true` / `allow_headless_override=true`**、钳位 `max_pct <= 98.0`）；在 `export_plan_audit_json()` 导出离线/启动审计字段，若需暴露至运行期 HTTP `GET /ppr/v1/plan` 则同步更新 `HotSwitchPlanView` 与 `serialize_plan_view_json()`。 |
| 5 | `src/pass_composition.cpp` | 在 `builtin_pass_dependency_edges()` 声明 `Required`/`Conditional`/`OptionalComposition`/`HardConflict`/`SoftConflict`（严禁与 `is_non_bypassable_core` 声明 `HardConflict`）；若依赖编译期 `ggml-ext`，登记 `capability_provider_catalog()` 并在 `evaluate_candidate_capabilities()` 走 `arbitrate_capability_demand()`。 |
| 6 | `src/rule_engine.cpp` | 新增 `PassId` 时检查 `stage="load"` 显式锁分支；新增静态只读事实时更新 `RuleFieldKind`、`rule_field_registry()`（`runtime_only = false`）、求值 `switch` 及枚举字面量编译期校验。 |
| 7 | `src/pass_joint_solver.cpp`<br>`src/pass_planner.cpp`<br>`include/ppr/instance_dispatch.hpp` | 接入联合容量求解、`build_execution_dedup_key()`、Phase 4 `InstanceDispatchTable` / `OpBridge::bind_backend_tuning()` 冻结，以及 Phase 5 `PostLoadLedger` + `verify_instance_dispatch_receipt()` 终检。 |
| 8 | [BUILD_AND_DEPLOY.md](BUILD_AND_DEPLOY.md) 与 [profiles/README.md](../profiles/README.md) | 同步更新配置速查表、TOML 键说明及受影响的示例配方模板。 |
| 9 | `CMakeLists.txt`<br>`scripts/run-tests.sh`<br>头文件 X11 `None` 护栏 | 新增 `.cpp` 必须同步加入 `CMakeLists.txt`（`ppr-source-obj`）**和** `scripts/run-tests.sh` 的 Sanitizer 源文件表；新头文件若定义含 `None` 枚举值的 `enum class`，必须加标准 `#ifdef None / #pragma push_macro("None") / #undef None ... #pragma pop_macro("None")` 护栏。 |

### 4.2 新增 `ggml-ext` 扩展的 7 文件联动清单

全部 6 个构建脚本统一调用 `scripts/ggml-ext.sh`。若需新增底层 `ggml-ext` 扩展，须同步更新以下 7 处（严守 `0 ggml/include/ggml.h` diff 与 ABI `#error` 守卫）：

| # | 文件 | 职责 |
|---|---|---|
| 1 | `engine/ggml-ext/<scope>/<name>.patch` | 极薄单后端或通用调度补丁（含 `#ifndef PPR_GGML_EXT_*_ABI` 守卫） |
| 2 | `scripts/ggml-ext.sh` | 扩展注册表、分类（`base`/`fix`/`tuning`）、版本化默认表与 CMake flag 映射 |
| 3 | `CMakeLists.txt` | `option(...)`、依赖守卫与 `PPR_GGML_EXT_*` 编译宏注入 |
| 4 | `include/ppr/ggml_ext_bridge.hpp` | `ExtCaps` 实值 ABI / `abi_min_required` 与 `OpBridge` 能力声明 |
| 5 | `src/ggml_ext_bridge.cpp` | 编译期 ABI 采样、后端查询/绑定实现与审计摘要 |
| 6 | `scripts/run-tests.sh` | Sanitizer 独立编译命令的 `PPR_GGML_EXT_*` 宏透传 |
| 7 | `src/pass_composition.cpp` | `capability_provider_catalog()` 能力提供者登记 |

---

## 5. 新增 / 修订 Pass 与优化项验收清单

1. **严格单变量归因**：
   - 测上层 Pass / 求解策略：固定同一份二进制与同一 `build-manifest.json`，仅变更策略参数对照 A/B；
   - 测底层 `ggml-ext` 扩展/变体：固定同一份上层策略与输入，对照 `none`、`base,fix`、`default` 或单变体开关；
   - 共享算子 `tuning` 须跨至少两类代表模型证实无回归，否则降级为 Pass 按物理特征显式声明或拒绝进入默认表。
2. **Class 2 策略反哺主线 `auto` 的 5 条硬门禁与外置激进配方边界**：
   - 任何从实机参数扫描反哺回主线 `auto` 的策略调整，必须同时满足：① 目标象限下跨至少 2 类模型架构取得显著正收益（平均 TG `>= +2.5%` 或盘读/驱逐率净降 `>= 10%` 且 TG 零退化）；② 全部正/反对照组无任一组单点退化超过 `-1.0%`；③ 零系统安全副作用（DRM 峰值红线、移动端 `0 lmkd` 且温升可控、桌面 UMA `pageouts` 无异常抬升）；④ 完全可用纯 Class 2 物理谓词表达（零模型名/机型名硬编码，用户显式键严格优先，多卡按每设备独立求值）；⑤ **凡涉及放宽内存保留头寸（`allow_uma_relax`、下调 `uma_reserve`、抬高 `max_pct` 或使用 `headroom_tier = "low"` 压缩 OS 余量）的激进组合永久禁止进入默认 `auto`**，仅以显式 opt-in 配置（参见 [profiles/](../profiles/README.md)）配合 `TrustedSystem` / `TrustedHost` 受信任策略形态提供。
3. **工程与质量红线**：
   - 核心补丁与 `PPR_GGML_EXT=none` 严守 `0 ggml/` diff，`engine/ggml-ext/` 严守 `0 ggml/include/ggml.h` diff；
   - 通过 `-Wall -Wextra -Werror` 与 `scripts/run-tests.sh --all-sanitizers` 三模检查（Normal / ASan+UBSan+LSan / TSan）；所有新增或修订的 `.toml` 模板必须通过 Python `tomllib` 解析与 `--ppr-dry-run` 双校验；`src/` 与 `include/ppr/` 注释保持中性职责描述。

---

## 附录 A：最小新增 `G4` `manual-only` 参数端到端代码骨架

以下 4 段最小片段示范向既有 Pass 新增一个 `G4_ContextReload`、`manual-only`（不入 `auto`、不入运行期白名单）字符串参数 `example_mode`：

```cpp
// 1) src/pass_registry.cpp — 在目标 PassDescriptor::params 中注册
make_str_param("example_mode",
               MutabilityGranularity::G4_ContextReload,
               ParamVisibility::Standard,
               "auto", {"auto", "fast", "safe"},
               /*auto_enumerable=*/false)

// 2) src/action_contracts.cpp — 在 field_contract_bindings() 中补齐 8 维合同
FieldContractBinding{
    "pass.example.example_mode",
    MutabilityGranularity::G4_ContextReload,
    /*external_writable_whitelist=*/false,
    "example.example_mode", "validate_example_mode",
    "apply_on_context_reload", "rollback_context_attempt",
    "verify_example_mode_receipt", "audit_example_mode"
}

// 3) src/pass_planner.cpp — 在 build_execution_dedup_key() 中纳入稳定维度
if (!candidate.planned_example_mode.empty() && candidate.planned_example_mode != "auto") {
    key += "|exmode=" + candidate.planned_example_mode;
}

// 4) src/toml_config.cpp — 在 export_plan_audit_json() 中导出只读审计字段
os << ",\"planned_example_mode\":\"" << json_escape(candidate->planned_example_mode) << "\"";
```
