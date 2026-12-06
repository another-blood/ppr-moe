# PPR-MoE

面向 MoE 模型的 `llama.cpp` 专家粒度权重管理增强扩展。基于上游 `llama.cpp`（当前基线 `b12992`）构建，支持以 `PPR_EXPERTS=1 -fit off` 直接接入 `llama-server` 与 `llama-cli`，覆盖 Linux（CPU / Vulkan / HIP / CUDA）、macOS Apple Silicon（Metal / CPU）与 Android（CPU / Vulkan）。

---

## 项目导航

### 文档
- [编译与部署说明](docs/BUILD_AND_DEPLOY.md)：环境依赖、跨平台构建命令、`llama-server` / `llama-cli` / `ppr-replay` 启动示例与环境变量速查。
- [系统架构说明](docs/ARCHITECTURE.md)：硬件内存域分类（Type A/B/C/CPU）、引擎适配机制、专家粒度分页与多级缓存治理、异构 Cold-CPU 协作、预测预取与分层扩展边界。
- [测试与验证结果](docs/BENCHMARKS_AND_VALIDATION.md)：跨平台数值一致性（SHA-256 逐字节对比 / 精度门禁）、多架构矩阵与典型硬件配置实测吞吐。

### 目录结构
- `src/`、`include/ppr/`：按需专家加载、多级槽位池、设备后端抽象、异构执行器、预测器与运行时配置实现。
- `engine/`：上游 `llama.cpp` 适配补丁（`router-trace.patch`、`llama-cpu-ondemand.patch`）。
- `scripts/`：跨平台构建脚本（`build-linux-{cpu,vulkan,hip,cuda}`、`build-macos`、`build-android`）与上游固定版本清单（`llama-pin.env`）。
- `CMakeLists.txt`：跨平台 CMake 构建配置。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
