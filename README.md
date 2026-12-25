<p align="center">
  <img src="./assets/brand/veritrace-open-banner.svg" alt="VeriTrace Open" width="100%" />
</p>

# VeriTrace

> **多模态 AI 内容取证开源编排引擎（Open-Core）** — 零编译、多平台、开箱即用，输出「硬证据 + 软概率 + 可解释性报告」。

## 核心定位

VeriTrace 不将用户锁死在单一检测模型或重型 PyTorch/CUDA 环境中，而是通过**控制面与推理面解耦**的分层漏斗架构（`L0 -> L1 -> L2`），统一编排文本、图像与视频的内容取证流程：

- **L0 硬取证（毫秒级 / 零算力）**：C2PA 数字签名校验（WASM/预编译绑定）、EXIF / PNG Chunk 元数据解析（`exifr`）、视频容器指纹（`ffprobe`）。
- **L1 轻量模型（秒级 / ONNX Runtime）**：离线导出的 FP16/INT8 ONNX 模型，自动适配 CUDA / CoreML / DirectML / CPU，结合静态 `ffmpeg` 实现视频关键帧抽帧与时序聚合。
- **L2 深度推理（按需触发 / OpenAI 兼容协议）**：对接本地 Ollama / vLLM / MLX 或云端 MLLM，对疑难样本生成可读的物理违和感与自然语言取证报告。

## 技术栈与架构

- **运行时**：TypeScript（Node.js / Bun），严禁引入需本地 `gcc/cmake/cargo` 编译的依赖。
- **交付形态**：零编译 CLI + 内置静态 Web UI + REST API + MCP Server + Plugin SDK。
- **资产管理**：Asset Manager 按需拉取 `.onnx` 权重与静态二进制工具，支持国内镜像切换、本地缓存与 SHA256 校验。

## 仓库边界规范（Open-Core）

本仓库为 **GitHub Public 开源底座仓库**（Apache 2.0）：

- 仅包含编排引擎、交互层（CLI / Web UI / API / MCP）、Plugin SDK、L0 硬取证插件及基础开源 L1 插件。
- **严禁**提交闭源商业插件、私有分支、私有 Git Submodule。
- **严禁**提交 `.onnx` / `.safetensors` 模型权重或训练数据集大文件（权重统一托管于对象存储 / Hugging Face，由 Asset Manager 按需拉取）。

## 路线图

- [ ] **Phase 1**：TypeScript 脚手架、CLI + 内置静态 Web UI、Forensic Orchestrator、Evidence JSON Schema、L0 插件、Asset Manager、首个 L1 文本插件与 L2 API 适配器
- [ ] **Phase 2**：抗压缩图像伪影 ONNX 双轨管线（CUDA / CoreML / DirectML / CPU 自动探测）与 L2 MLLM 提示词模板
- [ ] **Phase 3**：静态 `ffmpeg` 视频抽帧聚合、Web UI 异常时间轴、基础分数校准层
- [ ] **Phase 4**：垂直 B 端商业插件加载机制与离线授权集成
