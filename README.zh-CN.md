<p align="center">
  <img src="./assets/brand/veritrace-open-banner.svg" alt="VeriTrace Open" width="100%" />
</p>

<h1 align="center">VeriTrace</h1>

<p align="center">
  <strong>Zero-Compile Multimodal AI Content Forensics Orchestration Engine</strong><br/>
  零编译、多平台、开箱即用的多模态 AI 内容取证开源编排引擎 —— <strong>硬证据 + 软概率 + 可解释性报告</strong>
</p>

<p align="center">
  <a href="https://nodejs.org/"><img src="https://img.shields.io/badge/Node.js-%3E%3D20.0-339933?style=flat-square&logo=node.js&logoColor=white" alt="Node.js >= 20" /></a>
  <a href="https://www.typescriptlang.org/"><img src="https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache 2.0 License" /></a>
  <img src="https://img.shields.io/badge/Build-Zero--Compile-00C853?style=flat-square" alt="Zero Compile" />
  <img src="https://img.shields.io/badge/Modalities-Text%20%7C%20Image%20%7C%20Video-6366F1?style=flat-square" alt="Modalities" />
  <img src="https://img.shields.io/badge/MCP-Ready-8B5CF6?style=flat-square" alt="MCP Ready" />
</p>

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#-为什么选择-veritrace终极架构优势">核心优势</a> ·
  <a href="#-分层漏斗架构">系统架构</a> ·
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-mcp-server-集成">MCP 集成</a> ·
  <a href="#-统一证据协议">证据协议</a> ·
  <a href="#-学术论文与技术标准来源">学术背书</a> ·
  <a href="#-open-core-架构边界与插件扩展">Open-Core</a>
</p>

---

## ⚡ 为什么选择 VeriTrace（终极架构优势）

现有开源 AI 检测工具普遍停留在**学术脚本阶段**：PyTorch / CUDA 版本地狱、单模态割裂、社交平台二次压缩后直接失效、只吐出一个无法解释也无法归责的“87% AI 概率”。

**VeriTrace 从第一天起就按生产级取证引擎标准设计，提供六大终极优势：**

| 维度 | 传统开源检测脚本 | **VeriTrace 终极形态** |
| :--- | :--- | :--- |
| **部署与依赖** | 绑定重型 PyTorch + CUDA + 本地 C++/Rust 编译，跨平台极易报错 | **彻底零编译（Zero-Compile）**：纯 TypeScript 控制面，无需 `gcc/cmake/cargo`，macOS / Linux / Windows 秒级启动 |
| **模态覆盖** | 文本、图像、视频各自为战，接口互不兼容 | **三模态统一编排**：一套 CLI / Web UI / REST API / MCP 协议覆盖 **Text / Image / Video** |
| **推理成本与精度** | 无论难易全部跑大模型，算力浪费或延迟爆炸 | **L0 → L1 → L2 分层漏斗**：L0 硬证据毫秒级短路，L1 ONNX 秒级初筛，仅疑难样本按需唤醒 L2 MLLM |
| **抗误报与可信度** | 盲目输出 99% 过度自信分数，短文本/代码/改写极易冤杀 | **证据优先 + 温度缩放校准**：内置 `[35%, 65%]` 不确定保护区间、短文本/代码自动拒识、强制输出结构化证据链与学术引用 |
| **真实业务鲁棒性** | 仅在无压缩数据集有效，经微信/小红书转发后直接崩盘 | **面向真实压缩场景**：支持纯 TS 双量化表 DQT 与 EXIF 缩略图篡改分析 + Apache-2.0/MIT 骨干网（`Community-Forensics` / `SigLIP` / `MPU`）+ FakeShield/先定位后审查 MLLM 模板 |
| **扩展与私有化** | 写死单一模型，无法离线部署或接入私有风控规则 | **Open-Core 插件化架构**：内置 Asset Manager（默认国内 `hf-mirror` 镜像 + SHA-256 校验）、可选 Python GPU Sidecar（`VERITRACE_SIDECAR_URL`）与动态外部插件加载 |

---

## 🏗️ 分层漏斗架构

VeriTrace 将**控制面（编排 / 协议 / 校准）**与**推理面（WASM / ONNX / HTTP MLLM）**彻底解耦：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  1. 四合一交互接入层 (Interface Layer)                                    │
│     [CLI 命令行]   [内置静态 Web UI]   [REST API]   [MCP Server (stdio)] │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. 取证编排与校准引擎 (Forensic Orchestrator & Calibration)              │
│     • Cascade Pipeline (L0 → L1 → L2 按需短路 / 逐级降级)                 │
│     • 统一 Evidence JSON Schema (Zod 强校验，拒绝黑盒单数字)              │
│     • Temperature Scaling 概率校准 + [0.35, 0.65] 不确定区间防误报        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. 零编译插件化检测层 (Zero-Compile Plugin SDK)                          │
│                                                                         │
│   [L0 硬取证 · 毫秒级]      [L1 轻量模型 · 秒级]       [L2 深度推理 · 按需]│
│   • C2PA 密码学 / JUMBF    • ONNX Runtime + LRU 缓存  • OpenAI 兼容协议  │
│   • EXIF/XMP/PNG Chunks    • 文本：MPU 中英 + Desklib • D&R 文本恢复检测 │
│   • FFprobe 容器指纹       • 图像：CommFor 双门控      • FakeShield /   │
│                              + EXIF 缩略图/DQT 篡改     先定位后审查模板 │
│                            • 视频：D3 二阶时序特征     • GPU Sidecar 桥接│
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  4. 资产管理 (`veritrace pull`) 与动态扩展层                              │
│     • 默认国内 hf-mirror + SHA-256 • `veritrace sidecar` 连通探测        │
│     • 解耦输出 synthetic_generation_score 与 local_tampering_score       │
│     • VERITRACE_PLUGIN_PATHS 零耦合加载社区 / 企业私有商业插件             │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ 核心特性一览

- **🔍 L0 硬证据毫秒级短路**：纯 TypeScript 解析 JPEG (`APP11`) / PNG (`caBX`) / WebP (`C2PA`) / MP4 (`uuid`) 中的 C2PA JUMBF 数字溯源凭证，结合 `exifr` 与 PNG `tEXt/zTXt/iTXt` 解析器精准捕获 Stable Diffusion、ComfyUI、Midjourney、NovelAI、Sora 等生成指纹。
- **🧠 自动硬件加速探测**：零编译探测本机 `CUDA` / Apple Silicon `CoreML` / Windows `DirectML` / `WASM` / `CPU` 推荐执行后端，按需加载轻量 ONNX 权重。
- **🛡️ 生产级防误报护栏**：
  - 严格对 `< 50` 字符短文本与程序源代码自动拒识（`abstained: true`）。
  - 集成 **Temperature Scaling** 校准算法与显式 `uncertain` 灰色区间，明确提示人工润色/二次压缩对置信度的影响。
- **🎬 零重型依赖视频取证**：调用静态 `ffmpeg` 按场景/间隔抽帧，复用 L1 图像插件完成 Top-K + 均值时序置信度聚合，在 Web UI 中直观渲染**视频异常关键帧时间轴**。
- **🤖 开箱即用的 AI Agent 集成**：内置零依赖 JSON-RPC 2.0 **MCP Server**，Claude Desktop、Cursor、Antigravity 等 Agent 可直接调用取证工具。
- **🌐 零构建暗色取证工作台**：执行 `veritrace serve` 即刻获得支持文本粘贴、图片/视频拖拽、L2 场景模板切换、异常时间轴展示与 Evidence JSON 一键导出的内置 Web UI。

---

## 🚀 快速开始

> 环境要求：`Node.js >= 20.0`（支持 `pnpm` / `npm` / `Bun`，全程无需任何本地编译器）。

```bash
# 1. 安装依赖并构建
pnpm install
pnpm build

# 2. 探测本机硬件加速后端（CUDA / CoreML / DirectML / CPU）
pnpm dev hardware

# 3. 命令行多模态取证（支持文本 / 图片 / 视频）
pnpm dev analyze --text "待检测文本内容（建议 >= 50 字符）..." --offline
pnpm dev analyze ./sample.png --preset ecommerce_refund --json
pnpm dev analyze ./clip.mp4

# 4. 启动内置暗色 Web UI 与 REST API（默认 http://127.0.0.1:3456）
pnpm serve

# 5. 查看已注册插件与学术参考文献来源
pnpm dev plugins
pnpm dev refs
```

### 可选：配置 L2 深度推理与国内镜像

复制 `.env.example` 为 `.env`（支持本地 **Ollama / vLLM / MLX-LM** 或任意 OpenAI 兼容云端 API）：

```bash
# 本地 Ollama 零数据出境示例
VERITRACE_L2_BASE_URL=http://localhost:11434/v1
VERITRACE_L2_API_KEY=ollama
VERITRACE_L2_MODEL=qwen2.5:7b
VERITRACE_L2_VISION_MODEL=qwen2.5vl:7b

# 国内网络开启 Hugging Face 镜像加速
VERITRACE_MIRROR=hf-mirror
```

---

## 🔌 MCP Server 集成

VeriTrace 内置标准 `stdio` MCP Server，可直接接入 **Antigravity / Claude Desktop / Cursor** 等 AI 客户端，赋予 Agent 多模态内容鉴伪能力：

```json
{
  "mcpServers": {
    "veritrace": {
      "command": "node",
      "args": ["/absolute/path/to/VeriTrace-Open/dist/cli.js", "mcp"]
    }
  }
}
```

暴露工具：
- `veritrace_analyze_text`：对文本执行 L0 → L1 → L2 取证并返回 Evidence JSON
- `veritrace_analyze_file`：对本地图像 / 视频 / 文本文件执行多模态取证
- `veritrace_list_plugins`：列出当前引擎加载的全部开源与外部插件

---

## 📜 统一证据协议

VeriTrace **严禁**只输出一个孤立的黑盒百分比，所有分析结果均严格通过 Zod 校验并遵循统一 **Evidence JSON Schema**：

```json
{
  "task_id": "e3d15e87-e441-4115-91ae-1c59abee87e7",
  "schema_version": "1.0.0",
  "media_type": "image",
  "overall_verdict": "verified_ai_signature",
  "calibrated_score": 0.99,
  "confidence": "high",
  "short_circuited": true,
  "caveats": [],
  "evidences": [
    {
      "plugin_id": "l0-c2pa-verifier",
      "layer": "L0",
      "evidence_type": "hard_metadata",
      "raw_score": 1.0,
      "is_hard_ai_signature": true,
      "summary": "检测到 C2PA 数字溯源凭证（PNG caBX），包含 AI 生成声明（trainedAlgorithmicMedia）。",
      "references": [
        {
          "id": "c2pa-v2.1",
          "venue": "C2PA Technical Specification",
          "year": 2024,
          "url": "https://c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html"
        }
      ],
      "latency_ms": 3
    }
  ]
}
```

---

## 📚 学术论文与技术标准来源

VeriTrace 的每一层检测算法、防压缩设计与分数校准均建立在经同行评审的顶会论文与国际标准之上，并在每条输出证据的 `references` 字段中自动溯源。完整文献列表与工程映射请见 [**docs/REFERENCES.md**](./docs/REFERENCES.md)：

| 层级 / 模块 | 核心论文 / 技术标准 | 发表会议 / 机构 |
| :--- | :--- | :--- |
| **L0 数字溯源** | [C2PA Technical Specification v2.1 (ISO/IEC 19566-5 JUMBF)](https://c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html) | C2PA (2024) |
| **L1 中英双语文本 (Apache-2.0)** | [Multiscale Positive-Unlabeled Detection of AI-Generated Texts (MPU)](https://github.com/YuchuanTian/AIGC_text_detector) | **ICLR 2024** |
| **L2 文本无训练恢复** | [Disrupt-and-Recover (D&R) Training-Free LLM Detection](https://openreview.net/forum?id=FiMZSxo4DO) | **ICLR 2026** |
| **L2 文本曲率** | [Fast-DetectGPT: Conditional Probability Curvature](https://arxiv.org/abs/2310.05130) | **ICLR 2024** |
| **L2 双模型对比** | [Spotting LLMs With Binoculars](https://arxiv.org/abs/2401.12070) | **ICML 2024** |
| **L1 低误报图像 (MIT)** | [Community-Forensics: Scaling Vision Forensics](https://github.com/JeongsooP/Community-Forensics) | **CVPR 2025** |
| **L1 通用图像伪造** | [Towards Universal Fake Image Detectors (UnivFD)](https://arxiv.org/abs/2302.10174) | **CVPR 2023** |
| **L1 视频二阶时序 (MIT)** | [D3: Training-Free AI-Generated Video Detection via Second-Order Features](https://github.com/Zig-HS/D3) | **ICCV 2025** |
| **L2 多模态取证定位** | [FakeShield: Explainable Image Forgery Detection & Localization](https://github.com/zhipeixu/FakeShield) | **ICLR 2025** |
| **分数校准层** | [On Calibration of Modern Neural Networks (Temperature Scaling)](https://arxiv.org/abs/1706.04599) | **ICML 2017** |

完整演进规划与垂直场景接口请参见 [**docs/ROADMAP.md**](./docs/ROADMAP.md)。

---

## 🧩 Open-Core 架构边界与插件扩展

AI 检测本质是持续的攻防对抗。为兼顾**开发者生态透明**与**商业对抗模型防白盒绕过**，VeriTrace 采用清晰的 Open-Core 分层：

- **本仓库（`VeriTrace-Open`，Apache 2.0 永久开源）**：完整包含编排引擎、校准层、CLI / Web UI / REST API / MCP Server、Plugin SDK、Asset Manager、全部 L0 硬取证插件及基础开源 L1/L2 插件。
- **动态外部插件扩展（零耦合）**：通过环境变量即可无缝挂载自定义社区插件或企业私有商业对抗包（如针对电商仅退款假图微调的私有权重、垂直风控策略引擎、断网 Ed25519 授权与司法级合规报告）：
  ```bash
  export VERITRACE_PLUGIN_PATHS="/path/to/your-custom-plugin/dist/index.js"
  ```
- **安全与体积红线**：本仓库严禁提交任何 `.onnx` / `.safetensors` 大权重文件或私有子模块；所有模型资产均由 Asset Manager 按需拉取并执行 SHA-256 校验。

---

## 🤝 参与贡献与开源协议

欢迎提交 Issue、新模态取证插件 PR 或学术论文复现评测！

- 运行测试：`pnpm test`
- 类型检查：`pnpm typecheck`
- 开源协议：本项目基于 **Apache License 2.0** 协议开源。
