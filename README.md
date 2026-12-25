<p align="center">
  <img src="./assets/brand/veritrace-open-banner.svg" alt="VeriTrace Open" width="100%" />
</p>

<h1 align="center">VeriTrace</h1>

<p align="center">
  <strong>Zero-Compile Multimodal AI Content Forensics Orchestration Engine</strong><br/>
  Out-of-the-box, cross-platform AI content forensics for Text, Image &amp; Video — <strong>Hard Evidence + Calibrated Probability + Explainable Reports</strong>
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
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#-why-veritrace-the-ultimate-edge">Why VeriTrace</a> ·
  <a href="#-cascade-pipeline-architecture">Architecture</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-mcp-server-integration">MCP Server</a> ·
  <a href="#-unified-evidence-protocol">Evidence Schema</a> ·
  <a href="#-academic-references--standards">References</a> ·
  <a href="#-open-core-boundaries--extensibility">Open-Core</a>
</p>

---

## ⚡ Why VeriTrace (The Ultimate Edge)

Most open-source AI content detectors remain **fragile academic scripts**: PyTorch/CUDA dependency hell, siloed single-modality repos, instant collapse after social-media compression, and a single opaque `"87% AI"` number with zero accountability.

**VeriTrace is engineered from day one as a production-grade forensic orchestration engine:**

| Dimension | Traditional Academic Scripts | **VeriTrace Ultimate Architecture** |
| :--- | :--- | :--- |
| **Deployment & Dependencies** | Heavy PyTorch + CUDA + native C++/Rust compilation; breaks across OSes | **100% Zero-Compile**: Pure TypeScript control plane — no `gcc/cmake/cargo`; runs instantly on macOS, Linux & Windows |
| **Modality Coverage** | Text, image & video scattered across incompatible repos | **Unified Trimodal Engine**: One CLI, Web UI, REST API & MCP protocol covering **Text / Image / Video** |
| **Latency & Compute Cost** | Runs heavy models on every input regardless of difficulty | **L0 → L1 → L2 Cascade Pipeline**: Millisecond L0 short-circuit, sub-second L1 ONNX, on-demand L2 MLLM only for hard cases |
| **Anti-False-Positive Rigor** | Overconfident 99% scores that falsely flag short text, code, or edited prose | **Evidence-First + Temperature Scaling**: Explicit `[35%, 65%]` uncertain band, short-text & code abstention guardrails, structured academic citations |
| **Real-World Compression** | Only works on raw uncompressed benchmarks; breaks on WeChat / Instagram / TikTok | **Built for Recompressed Media**: Pure-TS Double-JPEG DQT & EXIF thumbnail tamper analysis + Apache-2.0/MIT backbones (`Community-Forensics` / `SigLIP` / `MPU`) + FakeShield/Locate-Then-Examine MLLM presets |
| **Extensibility & Air-Gap** | Hardcoded single model; impossible to run offline or add business rules | **Open-Core Plugin SDK**: Lazy Asset Manager (defaults to China `hf-mirror` + SHA-256), optional Python GPU Sidecar (`VERITRACE_SIDECAR_URL`), and zero-coupling dynamic plugin loading |

---

## 🏗️ Cascade Pipeline Architecture

VeriTrace strictly decouples the **Control Plane** (orchestration, schema validation, calibration) from the **Inference Plane** (WASM, ONNX Runtime, stateless HTTP MLLMs):

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  1. Four-in-One Interface Layer                                         │
│     [CLI]    [Built-in Static Web UI]    [REST API]    [MCP Server]     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. Forensic Orchestrator & Calibration Engine                          │
│     • Cascade Pipeline (L0 → L1 → L2 short-circuit & on-demand routing) │
│     • Unified Evidence JSON Schema (strict Zod validation)              │
│     • Temperature Scaling + [0.35, 0.65] Uncertain Guardrail Band       │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. Zero-Compile Plugin SDK Layer                                       │
│                                                                         │
│   [L0 Hard Forensics · ms]  [L1 Lightweight · sec]   [L2 Deep · On-Demand]│
│   • C2PA Crypto / JUMBF     • ONNX Runtime + LRU     • OpenAI-Compatible│
│   • EXIF/XMP/PNG Chunks     • Text: MPU + Desklib    • D&R Text Recovery│
│   • FFprobe Container Tags  • Image: CommFor DualGate• FakeShield /     │
│                               + EXIF Thumb / DQT       Locate-Then-Exam │
│                             • Video: D3 Temporal     • GPU Sidecar Hook │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  4. Asset Manager (`veritrace pull`) & Dynamic External Plugin Loader   │
│     • Default China hf-mirror + SHA-256 • `veritrace sidecar` probe     │
│     • Decoupled synthetic_generation_score + local_tampering_score      │
│     • VERITRACE_PLUGIN_PATHS zero-coupling community / Pro extensions   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Capabilities

- **🔍 Millisecond L0 Hard-Evidence Short-Circuit**: Pure TypeScript parser for C2PA / JUMBF provenance containers across JPEG (`APP11`), PNG (`caBX`), WebP (`C2PA`), and MP4/MOV (`uuid`), plus `exifr` and PNG `tEXt/zTXt/iTXt` chunk inspection for Stable Diffusion, ComfyUI, Midjourney, NovelAI, and Sora fingerprints.
- **🧠 Automatic Hardware Acceleration Probing**: Zero-compile detection of local `CUDA`, Apple Silicon `CoreML`, Windows `DirectML`, `WASM`, and `CPU` backends for ONNX Runtime.
- **🛡️ Production-Grade Anti-False-Positive Guardrails**:
  - Automatically abstains (`abstained: true`) on short text (`< 50` chars) and source code snippets.
  - Built-in **Temperature Scaling** calibration with an explicit `uncertain` band and transparent caveats for paraphrased or recompressed media.
- **🎬 Lightweight Video Forensics & Anomaly Timeline**: Uses static `ffmpeg` for keyframe sampling, reuses L1 image forensics for Top-K + mean temporal aggregation, and renders an **Anomaly Keyframe Timeline** in the Web UI.
- **🤖 Native MCP Server for AI Agents**: Zero-dependency JSON-RPC 2.0 stdio MCP server ready for Antigravity, Claude Desktop, and Cursor.
- **🌐 Built-in Dark-Mode Forensic Dashboard**: Run `veritrace serve` for a zero-build Web UI with text/file dropzone, L2 scenario presets, anomaly timeline, and one-click Evidence JSON export.

---

## 🚀 Quick Start

> Requirements: `Node.js >= 20.0` (supports `pnpm` / `npm` / `Bun`, zero native compilation).

```bash
# 1. Install dependencies & build
pnpm install
pnpm build

# 2. Probe local ONNX hardware accelerators (CUDA / CoreML / DirectML / CPU)
pnpm dev hardware

# 3. Run multimodal forensics via CLI (text / image / video)
pnpm dev analyze --text "Your text sample (>= 50 characters recommended)..." --offline
pnpm dev analyze ./sample.png --preset ecommerce_refund --json
pnpm dev analyze ./clip.mp4

# 4. Launch built-in Web UI & REST API (default http://127.0.0.1:3456)
pnpm serve

# 5. Inspect registered plugins & verified academic references
pnpm dev plugins
pnpm dev refs
```

### Optional: Configure Local/Cloud L2 MLLM & China Mirror

Copy `.env.example` to `.env` (works with local **Ollama / vLLM / MLX-LM** or any OpenAI-compatible API):

```bash
# Local Ollama zero-data-egress example
VERITRACE_L2_BASE_URL=http://localhost:11434/v1
VERITRACE_L2_API_KEY=ollama
VERITRACE_L2_MODEL=qwen2.5:7b
VERITRACE_L2_VISION_MODEL=qwen2.5vl:7b

# Optional: switch Hugging Face downloads to China mirror
VERITRACE_MIRROR=hf-mirror
```

---

## 🔌 MCP Server Integration

Connect VeriTrace directly to **Antigravity / Claude Desktop / Cursor** over `stdio`:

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

Exposed MCP tools:
- `veritrace_analyze_text` — Run the L0 → L1 → L2 forensic cascade on text and return an Evidence JSON report.
- `veritrace_analyze_file` — Run multimodal forensics on a local image, video, or text file.
- `veritrace_list_plugins` — List all loaded open-source and external plugins.

---

## 📜 Unified Evidence Protocol

VeriTrace **never** outputs a naked black-box percentage. Every response is validated against a strict Zod **Evidence JSON Schema**:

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
      "summary": "Detected C2PA provenance container (PNG caBX) with AI generation claim (trainedAlgorithmicMedia).",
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

## 📚 Academic References & Standards

Every detection layer, compression guardrail, and calibration formula in VeriTrace is grounded in peer-reviewed research and international standards, automatically cited in each evidence item's `references` array. See [**docs/REFERENCES.md**](./docs/REFERENCES.md) for full details:

| Layer / Module | Paper / Standard | Venue |
| :--- | :--- | :--- |
| **L0 Provenance** | [C2PA Technical Specification v2.1 (ISO/IEC 19566-5 JUMBF)](https://c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html) | C2PA (2024) |
| **L1 Bilingual Text (Apache-2.0)** | [Multiscale Positive-Unlabeled Detection of AI-Generated Texts (MPU)](https://github.com/YuchuanTian/AIGC_text_detector) | **ICLR 2024** |
| **L2 Text Recovery** | [Disrupt-and-Recover (D&R) Training-Free LLM Detection](https://openreview.net/forum?id=FiMZSxo4DO) | **ICLR 2026** |
| **L2 Text Curvature** | [Fast-DetectGPT: Conditional Probability Curvature](https://arxiv.org/abs/2310.05130) | **ICLR 2024** |
| **L2 Zero-Shot Contrast** | [Spotting LLMs With Binoculars](https://arxiv.org/abs/2401.12070) | **ICML 2024** |
| **L1 Low-FPR Image (MIT)** | [Community-Forensics: Scaling Vision Forensics](https://github.com/JeongsooP/Community-Forensics) | **CVPR 2025** |
| **L1 Universal Fake Image** | [Towards Universal Fake Image Detectors (UnivFD)](https://arxiv.org/abs/2302.10174) | **CVPR 2023** |
| **L1 Video Temporal (MIT)** | [D3: Training-Free AI-Generated Video Detection via Second-Order Features](https://github.com/Zig-HS/D3) | **ICCV 2025** |
| **L2 MLLM Forensics** | [FakeShield: Explainable Image Forgery Detection & Localization](https://github.com/zhipeixu/FakeShield) | **ICLR 2025** |
| **Score Calibration** | [On Calibration of Modern Neural Networks (Temperature Scaling)](https://arxiv.org/abs/1706.04599) | **ICML 2017** |

See [**docs/ROADMAP.md**](./docs/ROADMAP.md) for the v0.2 → v1.0 algorithm roadmap and vertical scenario hooks.

---

## 🧩 Open-Core Boundaries & Extensibility

AI forensics is an adversarial arms race. To balance **open ecosystem transparency** with **defense against white-box evasion**, VeriTrace follows a strict Open-Core model:

- **`VeriTrace-Open` (This Repo — Apache 2.0)**: Full orchestration engine, score calibration, CLI / Web UI / REST API / MCP Server, Plugin SDK, Asset Manager, all L0 hard-forensics plugins, and open-source L1/L2 baselines.
- **Zero-Coupling External Plugin Loading**: Dynamically mount community plugins or private enterprise adversarial suites (e.g., social-media compression fine-tuned weights, vertical risk policy engines, air-gapped Ed25519 licensing, tamper-evident compliance reports):
  ```bash
  export VERITRACE_PLUGIN_PATHS="/path/to/your-custom-plugin/dist/index.js"
  ```
- **Asset Hygiene**: `.onnx` / `.safetensors` weights and private submodules are never committed to this repository; assets are lazy-pulled and SHA-256 verified by the Asset Manager.

---

## 🤝 Contributing & License

Contributions, new modality plugins, and benchmark evaluations are welcome!

- Run tests: `pnpm test`
- Type check: `pnpm typecheck`
- License: **Apache License 2.0**
