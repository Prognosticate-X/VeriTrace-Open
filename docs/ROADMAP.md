# VeriTrace-Open 未来规划（Roadmap）

> **定位**：Apache 2.0 永久开源的多模态 AI 内容取证编排引擎。优先跑通 **L0 硬取证 → L1 轻量 ONNX → L2 深度推理 / GPU Sidecar** 完整真实推理链路，打造开源社区开箱即用标杆，同时为垂直行业商业插件预留零耦合扩展边界。

## 开源合规红线（Apache-2.0 / MIT Clean）

为保证开发者与企业用户可安全将 `VeriTrace-Open` 用于商业与开源项目，本仓库及默认拉取的公开权重严格遵守：
- 仅集成 **Apache-2.0 / MIT / BSD-3-Clause** 协议代码与权重。
- 已移除非商用权重槽位（如 `RADAR-Vicuna-7B`），并明确排除 `TruFor`（非商用）、`NPR`（无协议）、`DeepfakeBench`（CC BY-NC 4.0）、`AIGVDet`（仅学术）等非商用资产。
- 所有模型权重与二进制工具由 `LocalAssetManager` 按需拉取，默认启用国内 `hf-mirror` 加速源与 SHA-256 完整性校验，严禁提交 `.onnx` 大文件至 Git。

## 分阶段演进规划

### Phase 1（当前 · v0.2）：全模态真实推理闭环与开源标杆
- **运行底座升级**：
  - 落地零编译 `OnnxSessionManager`（自动绑定 `CUDA / CoreML / DirectML / WASM / CPU` + LRU 会话缓存）。
  - 落地可选混合架构桥接 `SidecarForensicClient`（通过 `VERITRACE_SIDECAR_URL` 无缝对接独立 Python GPU 服务）。
  - 默认国内镜像加速（`VERITRACE_MIRROR=hf-mirror`）。
- **文本取证（中英双语 + 2026 前沿技术）**：
  - L1 双语路由：中文对接 `YuchuanTian/AIGC_text_detector`（MPU, Apache-2.0），英文直插 `desklib/ai-text-detector` 量化 ONNX（MIT, 8-bit 权重 / FP32 激活）。
  - L2 落地 **D&R（ICLR 2026）** 局部窗口打乱 + 单次黑盒 LLM 恢复一致性检测（无需 `logprobs`，直接兼容 Ollama / vLLM / 云端 API）。
- **图像取证（抗社交压缩双门控）**：
  - L1 双门控设计：`Community-Forensics 384`（CVPR 2025, MIT，UI 截图 0/200 误报）高精度门控 + `SigLIP AI-vs-Human`（Apache-2.0）高召回补位。
  - 校准层实现 **全局生成（`syntheticGenerationScore`）与局部篡改（`localTamperingScore`）解耦**，防止真实照片局部 P 图被全局模型误判放行。
- **视频取证（免训练时序特征）**：
  - L1 集成 **D3（ICCV 2025, MIT）** 二阶时序特征差异计算，结合静态 `ffmpeg` 关键帧抽样输出异常时间轴。

### Phase 2（近期 · v0.3）：L0 密码学溯源升级与官方 Python GPU Sidecar
- **L0 C2PA 密码学校验**：集成 `@contentauth/c2pa-web`（WASM 零编译, MIT），从字段启发式扫描升级为完整 X.509 / COSE 签名链与 CAWG 身份校验。
- **L0 隐形水印探测**：支持纯 TS 频域盲检与 Meta `Watermark Anything`（仅限 MIT 权重 `wam_mit.pth`）局部水印定位。
- **可选 GPU Sidecar 开源模板**：在独立脚本/容器模板中提供 FastAPI 封装，支持一键挂载 `Fast-DetectGPT`（Llama3-8B）、`LASTDE++`（ICLR 2025）、`AIDE`（ICLR 2025）、`BusterX++`（NeurIPS 2026, BSD-3-Clause）与 `MarkLLM`（EMNLP 2024, Apache-2.0）。
- **多模态基准评测集**：在 `VeriTrace-Datasets` 中维护轻量化中英/压缩/视频基准集，并基于 `GenVideo-100K`（Apache-2.0）自动拟合分模态温度校准参数 $T_{\text{text}}, T_{\text{image}}, T_{\text{video}}$。

### Phase 3（中期 · v0.4）：前沿 2025–2026 学术算法吸收与音频模态扩展
- **音频与语音克隆取证（Audio Modality）**：新增 `audio` 模态插件接口，接入开源轻量语音伪造检测 ONNX（覆盖 TTS / 声纹克隆 / 电话诈骗语音）。
- **抗压缩与新范式算法落地**：
  - 引入 **Effort（ICML 2025 Oral）** SVD 正交子空间折叠权重（推理期零额外算子开销，天然适合 ONNX）。
  - 跟踪落地 **Phase Spectrum Robustness（CVPR 2026）** 相位谱抗 JPEG 压缩特征与 **Locate-Then-Examine（CVPR 2026）** 区域推理范式。
- **生态集成**：提供浏览器插件（Chrome/Edge 右键鉴伪）、GitHub Action CI 审核插件与更完善的 MCP Server 工具集。

### Phase 4（远期 · 垂直场景开源接口与社区生态）
以下垂直业务场景在 `VeriTrace-Open` 中仅提供**标准化 Prompt 模板、Schema 字段与插件扩展钩子**，其核心私有对抗模型、行业规则库与司法级交付套件归属闭源商业版 `VeriTrace-Pro`：
- **电商“仅退款”售后假图场景**：Open 提供 `ecommerce_refund` L2 提示词模板、JPEG 二次压缩告警与 `bounding_boxes` 证据协议；高精度局部破损/发霉重绘定位模型与自动放行/拦截风控引擎由 Pro 提供。
- **证件 / 票据 / 保险理赔篡改场景**：Open 提供 `document_tampering` 模板与全局/局部解耦评分接口；专用票据/证件文字篡改定位模型与防欺诈策略由 Pro 提供。
- **政企 / 高校 / 律所私有化合规场景**：Open 支持纯断网运行与本地 Ollama/ONNX；Ed25519 断网授权、SHA-256 防篡改哈希链审计日志与司法级 PDF 报告由 Pro 提供。
