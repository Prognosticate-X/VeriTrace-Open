import type {
  AssetDescriptor,
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';
import {
  encodeTextForOnnx,
  logitsToAiProbability,
} from '../../runtime/onnx-preprocess.js';
import { defaultOnnxSessionManager } from '../../runtime/onnx-session.js';
import { defaultSidecarClient } from '../../runtime/sidecar-client.js';

/**
 * MIT-licensed pre-quantized ONNX conversion of desklib/ai-text-detector-v1.01
 * (DeBERTa-v3-large, 8-bit weights / FP32 activations, RAID benchmark leader).
 * Replaces non-commercial RADAR-Vicuna-7B weights for clean Apache-2.0 Open-Core compliance.
 */
export const DESKLIB_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-text-desklib-en-onnx',
  name: 'Desklib DeBERTa-v3-Large AI Text Detector (MIT Quantized ONNX)',
  version: '1.0.1',
  fileName: 'models/text/desklib/desklib-deberta-v3-q8w-fp32a.onnx',
  url: 'https://huggingface.co/anusreevjn/ai-detector-onnx',
  sha256: '18486ab6ecc62e67c2fb98b1f03928a2bbf68e5d553d7259e3c39e8c0d831b9d',
};

/**
 * Apache-2.0 Bilingual Chinese MPU Detector (Tian et al., ICLR 2024 Spotlight).
 */
export const MPU_ZH_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-text-mpu-zh-onnx',
  name: 'MPU Chinese AI Text Detector (Apache-2.0 ONNX)',
  version: '2.0.0',
  fileName: 'models/text/mpu-zh/mpu-aigc-detector-zh.onnx',
  url: 'https://huggingface.co/yuchuantian/AIGC_detector_zhv2',
  sha256: '6352fca2cc9be916f37a8d19c61e380e02dd6be32b77162efd256e9b05819d6c',
};

/**
 * Apache-2.0 English MPU Detector (Tian et al., ICLR 2024 Spotlight).
 */
export const MPU_EN_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-text-mpu-en-onnx',
  name: 'MPU English AI Text Detector (Apache-2.0 ONNX)',
  version: '2.0.0',
  fileName: 'models/text/mpu-en/mpu-aigc-detector-en.onnx',
  url: 'https://huggingface.co/yuchuantian/AIGC_detector_env2',
  sha256: 'ded6cc42c20c74af1d437e935b486356368747d672c08af3b74f28779f096b6d',
};

const MIN_TEXT_LENGTH = 50;

const AI_DISCOURSE_MARKERS_ZH = [
  '综上所述',
  '总而言之',
  '总的来说',
  '值得注意的是',
  '不仅如此',
  '与此同时',
  '毋庸置疑',
  '显而易见',
  '一方面',
  '另一方面',
  '在此背景下',
  '展望未来',
  '不可或缺',
  '具有重要意义',
  '具体而言',
];

const AI_DISCOURSE_MARKERS_EN = [
  'in conclusion',
  'furthermore',
  'moreover',
  'it is worth noting',
  'it is important to note',
  'delve into',
  "in today's fast-paced",
  'testament to',
  'a tapestry of',
  'comprehensive overview',
  'paramount importance',
  'plays a crucial role',
  'pivotal role',
  'in summary',
];

export type DetectedTextScript = 'zh' | 'en' | 'mixed';

export function detectPrimaryTextScript(text: string): DetectedTextScript {
  const cjkCount = text.match(/[\u4e00-\u9fff]/g)?.length ?? 0;
  const latinCount = text.match(/[a-zA-Z]/g)?.length ?? 0;
  const total = cjkCount + latinCount;
  if (total === 0) return 'mixed';
  const cjkRatio = cjkCount / total;
  if (cjkRatio >= 0.45) return 'zh';
  if (cjkRatio <= 0.1) return 'en';
  return 'mixed';
}

export function isLikelySourceCode(text: string): boolean {
  const trimmed = text.trim();
  if (/^```[\s\S]*```$/.test(trimmed)) return true;

  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) return false;

  const codeLinePattern =
    /^\s*(import |export |const |let |var |function |class |def |async |return |if\s*\(|for\s*\(|while\s*\(|public |private |#include|package |func |type |interface |SELECT |CREATE TABLE)/;
  let codeLines = 0;
  for (const line of lines) {
    if (
      codeLinePattern.test(line) ||
      /[{};]\s*$/.test(line) ||
      /=>/.test(line)
    ) {
      codeLines++;
    }
  }
  const codeLineRatio = codeLines / lines.length;
  const symbolMatches = trimmed.match(/[{}()[\];=<>]/g)?.length ?? 0;
  const symbolDensity = symbolMatches / Math.max(1, trimmed.length);

  return (
    codeLineRatio >= 0.45 || (symbolDensity >= 0.08 && codeLineRatio >= 0.25)
  );
}

function tokenizeMixed(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9']+|[\u4e00-\u9fff]/g);
  return matches ?? [];
}

function splitSentences(text: string): string[] {
  return text
    .split(/[.!?。！？\n]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 4);
}

function shannonEntropy(tokens: string[]): number {
  if (tokens.length === 0) return 0;
  const freq = new Map<string, number>();
  for (const t of tokens) {
    freq.set(t, (freq.get(t) ?? 0) + 1);
  }
  let h = 0;
  for (const count of freq.values()) {
    const p = count / tokens.length;
    h -= p * Math.log2(p);
  }
  return h;
}

/**
 * L1 Text Forensics Plugin (Apache-2.0 / MIT Clean).
 * - Guardrails: strict short-text (<50 chars) & source-code abstention
 * - Real ONNX execution via OnnxSessionManager + pure-TS tokenizer.json encoder (768-token [SEP] safe)
 * - Optional Python GPU Sidecar (Fast-DetectGPT / LASTDE++) -> zero-compile stylometry fallback
 */
export class L1TextDetectorPlugin implements ForensicPlugin {
  readonly id = 'l1-text-detector';
  readonly name = 'L1 Bilingual Text Statistical, ONNX & Sidecar Detector';
  readonly version = '0.3.0';
  readonly description =
    '中英双语零编译文本取证插件（短文本/代码拒识 + 真实 ONNX 推理闭环 + 可选 GPU Sidecar 桥接）';
  readonly layer = 'L1' as const;
  readonly supportedModalities: Array<'text'> = ['text'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Runs zero-dependency stylometric baseline out of the box;
    // ONNX assets are pulled lazily when explicitly requested.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const text = (input.text ?? '').trim();

    if (text.length < MIN_TEXT_LENGTH) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'statistical',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: `文本长度仅 ${text.length} 字符（低于 ${MIN_TEXT_LENGTH} 字符安全阈值），为防止误报已主动拒识。`,
        warnings: [
          `短文本（< ${MIN_TEXT_LENGTH} 字）缺乏足够统计自由度，严禁给出高置信度 AI 判定。`,
        ],
        references: [
          ACADEMIC_REFERENCES.GLTR_2019,
          ACADEMIC_REFERENCES.MPU_2024,
        ],
        artifacts: {
          metadata_fields: {
            char_count: text.length,
            abstain_reason: 'too_short',
          },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    if (isLikelySourceCode(text)) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'statistical',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary:
          '检测到输入主要为程序源代码，常规自然语言统计检测极易误报，已主动拒识。',
        warnings: ['纯代码文本不适用通用 AIGC 文本检测模型。'],
        references: [ACADEMIC_REFERENCES.GLTR_2019],
        artifacts: {
          metadata_fields: {
            char_count: text.length,
            abstain_reason: 'source_code',
          },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const script = detectPrimaryTextScript(text);
    const preferredAsset =
      script === 'zh' ? MPU_ZH_ONNX_ASSET : DESKLIB_ONNX_ASSET;
    const maxSeqLen = preferredAsset.id === DESKLIB_ONNX_ASSET.id ? 768 : 512;

    const onnxRuntimeInfo = await defaultOnnxSessionManager.getRuntimeInfo();
    const localModelPath = context.assetManager.resolveAssetPath(
      preferredAsset.id,
    );

    // Attempt real local ONNX inference when both runtime and local model + tokenizer.json exist
    let onnxScore: number | null = null;
    if (onnxRuntimeInfo.available && localModelPath) {
      const encoded = await encodeTextForOnnx(text, localModelPath, maxSeqLen);
      if (encoded) {
        try {
          const outputs = await defaultOnnxSessionManager.run(
            localModelPath,
            encoded.feeds,
          );
          if (outputs) {
            const firstOut = Object.values(outputs)[0];
            if (firstOut) {
              onnxScore = logitsToAiProbability(firstOut.data);
            }
          }
        } catch {
          // Graceful fallback to stylometry / sidecar if ONNX inference errors
        }
      }
    }

    const sidecarResult =
      !context.options.disableL2 && defaultSidecarClient.isConfigured()
        ? await defaultSidecarClient.analyzeText(text, 'auto')
        : null;

    const tokens = tokenizeMixed(text);
    const sentences = splitSentences(text);
    const uniqueTokens = new Set(tokens);
    const ttr = tokens.length > 0 ? uniqueTokens.size / tokens.length : 0;
    const entropy = shannonEntropy(tokens);

    const sentLengths = sentences.map((s) => tokenizeMixed(s).length);
    const meanLen =
      sentLengths.length > 0
        ? sentLengths.reduce((a, b) => a + b, 0) / sentLengths.length
        : 0;
    const variance =
      sentLengths.length > 1
        ? sentLengths.reduce((acc, len) => acc + (len - meanLen) ** 2, 0) /
          sentLengths.length
        : 0;
    const burstinessCv = meanLen > 0 ? Math.sqrt(variance) / meanLen : 0;

    const lowerText = text.toLowerCase();
    const matchedZh = AI_DISCOURSE_MARKERS_ZH.filter((m) => text.includes(m));
    const matchedEn = AI_DISCOURSE_MARKERS_EN.filter((m) =>
      lowerText.includes(m),
    );
    const matchedMarkers = [...matchedZh, ...matchedEn];
    const markerDensity = matchedMarkers.length / Math.max(1, sentences.length);

    const listLines = text
      .split(/\r?\n/)
      .filter((l) => /^\s*(\d+\.|[-*•])\s+/.test(l)).length;
    const hasHeavyListFormatting = listLines >= 3;

    let stylometryScore = 0.42;
    if (sentences.length >= 3) {
      if (burstinessCv < 0.25) stylometryScore += 0.16;
      else if (burstinessCv < 0.4) stylometryScore += 0.06;
      else if (burstinessCv > 0.65) stylometryScore -= 0.16;
    }
    stylometryScore += Math.min(
      0.28,
      matchedMarkers.length * 0.09 + markerDensity * 0.15,
    );
    if (tokens.length >= 80) {
      if (ttr < 0.48) stylometryScore += 0.08;
      else if (ttr > 0.72) stylometryScore -= 0.1;
    }
    if (hasHeavyListFormatting) stylometryScore += 0.07;
    if (entropy > 6.8) stylometryScore -= 0.08;

    const boundedStylometry = Math.min(0.92, Math.max(0.08, stylometryScore));

    // Fusion priority: Sidecar + ONNX > ONNX + Stylometry > Sidecar + Stylometry > Stylometry
    let rawScore: number;
    let mode: string;
    if (onnxScore !== null && sidecarResult) {
      rawScore = Number(
        (0.45 * onnxScore + 0.45 * sidecarResult.score + 0.1 * boundedStylometry).toFixed(4),
      );
      mode = `onnx_plus_sidecar_${sidecarResult.detector}`;
    } else if (onnxScore !== null) {
      rawScore = Number((0.82 * onnxScore + 0.18 * boundedStylometry).toFixed(4));
      mode = `onnx_live_${preferredAsset.id}`;
    } else if (sidecarResult) {
      rawScore = Number(
        (0.75 * sidecarResult.score + 0.25 * boundedStylometry).toFixed(4),
      );
      mode = `hybrid_sidecar_${sidecarResult.detector}`;
    } else {
      rawScore = Number(boundedStylometry.toFixed(4));
      mode = 'stylometry_baseline';
    }

    const lengthFactor = Math.min(1, text.length / 400);
    const reliability = Number(
      (onnxScore !== null || sidecarResult
        ? Math.min(0.94, 0.8 + 0.14 * lengthFactor)
        : 0.45 + 0.35 * lengthFactor
      ).toFixed(2),
    );

    const summaryParts: string[] = [
      `L1 文本取证完成（语言路由: ${script}，模式: ${mode}，字符数: ${text.length}，句长突发性 CV: ${burstinessCv.toFixed(2)}，词元熵: ${entropy.toFixed(2)} bits）。`,
    ];
    if (onnxScore !== null) {
      summaryParts.push(
        `本地 ONNX 模型（${preferredAsset.id}）AI 概率: ${(onnxScore * 100).toFixed(1)}%。`,
      );
    }
    if (sidecarResult?.summary) {
      summaryParts.push(`GPU Sidecar 结论: ${sidecarResult.summary}`);
    }
    if (matchedMarkers.length > 0) {
      summaryParts.push(
        `命中 ${matchedMarkers.length} 处高频 LLM 话语衔接模板（${matchedMarkers.slice(0, 4).join('、')}）。`,
      );
    }

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'statistical',
      raw_score: rawScore,
      reliability,
      is_hard_ai_signature: false,
      abstained: false,
      summary: summaryParts.join(' '),
      warnings: [
        '经人工润色或二次改写后，统计与分类模型的检测准确率会明显下降；疑难样本建议开启 L2 深度推理或 D&R 恢复一致性校验。',
      ],
      references: [
        ACADEMIC_REFERENCES.GLTR_2019,
        ACADEMIC_REFERENCES.MPU_2024,
        ...(sidecarResult
          ? [
              ACADEMIC_REFERENCES.FAST_DETECTGPT_2024,
              ACADEMIC_REFERENCES.LASTDE_2025,
            ]
          : []),
      ],
      artifacts: {
        metadata_fields: {
          mode,
          inference_backend:
            onnxScore !== null
              ? 'onnx'
              : sidecarResult
                ? 'sidecar'
                : 'heuristic',
          detected_script: script,
          routed_onnx_asset: preferredAsset.id,
          onnx_runtime_available: onnxRuntimeInfo.available,
          onnx_model_present: Boolean(localModelPath),
          onnx_live_score: onnxScore,
          sidecar_used: Boolean(sidecarResult),
          char_count: text.length,
          token_count: tokens.length,
          sentence_count: sentences.length,
          burstiness_cv: Number(burstinessCv.toFixed(4)),
          type_token_ratio: Number(ttr.toFixed(4)),
          shannon_entropy: Number(entropy.toFixed(4)),
          matched_discourse_markers: matchedMarkers,
          list_line_count: listLines,
        },
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: Math.round(performance.now() - start),
    };
  }
}
