import type {
  AssetDescriptor,
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';

/**
 * Optional ONNX asset descriptor for RADAR (Hu et al., NeurIPS 2023) RoBERTa detector.
 * Pulled lazily via Asset Manager when ONNX mode is enabled; never committed to Git.
 */
export const RADAR_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-text-radar-onnx',
  name: 'RADAR RoBERTa-Large Quantized ONNX',
  version: '1.0.0',
  fileName: 'models/text/radar-roberta-int8.onnx',
  url: 'https://huggingface.co/TrustSafeAI/RADAR-Vicuna-7B/resolve/main/onnx/model_quantized.onnx',
  mirrorUrl:
    'https://hf-mirror.com/TrustSafeAI/RADAR-Vicuna-7B/resolve/main/onnx/model_quantized.onnx',
  sha256: '',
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
  'in today\'s fast-paced',
  'testament to',
  'a tapestry of',
  'comprehensive overview',
  'paramount importance',
  'plays a crucial role',
  'pivotal role',
  'in summary',
];

/**
 * Detects whether the input is predominantly source code so we abstain
 * instead of issuing false-positive AI verdicts on code snippets.
 */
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

  return codeLineRatio >= 0.45 || (symbolDensity >= 0.08 && codeLineRatio >= 0.25);
}

function tokenizeMixed(text: string): string[] {
  // Split into English/numeric words OR individual CJK characters
  const matches = text
    .toLowerCase()
    .match(/[a-z0-9']+|[\u4e00-\u9fff]/g);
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
 * L1 Text Forensics Plugin.
 * Implements strict short-text (<50 chars) & source-code abstention guardrails,
 * plus a zero-compile stylometric & entropy statistical baseline grounded in
 * GLTR (ACL 2019) and ready for RADAR (NeurIPS 2023) ONNX model acceleration.
 */
export class L1TextDetectorPlugin implements ForensicPlugin {
  readonly id = 'l1-text-detector';
  readonly name = 'L1 Text Statistical & ONNX Detector';
  readonly version = '0.1.0';
  readonly description =
    '零编译文本统计特征初筛器（突发性/词汇熵/话语模板密度），支持短文本与代码防误报拒识，预留 RADAR ONNX 权重加速槽位';
  readonly layer = 'L1' as const;
  readonly supportedModalities: Array<'text'> = ['text'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Runs zero-dependency statistical baseline out of the box;
    // ONNX asset is optional and pulled only when explicitly requested.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const text = (input.text ?? '').trim();

    // Guardrail 1: Short text abstention (< 50 chars)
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
          ACADEMIC_REFERENCES.RADAR_2023,
        ],
        artifacts: {
          metadata_fields: { char_count: text.length, abstain_reason: 'too_short' },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    // Guardrail 2: Pure source code abstention
    if (isLikelySourceCode(text)) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'statistical',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: '检测到输入主要为程序源代码，常规自然语言统计检测极易误报，已主动拒识。',
        warnings: ['纯代码文本不适用通用 AIGC 文本检测模型。'],
        references: [ACADEMIC_REFERENCES.GLTR_2019],
        artifacts: {
          metadata_fields: { char_count: text.length, abstain_reason: 'source_code' },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const tokens = tokenizeMixed(text);
    const sentences = splitSentences(text);
    const uniqueTokens = new Set(tokens);
    const ttr = tokens.length > 0 ? uniqueTokens.size / tokens.length : 0;
    const entropy = shannonEntropy(tokens);

    // Sentence length burstiness (coefficient of variation)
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

    // Formulaic LLM discourse markers
    const lowerText = text.toLowerCase();
    const matchedZh = AI_DISCOURSE_MARKERS_ZH.filter((m) => text.includes(m));
    const matchedEn = AI_DISCOURSE_MARKERS_EN.filter((m) =>
      lowerText.includes(m),
    );
    const matchedMarkers = [...matchedZh, ...matchedEn];
    const markerDensity =
      matchedMarkers.length / Math.max(1, sentences.length);

    // Structured bullet/list regularity (LLMs frequently output symmetric numbered/bulleted lists)
    const listLines = text
      .split(/\r?\n/)
      .filter((l) => /^\s*(\d+\.|[-*•])\s+/.test(l)).length;
    const hasHeavyListFormatting = listLines >= 3;

    // Combine interpretable signals into a bounded [0.05, 0.92] score
    let score = 0.42;

    // Low burstiness (very uniform sentence lengths) pushes toward AI
    if (sentences.length >= 3) {
      if (burstinessCv < 0.25) score += 0.16;
      else if (burstinessCv < 0.4) score += 0.06;
      else if (burstinessCv > 0.65) score -= 0.16;
    }

    // Discourse markers strongly correlate with unedited LLM prose
    score += Math.min(0.28, matchedMarkers.length * 0.09 + markerDensity * 0.15);

    // Moderate-to-low lexical diversity on longer passages
    if (tokens.length >= 80) {
      if (ttr < 0.48) score += 0.08;
      else if (ttr > 0.72) score -= 0.1;
    }

    if (hasHeavyListFormatting) {
      score += 0.07;
    }

    // Very high entropy / quirky human phrasing lowers score
    if (entropy > 6.8) {
      score -= 0.08;
    }

    const rawScore = Number(Math.min(0.92, Math.max(0.08, score)).toFixed(4));
    const onnxModelPresent = context.assetManager.hasAsset(RADAR_ONNX_ASSET.id);

    // Reliability scales with text length (longer texts have higher statistical stability)
    const lengthFactor = Math.min(1, text.length / 400);
    const reliability = Number((0.45 + 0.35 * lengthFactor).toFixed(2));

    const summaryParts: string[] = [
      `L1 统计特征初筛完成（字符数: ${text.length}，句子数: ${sentences.length}，句长变异系数 Burstiness CV: ${burstinessCv.toFixed(2)}，词元熵: ${entropy.toFixed(2)} bits）。`,
    ];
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
        '经人工润色或二次改写后，统计与分类模型的检测准确率会明显下降；疑难样本建议开启 L2 深度推理。',
      ],
      references: [
        ACADEMIC_REFERENCES.GLTR_2019,
        ACADEMIC_REFERENCES.RADAR_2023,
      ],
      artifacts: {
        metadata_fields: {
          mode: onnxModelPresent ? 'onnx_ready_plus_stylometry' : 'stylometry_baseline',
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
