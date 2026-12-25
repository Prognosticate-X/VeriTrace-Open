import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';

function tokenizeForRecovery(text: string): string[] {
  return text.match(/[A-Za-z0-9']+|[.,!?;:，。！？；：]|[\u4e00-\u9fff]/g) ?? [];
}

/**
 * Deterministic PRNG (Mulberry32) so Within-Chunk Shuffling (WCS) is reproducible.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Within-Chunk Shuffling (WCS) from D&R (Sun et al., ICLR 2026).
 * Partitions tokens into local windows of `chunkSize` and shuffles tokens inside each window,
 * disrupting local syntax while preserving global topic context for single-call LLM recovery.
 */
export function withinChunkShuffle(
  text: string,
  chunkSize = 6,
  seed = 2026,
): string {
  const tokens = tokenizeForRecovery(text);
  if (tokens.length <= 2) return text;
  const rng = mulberry32(seed);
  const effectiveChunk = Math.max(2, chunkSize);
  const shuffled: string[] = [];

  for (let i = 0; i < tokens.length; i += effectiveChunk) {
    const window = tokens.slice(i, i + effectiveChunk);
    for (let j = window.length - 1; j > 0; j--) {
      const k = Math.floor(rng() * (j + 1));
      [window[j], window[k]] = [window[k], window[j]];
    }
    shuffled.push(...window);
  }

  // Rejoin cleanly without inserting spaces between CJK characters
  let out = '';
  for (let i = 0; i < shuffled.length; i++) {
    const curr = shuffled[i];
    const prev = i > 0 ? shuffled[i - 1] : '';
    const needSpace =
      i > 0 && /[A-Za-z0-9']$/.test(prev) && /^[A-Za-z0-9']/.test(curr);
    out += (needSpace ? ' ' : '') + curr;
  }
  return out;
}

export interface RecoverySimilarityMetrics {
  unigramF1: number;
  bigramF1: number;
  /** Combined recovery concentration proxy in [0, 1]; higher = closer to LLM posterior */
  recoveryScore: number;
}

/**
 * Computes token unigram + bigram F1 similarity between original text and LLM-recovered text.
 * Per D&R (ICLR 2026), AI-generated prose exhibits higher posterior concentration and is
 * recovered much more faithfully by an LLM after Within-Chunk Shuffling than human prose.
 */
export function computeRecoverySimilarity(
  original: string,
  recovered: string,
): RecoverySimilarityMetrics {
  const origTokens = tokenizeForRecovery(original.toLowerCase());
  const recTokens = tokenizeForRecovery(recovered.toLowerCase());

  if (origTokens.length === 0 || recTokens.length === 0) {
    return { unigramF1: 0, bigramF1: 0, recoveryScore: 0.5 };
  }

  const multisetF1 = (a: string[], b: string[]): number => {
    if (a.length === 0 || b.length === 0) return 0;
    const counts = new Map<string, number>();
    for (const item of a) counts.set(item, (counts.get(item) ?? 0) + 1);
    let overlap = 0;
    for (const item of b) {
      const c = counts.get(item) ?? 0;
      if (c > 0) {
        overlap++;
        counts.set(item, c - 1);
      }
    }
    const precision = overlap / b.length;
    const recall = overlap / a.length;
    return precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  };

  const makeBigrams = (toks: string[]): string[] => {
    const out: string[] = [];
    for (let i = 0; i < toks.length - 1; i++) {
      out.push(`${toks[i]}__${toks[i + 1]}`);
    }
    return out;
  };

  const unigramF1 = multisetF1(origTokens, recTokens);
  const bigramF1 = multisetF1(makeBigrams(origTokens), makeBigrams(recTokens));
  // Bigram order restoration carries stronger signal than bag-of-words overlap
  const recoveryScore = Math.min(0.95, Math.max(0.05, 0.35 * unigramF1 + 0.65 * bigramF1));

  return {
    unigramF1: Number(unigramF1.toFixed(4)),
    bigramF1: Number(bigramF1.toFixed(4)),
    recoveryScore: Number(recoveryScore.toFixed(4)),
  };
}

/**
 * L2 Black-Box Text Recovery Consistency Plugin implementing D&R (Sun et al., ICLR 2026).
 * Requires only a single standard OpenAI-compatible chat completion call (no `logprobs` needed),
 * making it compatible with Ollama, vLLM, DeepSeek, Qwen, and OpenAI endpoints.
 */
export class L2TextRecoveryPlugin implements ForensicPlugin {
  readonly id = 'l2-text-dr-recovery';
  readonly name = 'L2 D&R Single-Call Text Recovery Detector (ICLR 2026)';
  readonly version = '0.1.0';
  readonly description =
    '基于 ICLR 2026 D&R 论文的黑盒文本恢复一致性检测：局部窗口打乱 + 单次 LLM 恢复相似度，无需 logprobs';
  readonly layer = 'L2' as const;
  readonly supportedModalities: Array<'text'> = ['text'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Stateless HTTP plugin
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const text = (input.text ?? '').trim();

    const baseUrl =
      context.options.l2Config?.baseUrl ?? process.env.VERITRACE_L2_BASE_URL;
    const apiKey =
      context.options.l2Config?.apiKey ??
      process.env.VERITRACE_L2_API_KEY ??
      'ollama';
    const model =
      context.options.l2Config?.model ??
      process.env.VERITRACE_L2_MODEL ??
      'qwen2.5:7b';

    if (!baseUrl || text.length < 80) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'mllm_reasoning',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: !baseUrl
          ? '未配置 VERITRACE_L2_BASE_URL，已跳过 L2 D&R 恢复一致性检测。'
          : '文本短于 80 字符，跳过 L2 D&R 恢复一致性检测。',
        warnings: [],
        references: [ACADEMIC_REFERENCES.DR_RECOVERY_2026],
        artifacts: {
          metadata_fields: { skipped: true },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const excerpt = text.slice(0, 1200);
    const shuffled = withinChunkShuffle(excerpt, 6, 2026);
    const endpoint = `${baseUrl.replace(/\/+$/, '')}/chat/completions`;

    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        temperature: 0.0,
        messages: [
          {
            role: 'system',
            content:
              'Restore the original word order of the locally shuffled text below. Do not add commentary or explanations; output ONLY the restored text.',
          },
          { role: 'user', content: shuffled },
        ],
      }),
    });

    if (!res.ok) {
      throw new Error(`D&R recovery endpoint HTTP ${res.status}`);
    }

    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const recovered = data.choices?.[0]?.message?.content?.trim() ?? '';
    const metrics = computeRecoverySimilarity(excerpt, recovered);

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'mllm_reasoning',
      raw_score: metrics.recoveryScore,
      reliability: 0.78,
      is_hard_ai_signature: false,
      abstained: false,
      summary: `L2 D&R 黑盒恢复一致性检测完成（模型: ${model}，Unigram F1: ${(metrics.unigramF1 * 100).toFixed(1)}%，Bigram F1: ${(metrics.bigramF1 * 100).toFixed(1)}%，恢复一致性得分: ${(metrics.recoveryScore * 100).toFixed(1)}%）。`,
      warnings: [
        '高度套路化的人类公文或模板文本也可能出现较高恢复相似度，请结合 L1 分类器综合判断。',
      ],
      references: [ACADEMIC_REFERENCES.DR_RECOVERY_2026],
      artifacts: {
        metadata_fields: {
          model,
          unigram_f1: metrics.unigramF1,
          bigram_f1: metrics.bigramF1,
          recovery_score: metrics.recoveryScore,
        },
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: Math.round(performance.now() - start),
    };
  }
}
