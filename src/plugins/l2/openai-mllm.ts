import { readFile } from 'node:fs/promises';
import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type {
  BoundingBox,
  MediaInput,
  PluginEvidence,
} from '../../core/schema.js';
import {
  L2_IMAGE_PROMPT_TEMPLATES,
  type L2PromptPreset,
} from './prompt-templates.js';

interface L2ParsedResponse {
  ai_probability: number;
  local_tampering_score: number | null;
  domain_tag: string | null;
  reasoning: string;
  signals: string[];
  bounding_boxes: BoundingBox[];
}

interface OpenAiChatResponse {
  choices?: Array<{
    message?: {
      content?: string;
    };
  }>;
}

function sanitizeBoundingBoxes(raw: unknown): BoundingBox[] {
  if (!Array.isArray(raw)) return [];
  const boxes: BoundingBox[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as Record<string, unknown>;
    const x = Number(obj.x);
    const y = Number(obj.y);
    const width = Number(obj.width);
    const height = Number(obj.height);
    if (
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      Number.isFinite(width) &&
      Number.isFinite(height) &&
      width > 0 &&
      height > 0
    ) {
      boxes.push({
        x,
        y,
        width,
        height,
        label: typeof obj.label === 'string' ? obj.label : undefined,
        score:
          typeof obj.score === 'number' && Number.isFinite(obj.score)
            ? Math.min(1, Math.max(0, obj.score))
            : undefined,
      });
    }
  }
  return boxes.slice(0, 12);
}

function parseJsonFromContent(content: string): L2ParsedResponse | null {
  const jsonMatch = content.match(/\{[\s\S]*\}/);
  if (!jsonMatch) return null;
  try {
    const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;
    if (
      typeof parsed.ai_probability === 'number' &&
      typeof parsed.reasoning === 'string'
    ) {
      const localScore =
        typeof parsed.local_tampering_score === 'number' &&
        Number.isFinite(parsed.local_tampering_score)
          ? Math.min(1, Math.max(0, parsed.local_tampering_score))
          : null;
      return {
        ai_probability: Math.min(1, Math.max(0, parsed.ai_probability)),
        local_tampering_score: localScore,
        domain_tag:
          typeof parsed.domain_tag === 'string' ? parsed.domain_tag : null,
        reasoning: parsed.reasoning,
        signals: Array.isArray(parsed.signals)
          ? parsed.signals.map(String)
          : [],
        bounding_boxes: sanitizeBoundingBoxes(parsed.bounding_boxes),
      };
    }
  } catch {
    return null;
  }
  return null;
}

function summarizePriorForensicClues(priorEvidences: PluginEvidence[]): string {
  if (!priorEvidences || priorEvidences.length === 0) return '';
  const lines: string[] = [];
  for (const ev of priorEvidences) {
    if (ev.abstained) continue;
    const scoreText =
      ev.raw_score !== null ? `${(ev.raw_score * 100).toFixed(1)}%` : 'N/A';
    lines.push(`- [${ev.layer}/${ev.plugin_id}] (score=${scoreText}): ${ev.summary}`);
  }
  if (lines.length === 0) return '';
  return `\n\n[前置 L0/L1 取证线索]\n${lines.join('\n')}`;
}

/**
 * L2 Stateless OpenAI-Compatible Deep Reasoning Plugin.
 * Connects to local Ollama / vLLM / MLX-LM or cloud OpenAI-compatible APIs.
 * - Injects L0/L1 prior forensic clues into the MLLM prompt context
 * - Parses FakeShield-style domain_tag, local_tampering_score, and bounding_boxes
 */
export class L2OpenAiMllmPlugin implements ForensicPlugin {
  readonly id = 'l2-openai-mllm';
  readonly name = 'L2 OpenAI-Compatible Deep Forensic Adapter';
  readonly version = '0.2.0';
  readonly description =
    '无状态 OpenAI 兼容协议深度取证适配器（自动注入 L0/L1 前置证据、输出领域标签、局部篡改坐标与可解释报告）';
  readonly layer = 'L2' as const;
  readonly supportedModalities: Array<'text' | 'image'> = ['text', 'image'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Stateless HTTP adapter; no local weights required.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const cfg = context.options.l2Config;
    const baseUrl = (
      cfg?.baseUrl ??
      process.env.VERITRACE_L2_BASE_URL ??
      ''
    ).replace(/\/+$/, '');
    const apiKey = cfg?.apiKey ?? process.env.VERITRACE_L2_API_KEY ?? '';
    const model =
      input.mediaType === 'image'
        ? (cfg?.visionModel ??
          process.env.VERITRACE_L2_VISION_MODEL ??
          cfg?.model ??
          process.env.VERITRACE_L2_MODEL ??
          'gpt-4o-mini')
        : (cfg?.model ?? process.env.VERITRACE_L2_MODEL ?? 'gpt-4o-mini');

    if (!baseUrl) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'mllm_reasoning',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary:
          '未配置 L2 推理端点（VERITRACE_L2_BASE_URL），已跳过深度推理。可配置本地 Ollama 或云端 OpenAI 兼容 API 启用。',
        warnings: [],
        references:
          input.mediaType === 'image'
            ? [
                ACADEMIC_REFERENCES.MLLM_FORENSICS_2024,
                ACADEMIC_REFERENCES.FAKESHIELD_2025,
              ]
            : [
                ACADEMIC_REFERENCES.FAST_DETECTGPT_2024,
                ACADEMIC_REFERENCES.BINOCULARS_2024,
              ],
        artifacts: {
          metadata_fields: { configured: false },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const preset: L2PromptPreset =
      context.options.l2PromptPreset ?? 'general';
    const priorSummary = summarizePriorForensicClues(context.priorEvidences);
    const messages = await this.buildMessages(input, preset, priorSummary);

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model,
        temperature: 0.1,
        messages,
      }),
      signal: AbortSignal.timeout(45_000),
    });

    if (!response.ok) {
      const errText = await response.text().catch(() => '');
      throw new Error(
        `L2 endpoint returned HTTP ${response.status}: ${errText.slice(0, 200)}`,
      );
    }

    const data = (await response.json()) as OpenAiChatResponse;
    const rawContent = data.choices?.[0]?.message?.content ?? '';
    const parsed = parseJsonFromContent(rawContent);
    const latencyMs = Math.round(performance.now() - start);

    const refs =
      input.mediaType === 'image'
        ? [
            ACADEMIC_REFERENCES.MLLM_FORENSICS_2024,
            ACADEMIC_REFERENCES.FAKESHIELD_2025,
            ACADEMIC_REFERENCES.COMMUNITY_FORENSICS_2025,
          ]
        : [
            ACADEMIC_REFERENCES.FAST_DETECTGPT_2024,
            ACADEMIC_REFERENCES.BINOCULARS_2024,
          ];

    if (!parsed) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'mllm_reasoning',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: `L2 模型（${model}）返回了非结构化内容，已记录原文但不计入分数校准。`,
        warnings: ['L2 模型未按 JSON Schema 输出结构化概率。'],
        references: refs,
        artifacts: {
          metadata_fields: { model, raw_response: rawContent.slice(0, 1000) },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: latencyMs,
      };
    }

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'mllm_reasoning',
      raw_score: Number(parsed.ai_probability.toFixed(4)),
      reliability: 0.8,
      is_hard_ai_signature: false,
      abstained: false,
      summary: parsed.reasoning,
      warnings:
        input.mediaType === 'image'
          ? [
              'MLLM 视觉取证擅长语义与物理逻辑缺陷解释，但存在一定主观误报，需结合 L0/L1 综合研判（Jia et al., CVPRW 2024）。',
            ]
          : [],
      references: refs,
      artifacts: {
        metadata_fields: {
          model,
          endpoint: baseUrl,
          preset,
          domain_tag: parsed.domain_tag,
          local_tampering_score: parsed.local_tampering_score,
          signals: parsed.signals,
        },
        bounding_boxes: parsed.bounding_boxes,
        timestamps_sec: [],
      },
      latency_ms: latencyMs,
    };
  }

  private async buildMessages(
    input: MediaInput,
    preset: L2PromptPreset,
    priorSummary: string,
  ): Promise<Array<{ role: string; content: unknown }>> {
    if (input.mediaType === 'text') {
      return [
        {
          role: 'system',
          content:
            'You are a forensic linguist specializing in AI-generated text detection. Return ONLY a strict JSON object with keys: "ai_probability" (number between 0.0 and 1.0), "reasoning" (concise Chinese forensic explanation), and "signals" (array of short concrete linguistic indicators). Avoid overconfidence on edited or ambiguous text.',
        },
        {
          role: 'user',
          content: `请对以下待检文本进行 AI 生成特征取证分析，严格输出 JSON：${priorSummary}\n\n${(input.text ?? '').slice(0, 6000)}`,
        },
      ];
    }

    const template =
      L2_IMAGE_PROMPT_TEMPLATES[preset] ?? L2_IMAGE_PROMPT_TEMPLATES.general;
    let buf = input.buffer;
    if (!buf && input.filePath) {
      buf = await readFile(input.filePath);
    }
    if (!buf) {
      throw new Error('No image bytes available for L2 vision analysis');
    }
    const mime = input.mimeType ?? 'image/jpeg';
    const dataUrl = `data:${mime};base64,${buf.toString('base64')}`;

    return [
      {
        role: 'system',
        content: template.systemPrompt,
      },
      {
        role: 'user',
        content: [
          {
            type: 'text',
            text: `${template.userPrompt}${priorSummary}`,
          },
          {
            type: 'image_url',
            image_url: { url: dataUrl },
          },
        ],
      },
    ];
  }
}
