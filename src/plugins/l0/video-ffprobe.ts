import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { promisify } from 'node:util';
import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';

const execFileAsync = promisify(execFile);

const AI_VIDEO_PATTERNS: Array<{ label: string; pattern: RegExp }> = [
  { label: 'OpenAI Sora', pattern: /\bsora\b|openai/i },
  { label: 'Runway Gen', pattern: /runwayml|runway\s*gen/i },
  { label: 'Kling (可灵)', pattern: /kling|kuaishou.*ai/i },
  { label: 'Luma Dream Machine', pattern: /luma\s*dream|lumalabs/i },
  { label: 'Pika Labs', pattern: /pika\s*labs|pika\.art/i },
  { label: 'Vidu / Hailuo / Wan', pattern: /\bvidu\b|hailuo|minimax|wan2\./i },
  { label: 'ComfyUI Video', pattern: /comfyui|animatediff|svd/i },
];

interface FfprobeOutput {
  format?: {
    format_name?: string;
    duration?: string;
    bit_rate?: string;
    tags?: Record<string, string>;
  };
  streams?: Array<{
    codec_type?: string;
    codec_name?: string;
    width?: number;
    height?: number;
    r_frame_rate?: string;
    tags?: Record<string, string>;
  }>;
}

/**
 * L0 Video Container Fingerprint Inspector using `ffprobe` (with pure-TS MP4 header fallback).
 */
export class L0VideoFfprobePlugin implements ForensicPlugin {
  readonly id = 'l0-video-ffprobe';
  readonly name = 'FFprobe Video Container Inspector';
  readonly version = '0.1.0';
  readonly description =
    '基于静态 ffprobe（或纯 TS MP4 容器降级扫描）提取视频编码器指纹与 AI 生成器标签';
  readonly layer = 'L0' as const;
  readonly supportedModalities: Array<'video'> = ['video'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Uses cached static ffprobe if registered, else system ffprobe, else pure-TS fallback.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const ffprobeBin =
      context.assetManager.resolveAssetPath('ffprobe') ?? 'ffprobe';

    let probeData: FfprobeOutput | null = null;
    let usedFallback = false;

    if (input.filePath) {
      try {
        const { stdout } = await execFileAsync(
          ffprobeBin,
          [
            '-v',
            'quiet',
            '-print_format',
            'json',
            '-show_format',
            '-show_streams',
            input.filePath,
          ],
          { timeout: 10_000, maxBuffer: 2 * 1024 * 1024 },
        );
        probeData = JSON.parse(stdout) as FfprobeOutput;
      } catch {
        usedFallback = true;
      }
    } else {
      usedFallback = true;
    }

    let rawMetadataText = '';
    const metadataFields: Record<string, unknown> = {};

    if (probeData) {
      rawMetadataText = JSON.stringify(probeData);
      const videoStream = probeData.streams?.find(
        (s) => s.codec_type === 'video',
      );
      metadataFields.format_name = probeData.format?.format_name ?? null;
      metadataFields.duration_sec = probeData.format?.duration
        ? Number(probeData.format.duration)
        : null;
      metadataFields.encoder = probeData.format?.tags?.encoder ?? null;
      metadataFields.video_codec = videoStream?.codec_name ?? null;
      metadataFields.resolution =
        videoStream?.width && videoStream?.height
          ? `${videoStream.width}x${videoStream.height}`
          : null;
      metadataFields.fps = videoStream?.r_frame_rate ?? null;
      metadataFields.format_tags = probeData.format?.tags ?? {};
    } else {
      // Pure-TS fallback: inspect first 256KB + last 256KB of MP4/MOV buffer for moov/udta tags
      let buf = input.buffer;
      if (!buf && input.filePath) {
        buf = await readFile(input.filePath);
      }
      if (buf && buf.length > 0) {
        const head = buf.subarray(0, Math.min(buf.length, 262_144));
        const tail =
          buf.length > 262_144
            ? buf.subarray(Math.max(0, buf.length - 262_144))
            : Buffer.alloc(0);
        rawMetadataText =
          head.toString('latin1') + '\n' + tail.toString('latin1');
        metadataFields.fallback_mode = 'pure_ts_container_scan';
        metadataFields.major_brand =
          buf.length >= 12 && buf.subarray(4, 8).toString('ascii') === 'ftyp'
            ? buf.subarray(8, 12).toString('ascii')
            : null;
      }
    }

    const matchedAiGenerators = AI_VIDEO_PATTERNS.filter(({ pattern }) =>
      pattern.test(rawMetadataText),
    ).map(({ label }) => label);

    const latencyMs = Math.round(performance.now() - start);
    const warnings = usedFallback
      ? ['未检测到本机 ffprobe，已降级为纯 TS 容器头部扫描；建议通过 Asset Manager 拉取静态 ffprobe。']
      : [];

    if (matchedAiGenerators.length > 0) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: 0.96,
        reliability: 0.9,
        is_hard_ai_signature: true,
        abstained: false,
        summary: `在视频容器元数据中发现明确的 AI 视频生成器指纹：${matchedAiGenerators.join('、')}。`,
        warnings,
        references: [],
        artifacts: {
          metadata_fields: {
            ...metadataFields,
            matched_ai_generators: matchedAiGenerators,
          },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: latencyMs,
      };
    }

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'hard_metadata',
      raw_score: null,
      reliability: 0,
      is_hard_ai_signature: false,
      abstained: true,
      summary: usedFallback
        ? '纯 TS 容器扫描未发现明确 AI 生成器标签，建议进入抽帧视觉检测管线。'
        : `FFprobe 容器解析完成（编码器: ${String(metadataFields.encoder ?? '未知')}，分辨率: ${String(metadataFields.resolution ?? '未知')}），未发现明确 AI 标签。`,
      warnings,
      references: [],
      artifacts: {
        metadata_fields: metadataFields,
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: latencyMs,
    };
  }
}
