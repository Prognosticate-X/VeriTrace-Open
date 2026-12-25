import { readFile } from 'node:fs/promises';
import { inflateSync } from 'node:zlib';
import exifr from 'exifr';
import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';

const AI_SOFTWARE_PATTERNS: Array<{ label: string; pattern: RegExp }> = [
  { label: 'Stable Diffusion / A1111', pattern: /stable\s*diffusion|automatic1111|sd-webui|negative prompt:/i },
  { label: 'ComfyUI', pattern: /comfyui|"class_type"\s*:\s*"KSampler"/i },
  { label: 'Midjourney', pattern: /midjourney|--ar\s+\d+:\d+|--v\s+\d/i },
  { label: 'NovelAI', pattern: /novelai/i },
  { label: 'DALL-E / OpenAI', pattern: /dall[\s-]*e|openai/i },
  { label: 'Adobe Firefly / GenAI', pattern: /adobe\s*firefly|trainedAlgorithmicMedia/i },
  { label: 'Flux / Black Forest Labs', pattern: /black\s*forest\s*labs|flux\.1/i },
  { label: 'InvokeAI', pattern: /invokeai/i },
  { label: 'Fooocus', pattern: /fooocus/i },
];

/**
 * Pure-TS PNG tEXt / iTXt / zTXt chunk extractor.
 * Captures Stable Diffusion `parameters`, ComfyUI `prompt`/`workflow`, and NovelAI tags.
 */
function extractPngTextChunks(buf: Buffer): Record<string, string> {
  const result: Record<string, string> = {};
  if (
    buf.length < 8 ||
    buf[0] !== 0x89 ||
    buf[1] !== 0x50 ||
    buf[2] !== 0x4e ||
    buf[3] !== 0x47
  ) {
    return result;
  }

  let offset = 8;
  while (offset + 12 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd > buf.length) break;

    const data = buf.subarray(dataStart, dataEnd);
    if (type === 'tEXt') {
      const nul = data.indexOf(0);
      if (nul > 0) {
        const key = data.subarray(0, nul).toString('latin1');
        const val = data.subarray(nul + 1).toString('latin1');
        result[key] = val.slice(0, 4000);
      }
    } else if (type === 'zTXt') {
      const nul = data.indexOf(0);
      if (nul > 0 && nul + 2 < data.length) {
        const key = data.subarray(0, nul).toString('latin1');
        try {
          const inflated = inflateSync(data.subarray(nul + 2)).toString('utf8');
          result[key] = inflated.slice(0, 4000);
        } catch {
          // Ignore malformed compressed chunks
        }
      }
    } else if (type === 'iTXt') {
      const nul = data.indexOf(0);
      if (nul > 0 && nul + 3 < data.length) {
        const key = data.subarray(0, nul).toString('utf8');
        const compFlag = data[nul + 1];
        // Skip compression method (1 byte), language tag (nul-terminated), translated keyword (nul-terminated)
        const langEnd = data.indexOf(0, nul + 3);
        const transEnd = langEnd >= 0 ? data.indexOf(0, langEnd + 1) : -1;
        if (transEnd >= 0 && transEnd + 1 < data.length) {
          const textBytes = data.subarray(transEnd + 1);
          try {
            const val =
              compFlag === 1
                ? inflateSync(textBytes).toString('utf8')
                : textBytes.toString('utf8');
            result[key] = val.slice(0, 4000);
          } catch {
            // Ignore malformed compressed chunks
          }
        }
      }
    } else if (type === 'IEND') {
      break;
    }

    offset = dataEnd + 4; // skip CRC
  }
  return result;
}

/**
 * L0 Image Metadata Inspector using `exifr` + pure-TS PNG chunk parser.
 */
export class L0MetadataInspectorPlugin implements ForensicPlugin {
  readonly id = 'l0-metadata-inspector';
  readonly name = 'EXIF / XMP / PNG Chunk Metadata Inspector';
  readonly version = '0.1.0';
  readonly description =
    '基于 exifr 与纯 TS PNG Chunk 解析器提取相机指纹及 Stable Diffusion/ComfyUI/Midjourney 等 AI 生成元数据';
  readonly layer = 'L0' as const;
  readonly supportedModalities: Array<'image'> = ['image'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Pure JS dependencies only.
  }

  async analyze(
    input: MediaInput,
    _context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    let buffer = input.buffer;
    if (!buffer && input.filePath) {
      buffer = await readFile(input.filePath);
    }

    if (!buffer || buffer.length === 0) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: '未提供图像字节数据，跳过元数据解析。',
        warnings: [],
        references: [],
        artifacts: { metadata_fields: {}, bounding_boxes: [], timestamps_sec: [] },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    let exifData: Record<string, unknown> = {};
    try {
      const parsed = await exifr.parse(buffer, {
        tiff: true,
        exif: true,
        xmp: true,
        iptc: true,
        icc: false,
      });
      if (parsed && typeof parsed === 'object') {
        exifData = parsed as Record<string, unknown>;
      }
    } catch {
      // exifr may throw on non-EXIF formats; continue with PNG chunks
    }

    const pngChunks = extractPngTextChunks(buffer);
    const combinedText = JSON.stringify({ exifData, pngChunks });

    const matchedAiTools = AI_SOFTWARE_PATTERNS.filter(({ pattern }) =>
      pattern.test(combinedText),
    ).map(({ label }) => label);

    const hasComfyKeys =
      'workflow' in pngChunks ||
      ('prompt' in pngChunks && pngChunks.prompt.includes('class_type'));
    const hasSdParams =
      'parameters' in pngChunks &&
      /steps:\s*\d+/i.test(pngChunks.parameters);

    if (hasComfyKeys && !matchedAiTools.includes('ComfyUI')) {
      matchedAiTools.push('ComfyUI');
    }
    if (hasSdParams && !matchedAiTools.includes('Stable Diffusion / A1111')) {
      matchedAiTools.push('Stable Diffusion / A1111');
    }

    const cameraMake =
      typeof exifData.Make === 'string' ? exifData.Make.trim() : null;
    const cameraModel =
      typeof exifData.Model === 'string' ? exifData.Model.trim() : null;
    const hasCameraHardware = Boolean(cameraMake || cameraModel);

    const latencyMs = Math.round(performance.now() - start);

    if (matchedAiTools.length > 0) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: 0.98,
        reliability: 0.95,
        is_hard_ai_signature: true,
        abstained: false,
        summary: `在图像元数据 / PNG Chunk 中发现明确的 AI 生成工具指纹：${matchedAiTools.join('、')}。`,
        warnings: [],
        references: [],
        artifacts: {
          metadata_fields: {
            matched_ai_tools: matchedAiTools,
            png_chunk_keys: Object.keys(pngChunks),
            software: exifData.Software ?? exifData.CreatorTool ?? null,
          },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: latencyMs,
      };
    }

    if (hasCameraHardware) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: 0.18,
        reliability: 0.45,
        is_hard_ai_signature: false,
        abstained: false,
        summary: `检测到实体拍摄设备 EXIF 信息（${[cameraMake, cameraModel].filter(Boolean).join(' ')}），但 EXIF 可被伪造，仅供参考。`,
        warnings: ['EXIF 设备信息可被人工写入或篡改，不应单独作为“绝对真实”依据。'],
        references: [],
        artifacts: {
          metadata_fields: {
            camera_make: cameraMake,
            camera_model: cameraModel,
            lens_model: exifData.LensModel ?? null,
            date_time_original: exifData.DateTimeOriginal ?? null,
            software: exifData.Software ?? null,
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
      summary:
        '未检测到相机 EXIF 或 AI 生成参数（经微信/小红书等社交平台转发的图片通常会清空元数据）。',
      warnings: [],
      references: [],
      artifacts: {
        metadata_fields: {
          exif_field_count: Object.keys(exifData).length,
          png_chunk_keys: Object.keys(pngChunks),
        },
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: latencyMs,
    };
  }
}
