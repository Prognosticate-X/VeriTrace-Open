import { readFile } from 'node:fs/promises';
import type {
  AssetDescriptor,
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';
import { probeHardwareCapabilities } from '../../runtime/onnx-backend.js';
import {
  buildImageNchwTensor,
  logitsToAiProbability,
  tryDecodeImageToRgb,
} from '../../runtime/onnx-preprocess.js';
import { defaultOnnxSessionManager } from '../../runtime/onnx-session.js';
import { defaultSidecarClient } from '../../runtime/sidecar-client.js';

/**
 * MIT-licensed Community-Forensics 384px High-Precision Gate (Park & Owens, CVPR 2025).
 */
export const COMMFOR_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-image-commfor-384-onnx',
  name: 'Community-Forensics 384px High-Precision Gate (MIT ONNX)',
  version: '1.0.0',
  fileName: 'models/image/commfor-model-384-fp16.onnx',
  url: 'https://github.com/JeongsooP/Community-Forensics',
  sha256: 'd34c44a1ac7fa20a797b96692c946d4101cf988cf9ed260c3fcb6701590dceb5',
};

/**
 * Apache-2.0 High-Recall SigLIP AI-vs-Human Image Detector Complement.
 */
export const SIGLIP_AI_DETECTOR_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-image-siglip-detector-onnx',
  name: 'SigLIP AI-vs-Human High-Recall Detector (Apache-2.0 ONNX)',
  version: '1.0.0',
  fileName: 'models/image/siglip-ai-vs-human-q8.onnx',
  url: 'https://huggingface.co/Ateeqq/ai-vs-human-image-detector',
  sha256: '8799815524f9c8b27fbea76c0cf60337a397dc1c1a7305809d54399a30cb80d0',
};

/**
 * MIT UnivFD CLIP ViT-L/14 linear-probe descriptor.
 */
export const UNIVFD_CLIP_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-image-univfd-clip-onnx',
  name: 'UnivFD CLIP ViT-L/14 Forensic Detector (MIT ONNX)',
  version: '1.0.0',
  fileName: 'models/image/univfd-clip-vit-l14-fp16.onnx',
  url: 'https://github.com/WisconsinAIVision/UniversalFakeDetect',
  sha256: 'a1dfb2e6a51515ee8932430018df4f3834a4c9d9ad33e10f09f2557e114b0773',
};

const DIFFUSION_NATIVE_BUCKETS = new Set([
  '512x512',
  '768x768',
  '1024x1024',
  '1024x1536',
  '1536x1024',
  '1024x1792',
  '1792x1024',
  '896x1152',
  '1152x896',
  '832x1216',
  '1216x832',
  '768x1344',
  '1344x768',
  '640x1536',
  '1536x640',
  '2048x2048',
]);

export interface ImageHeaderInfo {
  format: 'png' | 'jpeg' | 'webp' | 'unknown';
  width: number | null;
  height: number | null;
  jpegQualityEstimate: number | null;
  jpegQuantTableCount: number;
  isProgressiveJpeg: boolean;
  bitsPerPixel: number | null;
  hasDoubleCompressionHint: boolean;
  /** Embedded EXIF JPEG thumbnail dimensions (if present in APP1) */
  exifThumbnailWidth: number | null;
  exifThumbnailHeight: number | null;
  /** True when embedded EXIF thumbnail aspect ratio diverges >8% from main image */
  hasThumbnailAspectMismatch: boolean;
}

/**
 * Inspects embedded JPEG thumbnail inside APP1 EXIF segment (zero-compute tampering clue:
 * many editors crop or locally alter the main image without regenerating the EXIF thumbnail).
 */
function parseEmbeddedJpegDimensions(
  slice: Buffer,
): { width: number; height: number } | null {
  let offset = 2;
  while (offset + 9 < slice.length) {
    if (slice[offset] !== 0xff) {
      offset++;
      continue;
    }
    const marker = slice[offset + 1];
    if (marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd8)) {
      offset += 2;
      continue;
    }
    const length = slice.readUInt16BE(offset + 2);
    if (length < 2 || offset + 2 + length > slice.length) break;
    if (marker === 0xc0 || marker === 0xc2) {
      return {
        height: slice.readUInt16BE(offset + 5),
        width: slice.readUInt16BE(offset + 7),
      };
    }
    offset += 2 + length;
  }
  return null;
}

/**
 * Pure-TS header, JPEG DQT (Quantization Table) & EXIF thumbnail consistency parser.
 */
export function parseImageForensicHeader(buf: Buffer): ImageHeaderInfo {
  const info: ImageHeaderInfo = {
    format: 'unknown',
    width: null,
    height: null,
    jpegQualityEstimate: null,
    jpegQuantTableCount: 0,
    isProgressiveJpeg: false,
    bitsPerPixel: null,
    hasDoubleCompressionHint: false,
    exifThumbnailWidth: null,
    exifThumbnailHeight: null,
    hasThumbnailAspectMismatch: false,
  };

  if (buf.length < 16) return info;

  if (
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf.length >= 24
  ) {
    info.format = 'png';
    info.width = buf.readUInt32BE(16);
    info.height = buf.readUInt32BE(20);
  } else if (buf[0] === 0xff && buf[1] === 0xd8) {
    info.format = 'jpeg';
    let offset = 2;
    const dqtLumaSamples: number[] = [];

    while (offset + 4 < buf.length) {
      if (buf[offset] !== 0xff) {
        offset++;
        continue;
      }
      const marker = buf[offset + 1];
      if (marker === 0xd9 || marker === 0xda) break;
      if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd8)) {
        offset += 2;
        continue;
      }
      const length = buf.readUInt16BE(offset + 2);
      if (length < 2 || offset + 2 + length > buf.length) break;

      // APP1 (0xE1) EXIF: scan for embedded JPEG thumbnail SOI (FF D8 FF)
      if (marker === 0xe1 && info.exifThumbnailWidth === null) {
        const app1 = buf.subarray(offset + 4, offset + 2 + length);
        const soiIdx = app1.indexOf(Buffer.from([0xff, 0xd8, 0xff]));
        if (soiIdx !== -1) {
          const thumbDims = parseEmbeddedJpegDimensions(app1.subarray(soiIdx));
          if (thumbDims && thumbDims.width > 0 && thumbDims.height > 0) {
            info.exifThumbnailWidth = thumbDims.width;
            info.exifThumbnailHeight = thumbDims.height;
          }
        }
      } else if (marker === 0xdb) {
        let qOff = offset + 4;
        const qEnd = offset + 2 + length;
        while (qOff < qEnd) {
          const pqTq = buf[qOff++];
          const precision = (pqTq >> 4) & 0x0f;
          const tableId = pqTq & 0x0f;
          const entrySize = precision === 0 ? 1 : 2;
          const tableBytes = 64 * entrySize;
          if (qOff + tableBytes > qEnd) break;
          info.jpegQuantTableCount++;
          if (tableId === 0 && dqtLumaSamples.length === 0) {
            for (let i = 0; i < 64; i++) {
              const val =
                entrySize === 1
                  ? buf[qOff + i]
                  : buf.readUInt16BE(qOff + i * 2);
              dqtLumaSamples.push(val);
            }
          }
          qOff += tableBytes;
        }
      } else if (marker === 0xc0 || marker === 0xc2) {
        if (marker === 0xc2) info.isProgressiveJpeg = true;
        if (offset + 9 < buf.length) {
          info.height = buf.readUInt16BE(offset + 5);
          info.width = buf.readUInt16BE(offset + 7);
        }
      }

      offset += 2 + length;
    }

    if (dqtLumaSamples.length === 64) {
      const avgQ =
        dqtLumaSamples.reduce((a, b) => a + b, 0) / dqtLumaSamples.length;
      const est = Math.round(Math.min(100, Math.max(10, 100 - avgQ * 1.02)));
      info.jpegQualityEstimate = est;
      info.hasDoubleCompressionHint =
        info.jpegQuantTableCount > 2 || (info.isProgressiveJpeg && est <= 82);
    }

    if (
      info.width &&
      info.height &&
      info.exifThumbnailWidth &&
      info.exifThumbnailHeight
    ) {
      const mainRatio = info.width / info.height;
      const thumbRatio = info.exifThumbnailWidth / info.exifThumbnailHeight;
      const diff = Math.abs(mainRatio - thumbRatio) / Math.max(mainRatio, thumbRatio);
      // Account for 90-degree orientation rotation as well
      const rotatedDiff =
        Math.abs(mainRatio - 1 / thumbRatio) / Math.max(mainRatio, 1 / thumbRatio);
      info.hasThumbnailAspectMismatch = diff > 0.08 && rotatedDiff > 0.08;
    }
  } else if (
    buf.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buf.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    info.format = 'webp';
    const chunk = buf.subarray(12, 16).toString('ascii');
    if (chunk === 'VP8X' && buf.length >= 30) {
      info.width = 1 + (buf[24] | (buf[25] << 8) | (buf[26] << 16));
      info.height = 1 + (buf[27] | (buf[28] << 8) | (buf[29] << 16));
    } else if (chunk === 'VP8 ' && buf.length >= 30) {
      info.width = buf.readUInt16LE(26) & 0x3fff;
      info.height = buf.readUInt16LE(28) & 0x3fff;
    } else if (chunk === 'VP8L' && buf.length >= 25) {
      const bits = buf.readUInt32LE(21);
      info.width = (bits & 0x3fff) + 1;
      info.height = ((bits >> 14) & 0x3fff) + 1;
    }
  }

  if (info.width && info.height && info.width > 0 && info.height > 0) {
    info.bitsPerPixel = Number(
      ((buf.length * 8) / (info.width * info.height)).toFixed(3),
    );
  }

  return info;
}

async function runImageOnnxModel(
  modelPath: string,
  buffer: Buffer,
  targetSize: number,
  mean?: [number, number, number],
  std?: [number, number, number],
): Promise<number | null> {
  const rgb = await tryDecodeImageToRgb(buffer, targetSize);
  if (!rgb) return null;
  const tensor = buildImageNchwTensor(rgb, { targetSize, mean, std });
  try {
    const session = await defaultOnnxSessionManager.getSession(modelPath);
    if (!session) return null;
    const inputName = session.inputNames[0] ?? 'pixel_values';
    const outputs = await defaultOnnxSessionManager.run(modelPath, {
      [inputName]: tensor,
    });
    if (!outputs) return null;
    const firstOut = Object.values(outputs)[0];
    return firstOut ? logitsToAiProbability(firstOut.data) : null;
  } catch {
    return null;
  }
}

/**
 * L1 Compression-Robust Image Forensics Plugin (Apache-2.0 / MIT Clean).
 * - Live dual-gate ONNX inference: Community-Forensics 384 (MIT, 0/200 non-AI FPR) + SigLIP (Apache-2.0)
 * - Zero-compute local tampering prior: EXIF thumbnail aspect mismatch + double-JPEG DQT hints
 * - Optional Python GPU Sidecar bridge (AIDE / FakeShield)
 */
export class L1ImageDetectorPlugin implements ForensicPlugin {
  readonly id = 'l1-image-detector';
  readonly name = 'L1 Compression-Robust Image Forensic Detector';
  readonly version = '0.4.0';
  readonly description =
    '双门控抗压缩图像取证插件：Community-Forensics + SigLIP 真实 ONNX 推理闭环 + EXIF 缩略图篡改先验 + 可选 GPU Sidecar';
  readonly layer = 'L1' as const;
  readonly supportedModalities: Array<'image'> = ['image'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Runs pure-TS structural/DQT forensic track out of the box.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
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
        evidence_type: 'visual_artifact',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: '未提供图像字节数据，跳过 L1 图像检测。',
        warnings: [],
        references: [ACADEMIC_REFERENCES.COMMUNITY_FORENSICS_2025],
        artifacts: {
          metadata_fields: {},
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const hw = await probeHardwareCapabilities();
    const ortInfo = await defaultOnnxSessionManager.getRuntimeInfo();
    const header = parseImageForensicHeader(buffer);
    const commforPath = context.assetManager.resolveAssetPath(
      COMMFOR_ONNX_ASSET.id,
    );
    const siglipPath = context.assetManager.resolveAssetPath(
      SIGLIP_AI_DETECTOR_ONNX_ASSET.id,
    );
    const univfdPath = context.assetManager.resolveAssetPath(
      UNIVFD_CLIP_ONNX_ASSET.id,
    );

    // Live multi-gate ONNX inference with per-model normalization
    let commforScore: number | null = null;
    let siglipScore: number | null = null;
    let univfdScore: number | null = null;
    if (ortInfo.available) {
      if (commforPath) {
        commforScore = await runImageOnnxModel(
          commforPath,
          buffer,
          384,
          [0.485, 0.456, 0.406],
          [0.229, 0.224, 0.225],
        );
      }
      if (siglipPath) {
        siglipScore = await runImageOnnxModel(
          siglipPath,
          buffer,
          224,
          [0.5, 0.5, 0.5],
          [0.5, 0.5, 0.5],
        );
      }
      if (univfdPath) {
        univfdScore = await runImageOnnxModel(
          univfdPath,
          buffer,
          224,
          [0.48145466, 0.4578275, 0.40821073],
          [0.26862954, 0.26130258, 0.27577711],
        );
      }
    }

    let onnxFusedScore: number | null = null;
    let falsePositiveVetoed = false;
    if (commforScore !== null && siglipScore !== null) {
      // High-precision gate veto: suppress SigLIP false positives on compressed/press photos
      if (commforScore < 0.22 && siglipScore > 0.65) {
        onnxFusedScore = Number(
          (univfdScore !== null
            ? 0.65 * commforScore + 0.35 * univfdScore
            : 0.88 * commforScore + 0.12 * siglipScore
          ).toFixed(4),
        );
        falsePositiveVetoed = true;
      } else if (univfdScore !== null) {
        onnxFusedScore = Number(
          (0.45 * commforScore + 0.3 * univfdScore + 0.25 * siglipScore).toFixed(4),
        );
      } else {
        onnxFusedScore = Number((0.55 * commforScore + 0.45 * siglipScore).toFixed(4));
      }
    } else if (commforScore !== null && univfdScore !== null) {
      onnxFusedScore = Number((0.65 * commforScore + 0.35 * univfdScore).toFixed(4));
    } else if (commforScore !== null) {
      onnxFusedScore = commforScore;
    } else if (univfdScore !== null) {
      onnxFusedScore = univfdScore;
    } else if (siglipScore !== null) {
      onnxFusedScore = siglipScore;
    }

    const sidecarResult =
      !context.options.disableL2 && defaultSidecarClient.isConfigured()
        ? await defaultSidecarClient.analyzeImage(
            buffer.toString('base64'),
            input.mimeType ??
              `image/${header.format === 'unknown' ? 'jpeg' : header.format}`,
            'auto',
          )
        : null;

    const resKey =
      header.width && header.height ? `${header.width}x${header.height}` : null;
    const isDiffusionNativeRes = resKey
      ? DIFFUSION_NATIVE_BUCKETS.has(resKey)
      : false;
    const isLikelySocialRecompressed =
      header.format === 'jpeg' &&
      header.jpegQualityEstimate !== null &&
      header.jpegQualityEstimate <= 85;

    let structuralScore = 0.48;
    const signals: string[] = [];
    const warnings: string[] = [];

    if (isDiffusionNativeRes) {
      structuralScore += 0.14;
      signals.push(`命中常见扩散模型原生分辨率桶 (${resKey})`);
    }
    if (
      header.format === 'png' &&
      header.bitsPerPixel &&
      header.bitsPerPixel > 4.5 &&
      isDiffusionNativeRes
    ) {
      structuralScore += 0.06;
      signals.push('无损 PNG 且高像素熵符合生图模型直出特征');
    }
    if (isLikelySocialRecompressed) {
      signals.push(
        `检测到中低质量 JPEG 压缩（估算质量 Q≈${header.jpegQualityEstimate}），符合社交平台二次压缩特征`,
      );
      warnings.push(
        '图像经历过 JPEG 有损压缩，高频噪声类特征易衰减，建议启用抗压缩模型（Community-Forensics / AIDE）或 L2 MLLM 语义取证（Corvi et al., ICASSP 2023）。',
      );
    }
    if (header.hasDoubleCompressionHint) {
      signals.push('检测到多重/非标准 JPEG 量化表痕迹（可能存在二次编辑或重保存）');
    }

    // Zero-compute local tampering prior
    let localTamperingScore: number | null =
      sidecarResult?.local_tampering_score ?? null;
    if (header.hasThumbnailAspectMismatch) {
      signals.push(
        `EXIF 内嵌缩略图比例（${header.exifThumbnailWidth}x${header.exifThumbnailHeight}）与主图（${resKey}）严重不一致，存在显著裁剪/局部修图嫌疑`,
      );
      localTamperingScore = Math.max(localTamperingScore ?? 0, 0.78);
    } else if (header.hasDoubleCompressionHint && localTamperingScore === null) {
      localTamperingScore = 0.56;
    }

    if (onnxFusedScore === null && !sidecarResult) {
      warnings.push(
        `当前未加载本地 ONNX 视觉权重（推荐加速后端: ${hw.recommendedProvider}），仅运行零编译结构与压缩先验基线；疑难样本将自动路由至 L2 MLLM。`,
      );
    }

    const boundedStructural = Math.min(0.75, Math.max(0.25, structuralScore));
    let rawScore: number;
    let track: string;
    if (onnxFusedScore !== null && sidecarResult) {
      rawScore = Number(
        (0.45 * onnxFusedScore + 0.45 * sidecarResult.score + 0.1 * boundedStructural).toFixed(4),
      );
      track = `onnx_plus_sidecar_${sidecarResult.detector}`;
    } else if (onnxFusedScore !== null) {
      rawScore = Number((0.85 * onnxFusedScore + 0.15 * boundedStructural).toFixed(4));
      track = 'onnx_live_dual_gate';
    } else if (sidecarResult) {
      rawScore = Number(
        (0.8 * sidecarResult.score + 0.2 * boundedStructural).toFixed(4),
      );
      track = `hybrid_sidecar_${sidecarResult.detector}`;
    } else {
      rawScore = Number(boundedStructural.toFixed(4));
      track = 'pure_ts_dqt_structural_baseline';
    }

    const latencyMs = Math.round(performance.now() - start);
    const summary =
      sidecarResult?.summary ??
      (signals.length > 0
        ? `L1 图像分析完成（${header.format.toUpperCase()} ${resKey ?? '未知尺寸'}，模式: ${track}，推荐后端: ${hw.recommendedProvider}）：${signals.join('；')}。`
        : `L1 图像结构与压缩分析完成（${header.format.toUpperCase()} ${resKey ?? '未知尺寸'}，模式: ${track}，推荐后端: ${hw.recommendedProvider}），未发现显著格式异常。`);

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'visual_artifact',
      raw_score: rawScore,
      reliability:
        onnxFusedScore !== null || sidecarResult ? 0.88 : 0.45,
      is_hard_ai_signature: false,
      abstained: false,
      summary,
      warnings,
      references: [
        ACADEMIC_REFERENCES.CORVI_2023_DM_DETECTION,
        ...(commforScore !== null || sidecarResult
          ? [ACADEMIC_REFERENCES.COMMUNITY_FORENSICS_2025]
          : []),
        ...(sidecarResult ? [ACADEMIC_REFERENCES.AIDE_2025] : []),
        ...(univfdScore !== null ? [ACADEMIC_REFERENCES.UNIVFD_2023] : []),
      ],
      artifacts: {
        metadata_fields: {
          track,
          inference_backend:
            onnxFusedScore !== null
              ? 'onnx'
              : sidecarResult
                ? 'sidecar'
                : 'heuristic',
          hardware_provider: hw.recommendedProvider,
          onnx_runtime_installed: ortInfo.packageName,
          commfor_onnx_present: Boolean(commforPath),
          siglip_onnx_present: Boolean(siglipPath),
          univfd_onnx_present: Boolean(univfdPath),
          commfor_live_score: commforScore,
          siglip_live_score: siglipScore,
          univfd_live_score: univfdScore,
          false_positive_vetoed: falsePositiveVetoed,
          sidecar_used: Boolean(sidecarResult),
          local_tampering_score: localTamperingScore,
          format: header.format,
          resolution: resKey,
          bits_per_pixel: header.bitsPerPixel,
          jpeg_quality_estimate: header.jpegQualityEstimate,
          jpeg_quant_table_count: header.jpegQuantTableCount,
          is_progressive_jpeg: header.isProgressiveJpeg,
          has_double_compression_hint: header.hasDoubleCompressionHint,
          exif_thumbnail_resolution:
            header.exifThumbnailWidth && header.exifThumbnailHeight
              ? `${header.exifThumbnailWidth}x${header.exifThumbnailHeight}`
              : null,
          has_thumbnail_aspect_mismatch: header.hasThumbnailAspectMismatch,
          is_diffusion_native_resolution: isDiffusionNativeRes,
          is_likely_social_recompressed: isLikelySocialRecompressed,
          signals,
        },
        bounding_boxes: sidecarResult?.bounding_boxes ?? [],
        timestamps_sec: [],
      },
      latency_ms: latencyMs,
    };
  }
}
