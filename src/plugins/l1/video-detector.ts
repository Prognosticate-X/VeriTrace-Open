import { execFile } from 'node:child_process';
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import type {
  AssetDescriptor,
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';
import { L1ImageDetectorPlugin } from './image-detector.js';
import { computeSplitScore } from './video-split.js';

const execFileAsync = promisify(execFile);

/**
 * MIT-compatible XCLIP-16 visual encoder ONNX descriptor for training-free D3
 * second-order temporal feature discrepancy (ICCV 2025, Zig-HS/D3).
 */
export const D3_XCLIP_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-video-d3-xclip16-onnx',
  name: 'D3 Training-Free Video Feature Encoder (XCLIP-16 ONNX)',
  version: '1.0.0',
  fileName: 'models/video/xclip-base-patch16-vision-fp16.onnx',
  url: 'https://github.com/Zig-HS/D3',
  sha256: 'c59b3b0ba7b92b914b99b1a07a10bd9c95d9dc2170fb51ad46e1512533c2ec7f',
};

export interface FrameScoreSample {
  frameIndex: number;
  timestampSec: number;
  score: number;
}

export interface TemporalAggregationResult {
  aggregatedScore: number;
  meanScore: number;
  peakScore: number;
  temporalVariance: number;
  anomalousTimestampsSec: number[];
}

export interface D3SecondOrderResult {
  /** Mean L2 norm of second-order temporal feature differences */
  meanSecondOrderDelta: number;
  /** Std-dev of second-order temporal differences (irregularity / flicker indicator) */
  stdSecondOrderDelta: number;
  /** Coefficient of variation (std / mean) used as scale-free D3 anomaly proxy */
  discrepancyRatio: number;
  /** Per-step second-order norms (length = N - 2) */
  stepNorms: number[];
}

function l2Norm(vec: number[]): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  return Math.sqrt(sumSq);
}

/**
 * Pure-TS implementation of the D3 (ICCV 2025, MIT) second-order temporal feature
 * discrepancy math: given T frame feature vectors f_0..f_{T-1}, computes
 *   d1_t = f_{t+1} - f_t
 *   d2_t = d1_{t+1} - d1_t = f_{t+2} - 2*f_{t+1} + f_t
 * and summarizes the temporal acceleration statistics across the clip.
 */
export function computeSecondOrderTemporalDiscrepancy(
  frameFeatures: number[][],
): D3SecondOrderResult {
  if (frameFeatures.length < 3) {
    return {
      meanSecondOrderDelta: 0,
      stdSecondOrderDelta: 0,
      discrepancyRatio: 0,
      stepNorms: [],
    };
  }

  const dim = frameFeatures[0].length;
  const stepNorms: number[] = [];

  for (let t = 0; t < frameFeatures.length - 2; t++) {
    const f0 = frameFeatures[t];
    const f1 = frameFeatures[t + 1];
    const f2 = frameFeatures[t + 2];
    const d2 = new Array<number>(dim);
    for (let k = 0; k < dim; k++) {
      d2[k] = (f2[k] ?? 0) - 2 * (f1[k] ?? 0) + (f0[k] ?? 0);
    }
    stepNorms.push(Number(l2Norm(d2).toFixed(6)));
  }

  const mean = stepNorms.reduce((a, b) => a + b, 0) / stepNorms.length;
  const variance =
    stepNorms.reduce((acc, v) => acc + (v - mean) ** 2, 0) / stepNorms.length;
  const std = Math.sqrt(variance);
  const discrepancyRatio = mean > 1e-8 ? std / mean : 0;

  return {
    meanSecondOrderDelta: Number(mean.toFixed(6)),
    stdSecondOrderDelta: Number(std.toFixed(6)),
    discrepancyRatio: Number(discrepancyRatio.toFixed(6)),
    stepNorms,
  };
}

/**
 * Aggregates per-frame L1 image scores into a video-level confidence score
 * and extracts anomalous timestamps for Web UI timeline rendering.
 */
export function aggregateFrameScores(
  samples: FrameScoreSample[],
  anomalyThreshold = 0.58,
): TemporalAggregationResult {
  if (samples.length === 0) {
    return {
      aggregatedScore: 0.5,
      meanScore: 0.5,
      peakScore: 0.5,
      temporalVariance: 0,
      anomalousTimestampsSec: [],
    };
  }

  const scores = samples.map((s) => s.score);
  const meanScore = scores.reduce((a, b) => a + b, 0) / scores.length;
  const peakScore = Math.max(...scores);
  const variance =
    scores.reduce((acc, s) => acc + (s - meanScore) ** 2, 0) / scores.length;

  const sortedDesc = [...scores].sort((a, b) => b - a);
  const topKCount = Math.max(1, Math.ceil(sortedDesc.length * 0.3));
  const topKMean =
    sortedDesc.slice(0, topKCount).reduce((a, b) => a + b, 0) / topKCount;

  const aggregatedScore = Number(
    Math.min(0.95, Math.max(0.05, 0.6 * topKMean + 0.4 * meanScore)).toFixed(4),
  );

  const anomalousTimestampsSec = samples
    .filter((s) => s.score >= anomalyThreshold)
    .map((s) => Number(s.timestampSec.toFixed(2)));

  return {
    aggregatedScore,
    meanScore: Number(meanScore.toFixed(4)),
    peakScore: Number(peakScore.toFixed(4)),
    temporalVariance: Number(variance.toFixed(5)),
    anomalousTimestampsSec,
  };
}

/**
 * L1 Video Keyframe Sampling & D3 Second-Order Temporal Aggregation Plugin.
 * Uses static/system `ffmpeg` to extract interval keyframes, reuses L1ImageDetectorPlugin
 * per frame, and computes D3 (ICCV 2025) second-order temporal discrepancy.
 */
export class L1VideoDetectorPlugin implements ForensicPlugin {
  readonly id = 'l1-video-keyframe-aggregator';
  readonly name = 'L1 Video Keyframe & D3 Temporal Aggregator';
  readonly version = '0.3.0';
  readonly description =
    '基于静态 ffmpeg 关键帧抽帧 + L1 图像检测 + D3 (ICCV 2025) 二阶时序特征差异分析（输出异常时间轴）';
  readonly layer = 'L1' as const;
  readonly supportedModalities: Array<'video'> = ['video'];

  private readonly imageDetector = new L1ImageDetectorPlugin();
  private readonly maxFrames = 8;

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Uses Asset Manager cached static ffmpeg if registered, else system ffmpeg.
  }

  async analyze(
    input: MediaInput,
    context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    const ffmpegBin =
      context.assetManager.resolveAssetPath('ffmpeg') ?? 'ffmpeg';

    const workDir = await mkdtemp(join(tmpdir(), 'veritrace-vid-'));
    try {
      let videoPath = input.filePath;
      if (!videoPath && input.buffer) {
        videoPath = join(workDir, input.fileName ?? 'input.mp4');
        await writeFile(videoPath, input.buffer);
      }

      if (!videoPath) {
        return {
          plugin_id: this.id,
          layer: this.layer,
          evidence_type: 'visual_artifact',
          raw_score: null,
          reliability: 0,
          is_hard_ai_signature: false,
          abstained: true,
          summary: '未提供视频文件或字节数据，跳过 L1 视频抽帧检测。',
          warnings: [],
          references: [ACADEMIC_REFERENCES.D3_VIDEO_2025],
          artifacts: {
            metadata_fields: {},
            bounding_boxes: [],
            timestamps_sec: [],
          },
          latency_ms: Math.round(performance.now() - start),
        };
      }

      const outPattern = join(workDir, 'frame_%03d.jpg');
      let stderrLog = '';
      try {
        const res = await execFileAsync(
          ffmpegBin,
          [
            '-hide_banner',
            '-loglevel',
            'info',
            '-i',
            videoPath,
            '-vf',
            'fps=0.5,showinfo',
            '-frames:v',
            String(this.maxFrames),
            '-q:v',
            '3',
            outPattern,
          ],
          { timeout: 25_000, maxBuffer: 4 * 1024 * 1024 },
        );
        stderrLog = res.stderr;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return {
          plugin_id: this.id,
          layer: this.layer,
          evidence_type: 'visual_artifact',
          raw_score: null,
          reliability: 0,
          is_hard_ai_signature: false,
          abstained: true,
          summary:
            '未检测到可用的静态或系统 ffmpeg 二进制，已跳过视频抽帧聚合（L0 容器元数据检查仍正常运行）。',
          warnings: [
            `ffmpeg 调用失败 (${msg.slice(0, 120)})；请安装 ffmpeg 或通过 Asset Manager 配置静态二进制。`,
          ],
          references: [
            ACADEMIC_REFERENCES.D3_VIDEO_2025,
            ACADEMIC_REFERENCES.CORVI_2023_DM_DETECTION,
          ],
          artifacts: {
            metadata_fields: { ffmpeg_available: false },
            bounding_boxes: [],
            timestamps_sec: [],
          },
          latency_ms: Math.round(performance.now() - start),
        };
      }

      const ptsMatches = Array.from(stderrLog.matchAll(/pts_time:([0-9.]+)/g));
      const frameFiles = (await readdir(workDir))
        .filter((f) => f.startsWith('frame_') && f.endsWith('.jpg'))
        .sort();

      if (frameFiles.length === 0) {
        return {
          plugin_id: this.id,
          layer: this.layer,
          evidence_type: 'visual_artifact',
          raw_score: null,
          reliability: 0,
          is_hard_ai_signature: false,
          abstained: true,
          summary: 'ffmpeg 未能从该视频中提取到有效关键帧。',
          warnings: ['视频可能已损坏或编码格式不受支持。'],
          references: [ACADEMIC_REFERENCES.D3_VIDEO_2025],
          artifacts: {
            metadata_fields: { frame_count: 0 },
            bounding_boxes: [],
            timestamps_sec: [],
          },
          latency_ms: Math.round(performance.now() - start),
        };
      }

      const samples: FrameScoreSample[] = [];
      const proxyFeatureVectors: number[][] = [];

      for (let i = 0; i < frameFiles.length; i++) {
        const frameBuf = await readFile(join(workDir, frameFiles[i]));
        const frameEv = await this.imageDetector.analyze(
          {
            mediaType: 'image',
            buffer: frameBuf,
            fileName: frameFiles[i],
            mimeType: 'image/jpeg',
          },
          context,
        );
        const ts = ptsMatches[i] ? Number(ptsMatches[i][1]) : i * 2.0;
        if (!frameEv.abstained && frameEv.raw_score !== null) {
          samples.push({
            frameIndex: i,
            timestampSec: ts,
            score: frameEv.raw_score,
          });
          const bpp = Number(
            frameEv.artifacts.metadata_fields.bits_per_pixel ?? 0,
          );
          const q = Number(
            frameEv.artifacts.metadata_fields.jpeg_quality_estimate ?? 75,
          );
          proxyFeatureVectors.push([frameEv.raw_score, bpp / 10, q / 100]);
        }
      }

      const agg = aggregateFrameScores(samples);
      const d3 = computeSecondOrderTemporalDiscrepancy(proxyFeatureVectors);
      const split = computeSplitScore(proxyFeatureVectors);
      const fusedVideoScore =
        proxyFeatureVectors.length >= 3
          ? Number(
              Math.min(
                0.96,
                Math.max(0.04, 0.65 * agg.aggregatedScore + 0.35 * split.calibratedAiProb),
              ).toFixed(4),
            )
          : agg.aggregatedScore;
      const latencyMs = Math.round(performance.now() - start);

      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'visual_artifact',
        raw_score: fusedVideoScore,
        reliability: proxyFeatureVectors.length >= 3 ? 0.64 : 0.58,
        is_hard_ai_signature: false,
        abstained: false,
        summary: `已完成 ${samples.length} 帧关键帧抽样与 SPLIT/D3 二阶时序聚合（帧均值: ${(agg.meanScore * 100).toFixed(1)}%，峰值: ${(agg.peakScore * 100).toFixed(1)}%，SPLIT TTR: ${split.ttrScore.toFixed(4)} / 校准概率: ${(split.calibratedAiProb * 100).toFixed(1)}%，异常时间点: ${agg.anomalousTimestampsSec.length} 处）。`,
        warnings: [
          '当前视频检测采用关键帧抽样 + ECCV 2026 SPLIT (TTR+LSMI) 与 D3 二阶时序特征框架；挂载 XCLIP-16 ONNX 或 GPU Sidecar（BusterX++）可进一步提升全场景 AIGC 视频检出率。',
        ],
        references: [
          ACADEMIC_REFERENCES.SPLIT_VIDEO_2026,
          ACADEMIC_REFERENCES.D3_VIDEO_2025,
          ACADEMIC_REFERENCES.COMMUNITY_FORENSICS_2025,
          ACADEMIC_REFERENCES.BUSTERX_2026,
        ],
        artifacts: {
          metadata_fields: {
            sampled_frames: samples.length,
            mean_score: agg.meanScore,
            peak_score: agg.peakScore,
            temporal_variance: agg.temporalVariance,
            d3_second_order: d3,
            split_result: split,
            xclip_onnx_present: context.assetManager.hasAsset(
              D3_XCLIP_ONNX_ASSET.id,
            ),
            frame_timeline: samples,
          },
          bounding_boxes: [],
          timestamps_sec: agg.anomalousTimestampsSec,
        },
        latency_ms: latencyMs,
      };
    } finally {
      await rm(workDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}
