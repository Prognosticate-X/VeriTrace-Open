import { execFile } from 'node:child_process';
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';
import { L1ImageDetectorPlugin } from './image-detector.js';

const execFileAsync = promisify(execFile);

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

  // Top-K pooling (top 30% frames) blended with overall mean to catch partial AI splices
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
 * L1 Video Keyframe Sampling & Temporal Aggregation Plugin.
 * Uses static/system `ffmpeg` to extract scene-change / interval keyframes,
 * reuses L1ImageDetectorPlugin per frame, and outputs an anomaly timeline.
 */
export class L1VideoDetectorPlugin implements ForensicPlugin {
  readonly id = 'l1-video-keyframe-aggregator';
  readonly name = 'L1 Video Keyframe & Temporal Aggregator';
  readonly version = '0.2.0';
  readonly description =
    '基于静态 ffmpeg 关键帧抽帧 + 复用 L1 图像插件进行帧级检测与时序置信度聚合（输出异常时间轴）';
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
          references: [ACADEMIC_REFERENCES.UNIVFD_2023],
          artifacts: { metadata_fields: {}, bounding_boxes: [], timestamps_sec: [] },
          latency_ms: Math.round(performance.now() - start),
        };
      }

      const outPattern = join(workDir, 'frame_%03d.jpg');
      // Sample 1 frame every 2 seconds up to maxFrames (fast, deterministic, zero-compile)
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
            ACADEMIC_REFERENCES.UNIVFD_2023,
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

      // Parse pts_time from ffmpeg showinfo filter output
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
          references: [ACADEMIC_REFERENCES.UNIVFD_2023],
          artifacts: { metadata_fields: { frame_count: 0 }, bounding_boxes: [], timestamps_sec: [] },
          latency_ms: Math.round(performance.now() - start),
        };
      }

      const samples: FrameScoreSample[] = [];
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
        }
      }

      const agg = aggregateFrameScores(samples);
      const latencyMs = Math.round(performance.now() - start);

      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'visual_artifact',
        raw_score: agg.aggregatedScore,
        reliability: 0.55,
        is_hard_ai_signature: false,
        abstained: false,
        summary: `已完成 ${samples.length} 帧关键帧抽样与时序聚合（均值: ${(agg.meanScore * 100).toFixed(1)}%，峰值: ${(agg.peakScore * 100).toFixed(1)}%，异常时间点: ${agg.anomalousTimestampsSec.length} 处）。`,
        warnings: [
          'MVP 阶段视频检测采用关键帧抽样 + 图像插件时序聚合；若需检测帧间光流/微表情伪影，可接入专有时序插件。',
        ],
        references: [
          ACADEMIC_REFERENCES.UNIVFD_2023,
          ACADEMIC_REFERENCES.CORVI_2023_DM_DETECTION,
          ACADEMIC_REFERENCES.DINOV2_2024,
        ],
        artifacts: {
          metadata_fields: {
            sampled_frames: samples.length,
            mean_score: agg.meanScore,
            peak_score: agg.peakScore,
            temporal_variance: agg.temporalVariance,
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
