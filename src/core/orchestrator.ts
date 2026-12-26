import { randomUUID } from 'node:crypto';
import {
  calibrateEvidences,
  DEFAULT_CALIBRATION_CONFIG,
  type CalibrationConfig,
} from './calibration.js';
import {
  evaluateWithConflictAbstention,
  type SignalInput,
} from './conflict-calibration.js';
import type { AssetManager, PipelineContext, PluginRegistry } from './plugin.js';
import {
  EvidenceReportSchema,
  type EvidenceReport,
  type MediaInput,
  type PipelineOptions,
  type PluginEvidence,
} from './schema.js';

export interface OrchestratorConfig {
  registry: PluginRegistry;
  assetManager: AssetManager;
  calibration?: CalibrationConfig;
}

/**
 * Forensic Orchestrator implementing the L0 -> L1 -> L2 Cascade Pipeline:
 *  - L0 (millisecond, zero-compute): Hard metadata & provenance checks.
 *    Short-circuits immediately on verified AI signature when enabled.
 *  - L1 (sub-second / second, local CPU/ONNX or optional GPU Sidecar): Dedicated lightweight detectors.
 *  - L2 (on-demand, MLLM / OpenAI-compatible API / D&R recovery): Triggered when L1 lands in the
 *    uncertain band or when explicitly requested via forceL2.
 */
export class ForensicOrchestrator {
  private readonly registry: PluginRegistry;
  private readonly assetManager: AssetManager;
  private readonly calibrationConfig: CalibrationConfig;

  constructor(config: OrchestratorConfig) {
    this.registry = config.registry;
    this.assetManager = config.assetManager;
    this.calibrationConfig = config.calibration ?? DEFAULT_CALIBRATION_CONFIG;
  }

  async analyze(
    input: MediaInput,
    options: PipelineOptions = {},
  ): Promise<EvidenceReport> {
    const startTime = performance.now();
    const taskId = randomUUID();
    const shortCircuitEnabled = options.shortCircuitOnHardEvidence ?? true;
    const autoTriggerL2 = options.autoTriggerL2OnUncertain ?? true;
    const disableL2 = options.disableL2 ?? false;

    const evidences: PluginEvidence[] = [];
    const caveats = new Set<string>();
    let shortCircuited = false;

    const context: PipelineContext = {
      taskId,
      options,
      assetManager: this.assetManager,
      priorEvidences: evidences,
    };

    // 1. L0 Hard Forensics
    const l0Plugins = this.registry.listByLayerAndModality(
      'L0',
      input.mediaType,
      options.pluginIds,
    );
    const l0Results = await Promise.all(
      l0Plugins.map(async (plugin) => {
        try {
          await plugin.ensureAssets(this.assetManager);
          return await plugin.analyze(input, context);
        } catch (err) {
          return this.createErrorEvidence(plugin.id, 'L0', err);
        }
      }),
    );
    evidences.push(...l0Results);

    const hasHardAiSignature = l0Results.some(
      (e) => e.is_hard_ai_signature && !e.abstained,
    );

    if (hasHardAiSignature && shortCircuitEnabled && !options.forceL2) {
      shortCircuited = true;
    } else {
      // 2. L1 Lightweight Local Detectors
      const l1Plugins = this.registry.listByLayerAndModality(
        'L1',
        input.mediaType,
        options.pluginIds,
      );
      const l1Results = await Promise.all(
        l1Plugins.map(async (plugin) => {
          try {
            await plugin.ensureAssets(this.assetManager);
            return await plugin.analyze(input, context);
          } catch (err) {
            return this.createErrorEvidence(plugin.id, 'L1', err);
          }
        }),
      );
      evidences.push(...l1Results);

      // Evaluate intermediate calibration to decide whether to trigger L2
      const intermediate = calibrateEvidences(
        evidences,
        this.calibrationConfig,
        input.mediaType,
      );

      // 3. L2 On-Demand Deep Reasoning (MLLM / LLM API / D&R Recovery)
      const shouldRunL2 =
        !disableL2 &&
        (options.forceL2 || (autoTriggerL2 && intermediate.inUncertainBand));

      if (shouldRunL2) {
        const l2Plugins = this.registry.listByLayerAndModality(
          'L2',
          input.mediaType,
          options.pluginIds,
        );
        const l2Results = await Promise.all(
          l2Plugins.map(async (plugin) => {
            try {
              await plugin.ensureAssets(this.assetManager);
              return await plugin.analyze(input, context);
            } catch (err) {
              return this.createErrorEvidence(plugin.id, 'L2', err);
            }
          }),
        );
        evidences.push(...l2Results);
      }
    }

    // Collect warnings as top-level caveats
    for (const ev of evidences) {
      for (const w of ev.warnings) {
        caveats.add(w);
      }
    }

    const calibrated = calibrateEvidences(
      evidences,
      this.calibrationConfig,
      input.mediaType,
    );

    // P0 Conflict-Aware Abstention & Length-Conditional Calibration
    const hasValidHardwareC2pa = evidences.some(
      (e) =>
        e.plugin_id === 'l0-c2pa-verifier' &&
        !e.abstained &&
        !e.is_hard_ai_signature &&
        e.artifacts?.metadata_fields?.c2pa_crypto_verified === true,
    );
    const l1TextEv = evidences.find((e) => e.plugin_id === 'l1-text-detector');
    const textCharLength =
      input.mediaType === 'text'
        ? typeof l1TextEv?.artifacts?.metadata_fields?.char_count === 'number'
          ? (l1TextEv.artifacts.metadata_fields.char_count as number)
          : (input.text ?? '').trim().length
        : undefined;
    const conflictSignals: SignalInput[] = evidences.map((e) => ({
      source: e.plugin_id,
      layer: e.layer,
      score: e.raw_score,
      reliability: e.reliability,
      abstained: e.abstained,
    }));
    const conflictAudit = evaluateWithConflictAbstention(conflictSignals, {
      hasValidHardwareC2pa,
      hasAiProvenanceTag: hasHardAiSignature,
      textCharLength,
    });

    let finalVerdict = calibrated.verdict;
    let finalScore = calibrated.calibratedScore;
    let finalConfidence = calibrated.confidence;

    if (conflictAudit.verdict === 'conflicting_evidence') {
      finalVerdict = 'conflicting_evidence';
      finalConfidence = 'low';
      caveats.add(conflictAudit.rationale);
    } else if (conflictAudit.verdict === 'cryptographically_verified') {
      finalVerdict = 'cryptographically_verified';
      finalScore = conflictAudit.calibratedScore;
      finalConfidence = 'high';
      caveats.add(conflictAudit.rationale);
    } else if (
      conflictAudit.lengthPenaltyApplied &&
      finalVerdict !== 'verified_ai_signature' &&
      finalVerdict !== 'uncertain'
    ) {
      const len = textCharLength ?? 150;
      finalScore = conflictAudit.calibratedScore;
      finalConfidence = 'low';
      if (
        finalScore >= this.calibrationConfig.uncertainLow &&
        finalScore <= this.calibrationConfig.uncertainHigh
      ) {
        finalVerdict = 'uncertain';
      }
      caveats.add(
        `文本较短（${len} 字符 < 150 字符），已启用长度条件置信度衰减校准。`,
      );
    }

    const totalLatencyMs = Math.round(performance.now() - startTime);

    const report: EvidenceReport = {
      task_id: taskId,
      schema_version: '1.0.0',
      created_at: new Date().toISOString(),
      media_type: input.mediaType,
      overall_verdict: finalVerdict,
      calibrated_score: finalScore,
      synthetic_generation_score: calibrated.syntheticGenerationScore,
      ...(calibrated.localTamperingScore !== null
        ? { local_tampering_score: calibrated.localTamperingScore }
        : {}),
      confidence: finalConfidence,
      conflict_spread: conflictAudit.conflictSpread,
      length_penalty_applied: conflictAudit.lengthPenaltyApplied,
      short_circuited: shortCircuited,
      caveats: Array.from(caveats),
      evidences,
      total_latency_ms: totalLatencyMs,
    };

    // Enforce unified Evidence JSON Schema strictly
    return EvidenceReportSchema.parse(report);
  }

  private createErrorEvidence(
    pluginId: string,
    layer: 'L0' | 'L1' | 'L2',
    err: unknown,
  ): PluginEvidence {
    const message = err instanceof Error ? err.message : String(err);
    return {
      plugin_id: pluginId,
      layer,
      evidence_type:
        layer === 'L0'
          ? 'hard_metadata'
          : layer === 'L2'
            ? 'mllm_reasoning'
            : 'statistical',
      raw_score: null,
      reliability: 0,
      is_hard_ai_signature: false,
      abstained: true,
      summary: `插件执行异常并已降级跳过: ${message}`,
      warnings: [`Plugin ${pluginId} failed: ${message}`],
      references: [],
      artifacts: {
        metadata_fields: { error: message },
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: 0,
    };
  }
}
