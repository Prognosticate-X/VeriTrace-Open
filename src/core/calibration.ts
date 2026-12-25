import type {
  ConfidenceLevel,
  MediaType,
  OverallVerdict,
  PluginEvidence,
} from './schema.js';

export interface CalibrationConfig {
  /**
   * Default temperature scaling factor T > 0 (Guo et al., ICML 2017, arXiv:1706.04599).
   * Values > 1.0 soften overconfident raw scores toward 0.5.
   */
  temperature: number;
  /**
   * Modality-specific temperature overrides for independent calibration across text/image/video.
   */
  modalityTemperatures?: Partial<Record<MediaType, number>>;
  /** Lower threshold of the uncertain band */
  uncertainLow: number;
  /** Upper threshold of the uncertain band */
  uncertainHigh: number;
  /** Layer base weights */
  layerWeights: {
    L0: number;
    L1: number;
    L2: number;
  };
}

export const DEFAULT_CALIBRATION_CONFIG: CalibrationConfig = {
  temperature: 1.45,
  modalityTemperatures: {
    text: 1.45,
    image: 1.9,
    video: 0.8,
  },
  uncertainLow: 0.35,
  uncertainHigh: 0.65,
  layerWeights: {
    L0: 1.5,
    L1: 1.0,
    L2: 1.25,
  },
};

export interface CalibrationResult {
  calibratedScore: number;
  verdict: OverallVerdict;
  confidence: ConfidenceLevel;
  inUncertainBand: boolean;
  /** Decoupled global synthetic-generation probability */
  syntheticGenerationScore: number;
  /** Decoupled local tampering/inpainting risk score when reported by plugins */
  localTamperingScore: number | null;
}

function clampProb(p: number): number {
  const eps = 1e-4;
  return Math.min(1 - eps, Math.max(eps, p));
}

function logit(p: number): number {
  const c = clampProb(p);
  return Math.log(c / (1 - c));
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

/**
 * Applies temperature scaling to a probability in [0, 1] by mapping to logit space,
 * scaling by 1/T, and applying sigmoid.
 *
 * Reference:
 * Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
 * "On Calibration of Modern Neural Networks." ICML 2017. arXiv:1706.04599.
 */
export function applyTemperatureScaling(prob: number, temperature: number): number {
  if (temperature <= 0) return prob;
  return sigmoid(logit(prob) / temperature);
}

/**
 * Calibrates and fuses multi-layer forensic evidence into a unified verdict.
 * Preserves an explicit "uncertain" zone to reduce false positives on ambiguous inputs,
 * and decouples global synthetic generation from localized tampering scores.
 */
export function calibrateEvidences(
  evidences: PluginEvidence[],
  config: CalibrationConfig = DEFAULT_CALIBRATION_CONFIG,
  mediaType?: MediaType,
): CalibrationResult {
  // Hard cryptographic/provenance evidence overrides soft statistical scores.
  const hardAiSignature = evidences.find(
    (e) => e.layer === 'L0' && e.is_hard_ai_signature && !e.abstained,
  );
  if (hardAiSignature) {
    return {
      calibratedScore: 0.99,
      verdict: 'verified_ai_signature',
      confidence: 'high',
      inUncertainBand: false,
      syntheticGenerationScore: 0.99,
      localTamperingScore: null,
    };
  }

  const active = evidences.filter(
    (e) => !e.abstained && e.raw_score !== null && e.reliability > 0,
  );

  // Extract decoupled local tampering signals if any plugin reported them
  const localScores = evidences
    .map((e) => e.artifacts?.metadata_fields?.local_tampering_score)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const localTamperingScore =
    localScores.length > 0
      ? Number(Math.max(...localScores).toFixed(4))
      : null;

  if (active.length === 0) {
    return {
      calibratedScore: 0.5,
      verdict: 'uncertain',
      confidence: 'low',
      inUncertainBand: true,
      syntheticGenerationScore: 0.5,
      localTamperingScore,
    };
  }

  const effectiveTemp =
    (mediaType && config.modalityTemperatures?.[mediaType]) ?? config.temperature;

  let weightedLogitSum = 0;
  let weightSum = 0;
  for (const ev of active) {
    const layerWeight = config.layerWeights[ev.layer] ?? 1.0;
    const weight = layerWeight * ev.reliability;
    weightedLogitSum += logit(ev.raw_score as number) * weight;
    weightSum += weight;
  }

  const fusedRawProb = sigmoid(weightedLogitSum / weightSum);
  const syntheticGenerationScore = Number(
    applyTemperatureScaling(fusedRawProb, effectiveTemp).toFixed(4),
  );

  // Overall score elevates if severe local tampering is detected on an otherwise real photo
  const calibratedScore =
    localTamperingScore !== null && localTamperingScore > syntheticGenerationScore
      ? Number(
          Math.max(
            syntheticGenerationScore,
            0.35 * syntheticGenerationScore + 0.65 * localTamperingScore,
          ).toFixed(4),
        )
      : syntheticGenerationScore;

  const inUncertainBand =
    calibratedScore >= config.uncertainLow &&
    calibratedScore <= config.uncertainHigh;

  let verdict: OverallVerdict;
  if (inUncertainBand) {
    verdict = 'uncertain';
  } else if (calibratedScore > config.uncertainHigh) {
    verdict = 'likely_ai';
  } else {
    verdict = 'likely_human';
  }

  // Compute confidence based on distance from 0.5 and agreement across evidence items
  const distance = Math.abs(calibratedScore - 0.5);
  const scores = active.map((e) => e.raw_score as number);
  const spread =
    scores.length > 1 ? Math.max(...scores) - Math.min(...scores) : 0;

  let confidence: ConfidenceLevel;
  if (inUncertainBand || spread > 0.45) {
    confidence = 'low';
  } else if (distance >= 0.3 && spread <= 0.25) {
    confidence = 'high';
  } else {
    confidence = 'medium';
  }

  return {
    calibratedScore,
    verdict,
    confidence,
    inUncertainBand,
    syntheticGenerationScore,
    localTamperingScore,
  };
}
