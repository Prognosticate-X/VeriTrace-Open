/**
 * P0 Video Forensics Upgrade: SPLIT (ECCV 2026, MIT)
 * Training-free successor to D3 using frozen XCLIP-16 / DINO patch embeddings.
 * Computes Two-step Temporal Roughness (TTR) + Local Spatial Motion Incoherence (LSMI)
 * with gamma-corrected multiplicative fusion & real-only threshold calibration.
 * License: Apache-2.0 / MIT compatible
 */

export interface SplitConfig {
  gamma?: number;
  realOnlyThreshold?: number;
  temperature?: number;
}

export interface SplitResult {
  ttrScore: number;
  lsmiScore: number;
  fusedScore: number;
  calibratedAiProb: number;
  frameAnomalies: Array<{ frameIndex: number; roughness: number }>;
}

function l2Normalize(vec: Float32Array | number[]): Float32Array {
  let norm = 0;
  for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm) || 1e-8;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

function cosineDistance(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return Math.max(0, 1 - Math.max(-1, Math.min(1, dot)));
}

/**
 * @param frameEmbeddings Array of frame-level CLS/pooled embeddings [T][D] from frozen XCLIP-16
 * @param patchEmbeddings Optional per-frame patch embeddings [T][P][D] for LSMI
 */
export function computeSplitScore(
  frameEmbeddings: Array<Float32Array | number[]>,
  patchEmbeddings?: Array<Array<Float32Array | number[]>>,
  config: SplitConfig = {},
): SplitResult {
  const gamma = config.gamma ?? 0.5;
  const threshold = config.realOnlyThreshold ?? 0.14;
  const temperature = config.temperature ?? 0.06;

  if (frameEmbeddings.length < 3) {
    return { ttrScore: 0, lsmiScore: 0, fusedScore: 0, calibratedAiProb: 0.5, frameAnomalies: [] };
  }

  const normed = frameEmbeddings.map(l2Normalize);

  // 1. Two-step Temporal Roughness (TTR): second-order acceleration of frame embedding trajectory
  const stepDiffs: number[] = [];
  for (let t = 0; t < normed.length - 1; t++) {
    stepDiffs.push(cosineDistance(normed[t], normed[t + 1]));
  }

  const frameAnomalies: Array<{ frameIndex: number; roughness: number }> = [];
  let ttrSum = 0;
  for (let t = 0; t < stepDiffs.length - 1; t++) {
    const secondOrder = Math.abs(stepDiffs[t + 1] - stepDiffs[t]);
    ttrSum += secondOrder;
    frameAnomalies.push({ frameIndex: t + 1, roughness: secondOrder });
  }
  const ttrScore = ttrSum / Math.max(1, stepDiffs.length - 1);

  // 2. Local Spatial Motion Incoherence (LSMI): variance of patch-level temporal motion across space
  let lsmiScore = ttrScore; // fallback when only pooled frame embeddings are available
  if (patchEmbeddings && patchEmbeddings.length === frameEmbeddings.length) {
    let frameVarSum = 0;
    let validFrames = 0;
    for (let t = 0; t < patchEmbeddings.length - 1; t++) {
      const pCurr = patchEmbeddings[t];
      const pNext = patchEmbeddings[t + 1];
      if (!pCurr.length || pCurr.length !== pNext.length) continue;
      const patchDiffs: number[] = [];
      let mean = 0;
      for (let p = 0; p < pCurr.length; p++) {
        const d = cosineDistance(l2Normalize(pCurr[p]), l2Normalize(pNext[p]));
        patchDiffs.push(d);
        mean += d;
      }
      mean /= patchDiffs.length;
      let variance = 0;
      for (const d of patchDiffs) variance += (d - mean) * (d - mean);
      frameVarSum += Math.sqrt(variance / patchDiffs.length);
      validFrames++;
    }
    if (validFrames > 0) lsmiScore = frameVarSum / validFrames;
  }

  // 3. Gamma-corrected multiplicative fusion & sigmoid calibration against real-only threshold
  const fusedScore = Math.pow(Math.max(1e-6, ttrScore), gamma) * Math.pow(Math.max(1e-6, lsmiScore), 1 - gamma);
  const z = (fusedScore - threshold) / Math.max(1e-4, temperature);
  const calibratedAiProb = 1 / (1 + Math.exp(-z));

  return { ttrScore, lsmiScore, fusedScore, calibratedAiProb, frameAnomalies };
}
