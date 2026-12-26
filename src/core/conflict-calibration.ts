/**
 * P0 Decision Layer: Length-Conditional Calibration & Conflict-Aware Abstention
 * Addresses 2026 findings (arXiv:2611.10901, Responsible Uncertainty Framework Nov 2026):
 * - Separates "absent evidence" from "conflicting evidence"
 * - Applies length-conditional confidence damping on short texts (<100 words / <150 CJK chars)
 * - Never collapses contradictory signals into a false high-confidence verdict
 * License: Apache-2.0
 */

export type ForensicVerdict =
  | 'cryptographically_verified'
  | 'verified_ai_signature'
  | 'likely_ai'
  | 'likely_human'
  | 'conflicting_evidence'
  | 'abstained';

export interface SignalInput {
  source: string;
  layer: 'L0' | 'L0.5' | 'L1' | 'L2';
  score: number | null; // 0 = human, 1 = AI
  reliability: number;  // 0..1
  abstained?: boolean;
}

export interface ConflictAuditOutput {
  verdict: ForensicVerdict;
  calibratedScore: number;
  confidence: 'high' | 'medium' | 'low';
  conflictSpread: number;
  lengthPenaltyApplied: boolean;
  rationale: string;
}

export function evaluateWithConflictAbstention(
  signals: SignalInput[],
  options: {
    hasValidHardwareC2pa?: boolean;
    hasAiProvenanceTag?: boolean;
    textCharLength?: number;
    conflictThreshold?: number;
  } = {},
): ConflictAuditOutput {
  const conflictThreshold = options.conflictThreshold ?? 0.45;

  // 1. Positive cryptographic AI disclosure takes precedence
  if (options.hasAiProvenanceTag) {
    return {
      verdict: 'verified_ai_signature',
      calibratedScore: 0.99,
      confidence: 'high',
      conflictSpread: 0,
      lengthPenaltyApplied: false,
      rationale: '检测到有效加密 AI 生成声明（C2PA/数字水印）。',
    };
  }

  const active = signals.filter((s) => !s.abstained && typeof s.score === 'number' && s.reliability > 0);

  // 2. Absent evidence -> explicit abstention (unless hardware C2PA verified)
  if (active.length === 0) {
    if (options.hasValidHardwareC2pa) {
      return {
        verdict: 'cryptographically_verified',
        calibratedScore: 0.02,
        confidence: 'high',
        conflictSpread: 0,
        lengthPenaltyApplied: false,
        rationale: '已通过硬件级 C2PA 签名链路验证，无被动异常证据。',
      };
    }
    return {
      verdict: 'abstained',
      calibratedScore: 0.5,
      confidence: 'low',
      conflictSpread: 0,
      lengthPenaltyApplied: false,
      rationale: '有效检测信号不足，系统主动拒识以避免误判。',
    };
  }

  // 3. Weighted fusion + conflict spread check among reliable signals (>= 0.5 reliability)
  let weightSum = 0;
  let scoreSum = 0;
  const strongScores: number[] = [];
  for (const s of active) {
    weightSum += s.reliability;
    scoreSum += (s.score as number) * s.reliability;
    if (s.reliability >= 0.5) strongScores.push(s.score as number);
  }
  let fused = scoreSum / Math.max(1e-6, weightSum);

  // 4. Length-conditional damping for short texts (<150 chars)
  let lengthPenaltyApplied = false;
  if (typeof options.textCharLength === 'number' && options.textCharLength > 0 && options.textCharLength < 150) {
    const shrink = Math.max(0.25, options.textCharLength / 150);
    fused = 0.5 + (fused - 0.5) * shrink;
    lengthPenaltyApplied = true;
  }

  const conflictSpread =
    strongScores.length >= 2 ? Math.max(...strongScores) - Math.min(...strongScores) : 0;

  // 5. Explicit conflict detection: strong detectors disagree OR valid C2PA contradicts high AI score
  if (
    conflictSpread >= conflictThreshold ||
    (options.hasValidHardwareC2pa && fused >= 0.72)
  ) {
    return {
      verdict: 'conflicting_evidence',
      calibratedScore: Number(fused.toFixed(4)),
      confidence: 'low',
      conflictSpread: Number(conflictSpread.toFixed(4)),
      lengthPenaltyApplied,
      rationale: options.hasValidHardwareC2pa
        ? '加密签名与神经网络检测结果存在显著冲突（需排查二次翻拍、设备签名漏洞或后处理），请人工复核。'
        : `多个高可信检测层分歧过大（极差 ${(conflictSpread * 100).toFixed(1)}%），已拒绝强行输出单一结论。`,
    };
  }

  if (options.hasValidHardwareC2pa && fused < 0.35) {
    return {
      verdict: 'cryptographically_verified',
      calibratedScore: Number(fused.toFixed(4)),
      confidence: 'high',
      conflictSpread: Number(conflictSpread.toFixed(4)),
      lengthPenaltyApplied,
      rationale: '已通过 C2PA 加密来源校验，且被动取证未发现合成痕迹。',
    };
  }

  const confidence: 'high' | 'medium' | 'low' =
    lengthPenaltyApplied || Math.abs(fused - 0.5) < 0.15
      ? 'low'
      : Math.abs(fused - 0.5) >= 0.32 && active.length >= 2
        ? 'high'
        : 'medium';

  const verdict: ForensicVerdict =
    fused >= 0.68 ? 'likely_ai' : fused <= 0.32 ? 'likely_human' : 'abstained';

  return {
    verdict,
    calibratedScore: Number(fused.toFixed(4)),
    confidence,
    conflictSpread: Number(conflictSpread.toFixed(4)),
    lengthPenaltyApplied,
    rationale:
      verdict === 'abstained'
        ? '综合得分处于不确定区间，建议结合来源上下文或启用 L2 深度复核。'
        : `基于 ${active.length} 项一致证据完成长度条件校准。`,
  };
}
