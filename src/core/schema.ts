import { z } from 'zod';

export const MediaTypeSchema = z.enum(['text', 'image', 'video']);
export type MediaType = z.infer<typeof MediaTypeSchema>;

export const ForensicLayerSchema = z.enum(['L0', 'L1', 'L2']);
export type ForensicLayer = z.infer<typeof ForensicLayerSchema>;

export const EvidenceTypeSchema = z.enum([
  'hard_metadata',
  'statistical',
  'visual_artifact',
  'mllm_reasoning',
]);
export type EvidenceType = z.infer<typeof EvidenceTypeSchema>;

export const OverallVerdictSchema = z.enum([
  'likely_ai',
  'likely_human',
  'uncertain',
  'verified_ai_signature',
  'conflicting_evidence',
  'cryptographically_verified',
]);
export type OverallVerdict = z.infer<typeof OverallVerdictSchema>;

export const ConfidenceLevelSchema = z.enum(['high', 'medium', 'low']);
export type ConfidenceLevel = z.infer<typeof ConfidenceLevelSchema>;

export const CitationReferenceSchema = z.object({
  id: z.string(),
  title: z.string(),
  authors: z.string(),
  venue: z.string(),
  year: z.number().int(),
  url: z.string().url(),
});
export type CitationReference = z.infer<typeof CitationReferenceSchema>;

export const BoundingBoxSchema = z.object({
  x: z.number(),
  y: z.number(),
  width: z.number(),
  height: z.number(),
  label: z.string().optional(),
  score: z.number().min(0).max(1).optional(),
});
export type BoundingBox = z.infer<typeof BoundingBoxSchema>;

export const EvidenceArtifactsSchema = z.object({
  metadata_fields: z.record(z.unknown()).default({}),
  bounding_boxes: z.array(BoundingBoxSchema).default([]),
  timestamps_sec: z.array(z.number()).default([]),
});
export type EvidenceArtifacts = z.infer<typeof EvidenceArtifactsSchema>;

export const PluginEvidenceSchema = z.object({
  plugin_id: z.string(),
  layer: ForensicLayerSchema,
  evidence_type: EvidenceTypeSchema,
  /** Probability/score in [0, 1] where 1.0 = AI-generated, 0.0 = human, null = neutral/abstained */
  raw_score: z.number().min(0).max(1).nullable(),
  /** Optional reliability weight in [0, 1] for calibration fusion */
  reliability: z.number().min(0).max(1).default(1.0),
  /** True when L0 finds an explicit AI provenance signature/tag */
  is_hard_ai_signature: z.boolean().default(false),
  /** True when the plugin abstained (e.g., short text < 50 chars or source code) */
  abstained: z.boolean().default(false),
  summary: z.string(),
  warnings: z.array(z.string()).default([]),
  references: z.array(CitationReferenceSchema).default([]),
  artifacts: EvidenceArtifactsSchema.default({
    metadata_fields: {},
    bounding_boxes: [],
    timestamps_sec: [],
  }),
  latency_ms: z.number().nonnegative(),
});
export type PluginEvidence = z.infer<typeof PluginEvidenceSchema>;

export const EvidenceReportSchema = z.object({
  task_id: z.string().uuid(),
  schema_version: z.literal('1.0.0').default('1.0.0'),
  created_at: z.string().datetime(),
  media_type: MediaTypeSchema,
  overall_verdict: OverallVerdictSchema,
  calibrated_score: z.number().min(0).max(1),
  /** Decoupled global AI-generation score */
  synthetic_generation_score: z.number().min(0).max(1).optional(),
  /** Decoupled local tampering/inpainting risk score (null when not applicable) */
  local_tampering_score: z.number().min(0).max(1).nullable().optional(),
  confidence: ConfidenceLevelSchema,
  /** Spread among high-reliability detector scores (0..1) */
  conflict_spread: z.number().min(0).max(1).optional(),
  /** True when length-conditional confidence damping was applied to short text (<150 chars) */
  length_penalty_applied: z.boolean().optional(),
  short_circuited: z.boolean().default(false),
  caveats: z.array(z.string()).default([]),
  evidences: z.array(PluginEvidenceSchema),
  total_latency_ms: z.number().nonnegative(),
});
export type EvidenceReport = z.infer<typeof EvidenceReportSchema>;

export interface MediaInput {
  mediaType: MediaType;
  /** UTF-8 text content when mediaType === 'text' */
  text?: string;
  /** Raw bytes for image/video files */
  buffer?: Buffer;
  /** Optional local file path (used by ffprobe or CLI) */
  filePath?: string;
  /** Optional original filename */
  fileName?: string;
  /** Optional MIME type */
  mimeType?: string;
}

export interface PipelineOptions {
  /** Short-circuit immediately when L0 finds a verified AI signature (default: true) */
  shortCircuitOnHardEvidence?: boolean;
  /** Force running L2 deep reasoning even if L1 is confident (default: false) */
  forceL2?: boolean;
  /** Automatically trigger L2 when L1 falls in uncertain band (default: true) */
  autoTriggerL2OnUncertain?: boolean;
  /** Disable L2 completely (strictly offline mode) */
  disableL2?: boolean;
  /** Restrict execution to specific plugin IDs */
  pluginIds?: string[];
  /** Domain-specific prompt preset for L2 MLLM visual forensics */
  l2PromptPreset?: 'general' | 'ecommerce_refund' | 'document_tampering';
  /** Custom L2 endpoint override */
  l2Config?: {
    baseUrl?: string;
    apiKey?: string;
    model?: string;
    visionModel?: string;
  };
}
