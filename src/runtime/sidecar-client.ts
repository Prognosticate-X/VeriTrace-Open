export interface SidecarClientConfig {
  /** Base URL of optional Python GPU Sidecar (configured via VERITRACE_SIDECAR_URL) */
  baseUrl?: string;
  /** Optional Bearer API key for private GPU sidecar */
  apiKey?: string;
  /** Request timeout in milliseconds (default: 15000) */
  timeoutMs?: number;
}

export interface SidecarScoreResponse {
  detector: string;
  score: number;
  local_tampering_score?: number;
  confidence?: number;
  summary?: string;
  bounding_boxes?: Array<{
    x: number;
    y: number;
    width: number;
    height: number;
    label?: string;
    score?: number;
  }>;
  metadata?: Record<string, unknown>;
}

/**
 * Optional HTTP bridge from the zero-compile TypeScript control plane to a
 * Python GPU Inference Sidecar (e.g. Fast-DetectGPT, LASTDE++, AIDE, FakeShield, BusterX++).
 * Always fails gracefully so VeriTrace-Open stays 100% functional without Python.
 */
export class SidecarForensicClient {
  readonly baseUrl: string | null;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;

  constructor(config: SidecarClientConfig = {}) {
    const raw = (
      config.baseUrl ??
      process.env.VERITRACE_SIDECAR_URL ??
      ''
    ).trim();
    this.baseUrl = raw.length > 0 ? raw.replace(/\/+$/, '') : null;
    this.apiKey = config.apiKey ?? process.env.VERITRACE_SIDECAR_API_KEY;
    this.timeoutMs = config.timeoutMs ?? 15_000;
  }

  isConfigured(): boolean {
    return this.baseUrl !== null;
  }

  private buildHeaders(): Record<string, string> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  async healthCheck(): Promise<{
    ok: boolean;
    detectors?: string[];
    error?: string;
  }> {
    if (!this.baseUrl) {
      return { ok: false, error: 'VERITRACE_SIDECAR_URL not configured' };
    }
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(),
      Math.min(this.timeoutMs, 3000),
    );
    try {
      const res = await fetch(`${this.baseUrl}/health`, {
        headers: this.buildHeaders(),
        signal: controller.signal,
      });
      if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };
      const data = (await res.json()) as { detectors?: string[] };
      return { ok: true, detectors: data.detectors ?? [] };
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
    } finally {
      clearTimeout(timer);
    }
  }

  async analyzeText(
    text: string,
    detector: 'fast_detect_gpt' | 'lastde' | 'binoculars' | 'imbd' | 'auto' = 'auto',
  ): Promise<SidecarScoreResponse | null> {
    return this.postJson('/v1/forensics/text', { text, detector });
  }

  async analyzeImage(
    imageBase64: string,
    mimeType: string,
    detector: 'aide' | 'commfor' | 'fakeshield' | 'auto' = 'auto',
  ): Promise<SidecarScoreResponse | null> {
    return this.postJson('/v1/forensics/image', {
      image_base64: imageBase64,
      mime_type: mimeType,
      detector,
    });
  }

  async analyzeVideo(
    filePath: string,
    detector: 'd3' | 'altfreezing' | 'busterx' | 'auto' = 'auto',
  ): Promise<SidecarScoreResponse | null> {
    return this.postJson('/v1/forensics/video', {
      file_path: filePath,
      detector,
    });
  }

  private async postJson(
    path: string,
    body: Record<string, unknown>,
  ): Promise<SidecarScoreResponse | null> {
    if (!this.baseUrl) return null;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: this.buildHeaders(),
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (!res.ok) return null;
      const payload = (await res.json()) as Partial<SidecarScoreResponse>;
      if (typeof payload.score !== 'number' || Number.isNaN(payload.score)) {
        return null;
      }
      return {
        detector: payload.detector ?? 'sidecar',
        score: Math.min(1, Math.max(0, payload.score)),
        local_tampering_score:
          typeof payload.local_tampering_score === 'number'
            ? Math.min(1, Math.max(0, payload.local_tampering_score))
            : undefined,
        confidence: payload.confidence,
        summary: payload.summary,
        bounding_boxes: payload.bounding_boxes,
        metadata: payload.metadata,
      };
    } catch {
      return null;
    }
  }
}

export const defaultSidecarClient = new SidecarForensicClient();
