import { existsSync } from 'node:fs';
import {
  type ExecutionProvider,
  loadOnnxRuntime,
  probeHardwareCapabilities,
} from './onnx-backend.js';

export interface OnnxTensorDescriptor {
  type: 'float32' | 'int64' | 'int32' | 'uint8' | 'bool';
  data: Float32Array | BigInt64Array | Int32Array | Uint8Array;
  dims: number[];
}

export interface OnnxRunOutput {
  [outputName: string]: {
    data: Float32Array | BigInt64Array | Int32Array | Uint8Array | number[];
    dims: readonly number[];
  };
}

interface OrtSessionLike {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<OnnxRunOutput>;
  release?: () => Promise<void>;
}

interface OrtModuleLike {
  InferenceSession: {
    create(
      modelPath: string,
      options?: {
        executionProviders?: string[];
        graphOptimizationLevel?: string;
      },
    ): Promise<OrtSessionLike>;
  };
  Tensor: new (
    type: string,
    data: Float32Array | BigInt64Array | Int32Array | Uint8Array,
    dims: number[],
  ) => unknown;
}

export interface OnnxSessionManagerOptions {
  /** Maximum number of concurrent cached ONNX sessions (LRU eviction) */
  maxCachedSessions?: number;
  /** Override execution provider priority */
  executionProviders?: ExecutionProvider[];
}

function mapProviderToOrtName(provider: ExecutionProvider): string {
  switch (provider) {
    case 'cuda':
      return 'cuda';
    case 'coreml':
      return 'coreml';
    case 'dml':
      return 'dml';
    case 'wasm':
      return 'wasm';
    default:
      return 'cpu';
  }
}

/**
 * Zero-Compile ONNX Session Manager.
 * - Lazily loads optional `onnxruntime-node` or `onnxruntime-web` without native build requirements
 * - Automatically binds detected hardware providers (CUDA / CoreML / DirectML / WASM / CPU)
 * - Maintains an LRU InferenceSession cache for low-latency repeated forensics calls
 */
export class OnnxSessionManager {
  private readonly maxCachedSessions: number;
  private readonly customProviders?: ExecutionProvider[];
  private readonly cache = new Map<string, OrtSessionLike>();
  private cachedOrt: {
    packageName: 'onnxruntime-node' | 'onnxruntime-web';
    mod: OrtModuleLike;
  } | null = null;
  private ortChecked = false;

  constructor(options: OnnxSessionManagerOptions = {}) {
    this.maxCachedSessions = Math.max(1, options.maxCachedSessions ?? 4);
    this.customProviders = options.executionProviders;
  }

  async getRuntimeInfo(): Promise<{
    available: boolean;
    packageName: 'onnxruntime-node' | 'onnxruntime-web' | null;
    providers: ExecutionProvider[];
  }> {
    const hw = await probeHardwareCapabilities();
    const ort = await this.ensureOrtModule();
    return {
      available: ort !== null,
      packageName: ort?.packageName ?? null,
      providers: this.customProviders ?? hw.preferredProviders,
    };
  }

  private async ensureOrtModule(): Promise<{
    packageName: 'onnxruntime-node' | 'onnxruntime-web';
    mod: OrtModuleLike;
  } | null> {
    if (this.ortChecked) return this.cachedOrt;
    this.ortChecked = true;
    const loaded = await loadOnnxRuntime();
    if (!loaded) return null;
    const mod = loaded.module as unknown as Partial<OrtModuleLike>;
    if (!mod.InferenceSession || !mod.Tensor) {
      return null;
    }
    this.cachedOrt = {
      packageName: loaded.packageName,
      mod: mod as OrtModuleLike,
    };
    return this.cachedOrt;
  }

  async getSession(modelPath: string): Promise<OrtSessionLike | null> {
    if (!existsSync(modelPath)) return null;
    const ort = await this.ensureOrtModule();
    if (!ort) return null;

    const existing = this.cache.get(modelPath);
    if (existing) {
      // Refresh LRU position
      this.cache.delete(modelPath);
      this.cache.set(modelPath, existing);
      return existing;
    }

    const hw = await probeHardwareCapabilities();
    const providers = (this.customProviders ?? hw.preferredProviders).map(
      mapProviderToOrtName,
    );

    let session: OrtSessionLike;
    try {
      session = await ort.mod.InferenceSession.create(modelPath, {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      });
    } catch {
      // Graceful fallback to CPU if hardware EP fails on a specific operator
      session = await ort.mod.InferenceSession.create(modelPath, {
        executionProviders: ['cpu'],
        graphOptimizationLevel: 'all',
      });
    }

    if (this.cache.size >= this.maxCachedSessions) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey) {
        const evicted = this.cache.get(oldestKey);
        this.cache.delete(oldestKey);
        await evicted?.release?.().catch(() => {});
      }
    }

    this.cache.set(modelPath, session);
    return session;
  }

  async run(
    modelPath: string,
    feeds: Record<string, OnnxTensorDescriptor>,
  ): Promise<OnnxRunOutput | null> {
    const ort = await this.ensureOrtModule();
    if (!ort) return null;
    const session = await this.getSession(modelPath);
    if (!session) return null;

    const ortFeeds: Record<string, unknown> = {};
    for (const [name, desc] of Object.entries(feeds)) {
      ortFeeds[name] = new ort.mod.Tensor(desc.type, desc.data, desc.dims);
    }

    return session.run(ortFeeds);
  }

  getCachedModelCount(): number {
    return this.cache.size;
  }

  async disposeAll(): Promise<void> {
    for (const session of this.cache.values()) {
      await session.release?.().catch(() => {});
    }
    this.cache.clear();
  }
}

export const defaultOnnxSessionManager = new OnnxSessionManager();
