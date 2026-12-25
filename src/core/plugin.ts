import type {
  ForensicLayer,
  MediaInput,
  MediaType,
  PipelineOptions,
  PluginEvidence,
} from './schema.js';

export interface AssetDescriptor {
  id: string;
  name: string;
  version: string;
  /** Relative path inside cache dir */
  fileName: string;
  /** Primary download URL (e.g., Hugging Face or R2/OSS) */
  url: string;
  /** China-accessible mirror URL (e.g., hf-mirror.com or Aliyun OSS) */
  mirrorUrl?: string;
  /** Expected lowercase SHA-256 hex digest */
  sha256: string;
  sizeBytes?: number;
  executable?: boolean;
  license?: string;
  description?: string;
  huggingFaceRepo?: string;
}

export interface AssetManager {
  readonly cacheDir: string;
  readonly mirrorMode: 'default' | 'hf-mirror';
  resolveAssetPath(assetId: string): string | null;
  hasAsset(assetId: string): boolean;
  ensureAsset(descriptor: AssetDescriptor): Promise<string>;
  verifySha256(filePath: string, expectedSha256: string): Promise<boolean>;
  listRegisteredAssets(): AssetDescriptor[];
}

export interface PipelineContext {
  taskId: string;
  options: PipelineOptions;
  assetManager: AssetManager;
  /** Evidence accumulated from earlier layers (e.g., L0/L1 passed into L2) */
  priorEvidences: PluginEvidence[];
}

/**
 * VeriTrace Plugin SDK Interface.
 * Open-Core extension contract: both open-source (VeriTrace-Open) and commercial
 * closed-source plugins (VeriTrace-Pro) implement this interface.
 */
export interface ForensicPlugin {
  id: string;
  name: string;
  version: string;
  description: string;
  layer: ForensicLayer;
  supportedModalities: MediaType[];
  /** Marks closed-source commercial plugins loaded from VeriTrace-Pro */
  isCommercial?: boolean;

  /** Check and lazily pull required ONNX weights or static binaries */
  ensureAssets(assetManager: AssetManager): Promise<void>;

  /** Execute a single forensic analysis step */
  analyze(input: MediaInput, context: PipelineContext): Promise<PluginEvidence>;
}

export class PluginRegistry {
  private readonly plugins = new Map<string, ForensicPlugin>();

  register(plugin: ForensicPlugin): this {
    this.plugins.set(plugin.id, plugin);
    return this;
  }

  unregister(pluginId: string): boolean {
    return this.plugins.delete(pluginId);
  }

  get(pluginId: string): ForensicPlugin | undefined {
    return this.plugins.get(pluginId);
  }

  list(): ForensicPlugin[] {
    return Array.from(this.plugins.values());
  }

  listByLayerAndModality(
    layer: ForensicLayer,
    modality: MediaType,
    allowedIds?: string[],
  ): ForensicPlugin[] {
    return this.list().filter((p) => {
      if (p.layer !== layer) return false;
      if (!p.supportedModalities.includes(modality)) return false;
      if (allowedIds && allowedIds.length > 0 && !allowedIds.includes(p.id)) {
        return false;
      }
      return true;
    });
  }
}
