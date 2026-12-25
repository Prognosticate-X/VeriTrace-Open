import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, readdirSync, readFileSync } from 'node:fs';
import { chmod, mkdir, rename, unlink } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { AssetDescriptor, AssetManager } from '../core/plugin.js';

export interface LocalAssetManagerOptions {
  cacheDir?: string;
  exportsDir?: string;
  mirrorMode?: 'default' | 'hf-mirror';
}

interface ExportManifestEntry {
  asset_id?: string;
  file_name?: string;
}

/**
 * Local Asset Manager for lazy pulling ONNX weights and static binaries (ffmpeg/ffprobe).
 * - Defaults to China-accessible Hugging Face mirror (`hf-mirror`) unless VERITRACE_MIRROR=default
 * - Atomic download + SHA-256 integrity verification
 * - Also resolves locally exported ONNX assets from sibling `VeriTrace-Model/exports` (or VERITRACE_EXPORTS_DIR)
 * - Zero Git LFS / zero repo bloat
 */
export class LocalAssetManager implements AssetManager {
  readonly cacheDir: string;
  readonly exportsDir: string | null;
  readonly mirrorMode: 'default' | 'hf-mirror';
  private readonly descriptors = new Map<string, AssetDescriptor>();

  constructor(options: LocalAssetManagerOptions = {}) {
    const envCache = process.env.VERITRACE_CACHE_DIR;
    this.cacheDir = resolve(
      options.cacheDir ?? envCache ?? join(homedir(), '.veritrace', 'cache'),
    );
    const candidateExports = [
      options.exportsDir,
      process.env.VERITRACE_EXPORTS_DIR,
      resolve(process.cwd(), '..', 'VeriTrace-Model', 'exports'),
      resolve(process.cwd(), 'VeriTrace-Model', 'exports'),
    ].filter((p): p is string => Boolean(p));
    this.exportsDir = candidateExports.find((p) => existsSync(p)) ?? null;

    const envMirror = process.env.VERITRACE_MIRROR;
    this.mirrorMode =
      options.mirrorMode ??
      (envMirror === 'default' ? 'default' : 'hf-mirror');
  }

  registerAsset(descriptor: AssetDescriptor): void {
    this.descriptors.set(descriptor.id, descriptor);
  }

  listRegisteredAssets(): AssetDescriptor[] {
    return Array.from(this.descriptors.values());
  }

  private resolveFromExports(assetId: string): string | null {
    if (!this.exportsDir || !existsSync(this.exportsDir)) return null;
    const manifestPath = join(this.exportsDir, 'manifest.json');
    if (existsSync(manifestPath)) {
      try {
        const raw = JSON.parse(readFileSync(manifestPath, 'utf-8')) as {
          assets?: ExportManifestEntry[];
        };
        const hit = raw.assets?.find((e) => e.asset_id === assetId && e.file_name);
        if (hit?.file_name) {
          const p = join(this.exportsDir, assetId, hit.file_name);
          if (existsSync(p)) return p;
        }
      } catch {
        // Ignore malformed manifest and fall back to directory scan
      }
    }
    const assetDir = join(this.exportsDir, assetId);
    if (existsSync(assetDir)) {
      try {
        const onnxFile = readdirSync(assetDir).find((f) => f.endsWith('.onnx'));
        if (onnxFile) return join(assetDir, onnxFile);
      } catch {
        return null;
      }
    }
    return null;
  }

  resolveAssetPath(assetId: string): string | null {
    const desc = this.descriptors.get(assetId);
    if (!desc) return null;
    const fullPath = join(this.cacheDir, desc.fileName);
    if (existsSync(fullPath)) return fullPath;
    return this.resolveFromExports(assetId);
  }

  hasAsset(assetId: string): boolean {
    return this.resolveAssetPath(assetId) !== null;
  }

  resolveDownloadUrl(descriptor: AssetDescriptor): string {
    if (this.mirrorMode === 'hf-mirror') {
      if (descriptor.mirrorUrl) return descriptor.mirrorUrl;
      if (descriptor.url.includes('https://huggingface.co/')) {
        return descriptor.url.replace(
          'https://huggingface.co/',
          'https://hf-mirror.com/',
        );
      }
    }
    return descriptor.url;
  }

  async verifySha256(
    filePath: string,
    expectedSha256: string,
  ): Promise<boolean> {
    if (!existsSync(filePath)) return false;
    const hash = createHash('sha256');
    await new Promise<void>((res, rej) => {
      const stream = createReadStream(filePath);
      stream.on('data', (chunk) => hash.update(chunk));
      stream.on('end', () => res());
      stream.on('error', rej);
    });
    const actual = hash.digest('hex').toLowerCase();
    return actual === expectedSha256.toLowerCase();
  }

  async ensureAsset(descriptor: AssetDescriptor): Promise<string> {
    this.registerAsset(descriptor);
    const targetPath = join(this.cacheDir, descriptor.fileName);

    if (existsSync(targetPath)) {
      if (!descriptor.sha256) return targetPath;
      const valid = await this.verifySha256(targetPath, descriptor.sha256);
      if (valid) return targetPath;
      await unlink(targetPath).catch(() => {});
    }

    await mkdir(dirname(targetPath), { recursive: true });
    const downloadUrl = this.resolveDownloadUrl(descriptor);
    const tempPath = `${targetPath}.tmp-${Date.now()}`;

    const response = await fetch(downloadUrl);
    if (!response.ok || !response.body) {
      throw new Error(
        `Failed to download asset "${descriptor.id}" from ${downloadUrl} (HTTP ${response.status})`,
      );
    }

    try {
      const nodeStream = Readable.fromWeb(
        response.body as Parameters<typeof Readable.fromWeb>[0],
      );
      await pipeline(nodeStream, createWriteStream(tempPath));

      if (descriptor.sha256) {
        const valid = await this.verifySha256(tempPath, descriptor.sha256);
        if (!valid) {
          throw new Error(
            `SHA-256 checksum mismatch for asset "${descriptor.id}"`,
          );
        }
      }

      if (descriptor.executable) {
        await chmod(tempPath, 0o755);
      }

      await rename(tempPath, targetPath);
      return targetPath;
    } catch (err) {
      await unlink(tempPath).catch(() => {});
      throw err;
    }
  }
}
