import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve } from '@hono/node-server';
import { Hono } from 'hono';
import { cors } from 'hono/cors';
import {
  ACADEMIC_REFERENCES,
  COMMFOR_ONNX_ASSET,
  createDefaultVeriTraceEngine,
  D3_XCLIP_ONNX_ASSET,
  defaultOnnxSessionManager,
  defaultSidecarClient,
  DESKLIB_ONNX_ASSET,
  extractDocumentText,
  MPU_EN_ONNX_ASSET,
  MPU_ZH_ONNX_ASSET,
  probeHardwareCapabilities,
  SIGLIP_AI_DETECTOR_ONNX_ASSET,
  TAMARILLO_V3_ONNX_ASSET,
  UNIVFD_CLIP_ONNX_ASSET,
  VERITRACE_BILINGUAL_ONNX_ASSET,
  type AssetDescriptor,
  type L2PromptPreset,
  type MediaType,
  type PipelineOptions,
  type VeriTraceEngine,
} from '../index.js';

const DEFAULT_ONNX_ASSETS: AssetDescriptor[] = [
  VERITRACE_BILINGUAL_ONNX_ASSET,
  TAMARILLO_V3_ONNX_ASSET,
  DESKLIB_ONNX_ASSET,
  MPU_ZH_ONNX_ASSET,
  MPU_EN_ONNX_ASSET,
  COMMFOR_ONNX_ASSET,
  SIGLIP_AI_DETECTOR_ONNX_ASSET,
  UNIVFD_CLIP_ONNX_ASSET,
  D3_XCLIP_ONNX_ASSET,
];

const __dirname = dirname(fileURLToPath(import.meta.url));

function resolvePublicDir(): string {
  const candidates = [
    join(__dirname, '..', '..', 'public'),
    join(process.cwd(), 'public'),
  ];
  for (const dir of candidates) {
    if (existsSync(dir)) return dir;
  }
  return candidates[0];
}

export function inferMediaType(
  fileName: string,
  mimeType?: string,
): MediaType {
  if (mimeType?.startsWith('image/')) return 'image';
  if (mimeType?.startsWith('video/')) return 'video';
  if (mimeType?.startsWith('text/')) return 'text';

  const ext = extname(fileName).toLowerCase();
  if (['.png', '.jpg', '.jpeg', '.webp', '.gif', '.heic', '.tif', '.tiff', '.avif'].includes(ext)) {
    return 'image';
  }
  if (['.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'].includes(ext)) {
    return 'video';
  }
  return 'text';
}

export function createVeriTraceApp(
  engine: VeriTraceEngine = createDefaultVeriTraceEngine(),
): Hono {
  const app = new Hono();
  const publicDir = resolvePublicDir();
  for (const asset of DEFAULT_ONNX_ASSETS) {
    engine.assetManager.registerAsset(asset);
  }

  app.use('/api/*', cors());

  app.get('/', async (c) => {
    const htmlPath = join(publicDir, 'index.html');
    if (!existsSync(htmlPath)) {
      return c.text('VeriTrace Web UI not found.', 404);
    }
    const html = await readFile(htmlPath, 'utf8');
    return c.html(html);
  });

  app.get('/api/health', async (c) => {
    const hardware = await probeHardwareCapabilities();
    const sidecarConfigured = defaultSidecarClient.isConfigured();
    const sidecarHealth = sidecarConfigured
      ? await defaultSidecarClient.healthCheck()
      : null;
    return c.json({
      status: 'ok',
      service: 'veritrace-open',
      version: '0.2.0',
      mirror_mode: engine.assetManager.mirrorMode,
      cache_dir: engine.assetManager.cacheDir,
      l2_configured: Boolean(process.env.VERITRACE_L2_BASE_URL),
      sidecar_configured: sidecarConfigured,
      sidecar_health: sidecarHealth,
      onnx_cached_sessions: defaultOnnxSessionManager.getCachedModelCount(),
      plugin_count: engine.registry.list().length,
      hardware: {
        platform: hardware.platform,
        arch: hardware.arch,
        recommended_provider: hardware.recommendedProvider,
        preferred_providers: hardware.preferredProviders,
        onnx_runtime: hardware.onnxRuntimePackage,
      },
    });
  });

  app.get('/api/assets', (c) => {
    for (const asset of DEFAULT_ONNX_ASSETS) {
      engine.assetManager.registerAsset(asset);
    }
    const assets = engine.assetManager.listRegisteredAssets().map((a) => {
      const modality = a.id.includes('-text-')
        ? 'text'
        : a.id.includes('-image-')
          ? 'image'
          : a.id.includes('-video-')
            ? 'video'
            : 'other';
      return {
        id: a.id,
        modality,
        license: a.license ?? null,
        description: a.description ?? a.name ?? null,
        file_name: a.fileName,
        sha256: a.sha256 ?? null,
        hugging_face_repo: a.huggingFaceRepo ?? null,
        downloaded: engine.assetManager.hasAsset(a.id),
        local_path: engine.assetManager.resolveAssetPath(a.id),
      };
    });
    return c.json({
      mirror_mode: engine.assetManager.mirrorMode,
      cache_dir: engine.assetManager.cacheDir,
      assets,
    });
  });

  app.get('/api/plugins', (c) => {
    const plugins = engine.registry.list().map((p) => ({
      id: p.id,
      name: p.name,
      version: p.version,
      description: p.description,
      layer: p.layer,
      supportedModalities: p.supportedModalities,
      isCommercial: Boolean(p.isCommercial),
    }));
    return c.json({ plugins });
  });

  app.get('/api/references', (c) => {
    return c.json({ references: Object.values(ACADEMIC_REFERENCES) });
  });

  app.post('/api/analyze/text', async (c) => {
    try {
      const body = (await c.req.json()) as {
        text?: string;
        options?: PipelineOptions;
      };
      if (!body.text || typeof body.text !== 'string') {
        return c.json({ error: 'Missing required string field: text' }, 400);
      }
      const report = await engine.orchestrator.analyze(
        { mediaType: 'text', text: body.text },
        body.options ?? {},
      );
      return c.json(report);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return c.json({ error: message }, 500);
    }
  });

  app.post('/api/analyze/file', async (c) => {
    try {
      const form = await c.req.formData();
      const file = form.get('file');
      if (!(file instanceof File)) {
        return c.json({ error: 'Missing multipart file field: file' }, 400);
      }

      const arrayBuf = await file.arrayBuffer();
      const buffer = Buffer.from(arrayBuf);
      const mediaType = inferMediaType(file.name, file.type);

      const presetRaw = form.get('l2PromptPreset');
      const l2PromptPreset: L2PromptPreset | undefined =
        presetRaw === 'ecommerce_refund' ||
          presetRaw === 'document_tampering' ||
          presetRaw === 'general'
          ? presetRaw
          : undefined;

      const options: PipelineOptions = {
        forceL2: form.get('forceL2') === 'true',
        disableL2: form.get('disableL2') === 'true',
        l2PromptPreset,
      };

      let extractedContext: {
        file_name: string;
        format: string;
        extracted_text: string;
        paragraphs: string[];
        warnings: string[];
      } | undefined;
      let textContent: string | undefined;
      if (mediaType === 'text') {
        const extracted = extractDocumentText(buffer, file.name, file.type || undefined);
        textContent = extracted.text;
        extractedContext = {
          file_name: file.name,
          format: extracted.format,
          extracted_text: extracted.text,
          paragraphs: extracted.paragraphs,
          warnings: extracted.warnings,
        };
      }

      const report = await engine.orchestrator.analyze(
        {
          mediaType,
          buffer,
          text: textContent,
          fileName: file.name,
          mimeType: file.type || undefined,
        },
        options,
      );
      return c.json(
        extractedContext ? { ...report, document_context: extractedContext } : report,
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return c.json({ error: message }, 500);
    }
  });

  return app;
}

export function startVeriTraceServer(
  options: { port?: number; host?: string } = {},
): void {
  const port = options.port ?? 3456;
  const host = options.host ?? '127.0.0.1';
  const app = createVeriTraceApp();

  serve({ fetch: app.fetch, port, hostname: host }, (info) => {
    console.log(
      `\n  VeriTrace Open Forensics Engine running at:\n  -> Web UI & REST API: http://${host}:${info.port}\n`,
    );
  });
}
