import { LocalAssetManager, type LocalAssetManagerOptions } from './assets/asset-manager.js';
import { ForensicOrchestrator } from './core/orchestrator.js';
import { PluginRegistry } from './core/plugin.js';
import { L0C2paVerifierPlugin } from './plugins/l0/c2pa-verifier.js';
import { L0MetadataInspectorPlugin } from './plugins/l0/metadata-inspector.js';
import { L0VideoFfprobePlugin } from './plugins/l0/video-ffprobe.js';
import { L1ImageDetectorPlugin } from './plugins/l1/image-detector.js';
import { L1TextDetectorPlugin } from './plugins/l1/text-detector.js';
import { L1VideoDetectorPlugin } from './plugins/l1/video-detector.js';
import { L2OpenAiMllmPlugin } from './plugins/l2/openai-mllm.js';
import { L2TextRecoveryPlugin } from './plugins/l2/recovery-detector.js';

export * from './core/schema.js';
export * from './core/plugin.js';
export * from './core/plugin-loader.js';
export * from './core/calibration.js';
export * from './core/conflict-calibration.js';
export * from './core/orchestrator.js';
export * from './core/references.js';
export * from './assets/asset-manager.js';
export * from './assets/tamarillo-asset.js';
export * from './runtime/onnx-backend.js';
export * from './runtime/onnx-session.js';
export * from './runtime/hf-tokenizer.js';
export * from './runtime/onnx-preprocess.js';
export * from './runtime/document-extract.js';
export * from './runtime/sidecar-client.js';
export * from './plugins/l0/c2pa-verifier.js';
export * from './plugins/l0/metadata-inspector.js';
export * from './plugins/l0/text-sanitizer.js';
export * from './plugins/l0/video-ffprobe.js';
export * from './plugins/l1/text-detector.js';
export * from './plugins/l1/image-detector.js';
export * from './plugins/l1/video-detector.js';
export * from './plugins/l1/video-split.js';
export * from './plugins/l2/prompt-templates.js';
export * from './plugins/l2/openai-mllm.js';
export * from './plugins/l2/recovery-detector.js';

export interface VeriTraceEngine {
  orchestrator: ForensicOrchestrator;
  registry: PluginRegistry;
  assetManager: LocalAssetManager;
}

/**
 * Creates a ready-to-use VeriTrace engine pre-loaded with all open-source
 * L0, L1, and L2 plugins (Apache-2.0 / MIT clean).
 */
export function createDefaultVeriTraceEngine(
  assetOptions?: LocalAssetManagerOptions,
): VeriTraceEngine {
  const assetManager = new LocalAssetManager(assetOptions);
  const registry = new PluginRegistry();

  registry
    .register(new L0C2paVerifierPlugin())
    .register(new L0MetadataInspectorPlugin())
    .register(new L0VideoFfprobePlugin())
    .register(new L1TextDetectorPlugin())
    .register(new L1ImageDetectorPlugin())
    .register(new L1VideoDetectorPlugin())
    .register(new L2OpenAiMllmPlugin())
    .register(new L2TextRecoveryPlugin());

  const orchestrator = new ForensicOrchestrator({
    registry,
    assetManager,
  });

  return { orchestrator, registry, assetManager };
}
