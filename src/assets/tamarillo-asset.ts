import type { AssetDescriptor } from '../core/plugin.js';

/**
 * P0 L1 ONNX Upgrade: Tamarillo v3 (Dec 2026, Apache-2.0)
 * ModernBERT-base (395.8M), native 2048-8192 context, 5.0% ESL FPR vs Desklib 49.5%.
 * Drop-in companion to Desklib in VeriTrace-Open.
 */
export const TAMARILLO_V3_ONNX_ASSET: AssetDescriptor = {
  id: 'l1-text-tamarillo-v3-en-onnx',
  name: 'Tamarillo AI Text Forensics Guard v3 (Apache-2.0 ModernBERT ONNX)',
  version: '3.0.0',
  license: 'Apache-2.0',
  fileName: 'models/text/tamarillo-v3/model_fp16.onnx',
  huggingFaceRepo: 'Tamarillo/ai-text-forensics-guard-base-en',
  url: 'https://huggingface.co/Tamarillo/ai-text-forensics-guard-base-en/resolve/main/onnx/model_fp16.onnx',
  mirrorUrl: 'https://hf-mirror.com/Tamarillo/ai-text-forensics-guard-base-en/resolve/main/onnx/model_fp16.onnx',
  sha256: '53a499c63f814749ba6e9b25c7c2aa912a59ce415b694fb67fcf2d571d4459a7',
  description: 'ModernBERT 2K-8K long-context English AI detector with 5.0% ESL FPR and DeepSeek-R1/Humanizer OOD coverage.',
};
