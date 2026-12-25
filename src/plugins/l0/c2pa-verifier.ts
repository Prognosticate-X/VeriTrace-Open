import { readFile } from 'node:fs/promises';
import type {
  AssetManager,
  ForensicPlugin,
  PipelineContext,
} from '../../core/plugin.js';
import { ACADEMIC_REFERENCES } from '../../core/references.js';
import type { MediaInput, PluginEvidence } from '../../core/schema.js';

const C2PA_MP4_UUID = Buffer.from('d8fec3d61b0e483c92975828877ec481', 'hex');

const AI_DIGITAL_SOURCE_URIS = [
  'trainedAlgorithmicMedia',
  'compositeWithTrainedAlgorithmicMedia',
  'algorithmicMedia',
];

const KNOWN_AI_CLAIM_GENERATORS = [
  'OpenAI',
  'DALL-E',
  'ChatGPT',
  'Sora',
  'Adobe Firefly',
  'Firefly',
  'Midjourney',
  'Google',
  'Imagen',
  'Veo',
  'Bing Image Creator',
  'Microsoft Designer',
  'Stability',
  'Stable Diffusion',
  'Flux',
  'Runway',
  'Kling',
];

interface C2paScanResult {
  hasJumbfContainer: boolean;
  containerFormat: string | null;
  hasClaimBox: boolean;
  hasSignatureBox: boolean;
  digitalSourceTypes: string[];
  matchedGenerators: string[];
  manifestLabels: string[];
}

function scanC2paBuffer(buf: Buffer): C2paScanResult {
  let hasJumbfContainer = false;
  let containerFormat: string | null = null;

  // 1. Check PNG caBX chunk
  if (
    buf.length > 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47
  ) {
    if (buf.includes(Buffer.from('caBX', 'ascii'))) {
      hasJumbfContainer = true;
      containerFormat = 'PNG (caBX chunk)';
    }
  }

  // 2. Check JPEG APP11 (0xFF 0xEB) + 'JP' JUMBF marker
  if (buf.length > 4 && buf[0] === 0xff && buf[1] === 0xd8) {
    let offset = 2;
    while (offset + 4 < buf.length) {
      if (buf[offset] !== 0xff) break;
      const marker = buf[offset + 1];
      if (marker === 0xda || marker === 0xd9) break;
      const length = buf.readUInt16BE(offset + 2);
      if (marker === 0xeb && offset + 6 < buf.length) {
        if (buf[offset + 4] === 0x4a && buf[offset + 5] === 0x50) {
          hasJumbfContainer = true;
          containerFormat = 'JPEG (APP11 JUMBF)';
          break;
        }
      }
      if (length < 2) break;
      offset += 2 + length;
    }
  }

  // 3. Check WebP RIFF C2PA chunk
  if (
    buf.length > 12 &&
    buf.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buf.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    if (buf.includes(Buffer.from('C2PA', 'ascii'))) {
      hasJumbfContainer = true;
      containerFormat = 'WebP (RIFF C2PA)';
    }
  }

  // 4. Check MP4/MOV ISO BMFF C2PA UUID box
  if (buf.includes(C2PA_MP4_UUID)) {
    hasJumbfContainer = true;
    containerFormat = 'MP4/MOV (ISO BMFF C2PA UUID)';
  }

  // Generic JUMBF superbox signature ('jumb' + 'c2pa')
  const hasC2paMagic =
    buf.includes(Buffer.from('c2pa', 'ascii')) &&
    (buf.includes(Buffer.from('jumb', 'ascii')) ||
      buf.includes(Buffer.from('c2pa.claim', 'ascii')));

  if (hasC2paMagic && !hasJumbfContainer) {
    hasJumbfContainer = true;
    containerFormat = 'JUMBF (generic c2pa superbox)';
  }

  if (!hasJumbfContainer) {
    return {
      hasJumbfContainer: false,
      containerFormat: null,
      hasClaimBox: false,
      hasSignatureBox: false,
      digitalSourceTypes: [],
      matchedGenerators: [],
      manifestLabels: [],
    };
  }

  // Scan printable ASCII/UTF-8 strings inside the JUMBF payload
  const latin = buf.toString('latin1');
  const hasClaimBox =
    latin.includes('c2pa.claim') || latin.includes('claim_generator');
  const hasSignatureBox =
    latin.includes('c2pa.signature') || latin.includes('c2cs');

  const digitalSourceTypes = AI_DIGITAL_SOURCE_URIS.filter((uri) =>
    latin.includes(uri),
  );
  const matchedGenerators = KNOWN_AI_CLAIM_GENERATORS.filter((gen) =>
    latin.toLowerCase().includes(gen.toLowerCase()),
  );

  const urnMatches = latin.match(/urn:uuid:[0-9a-f-]{36}/gi) ?? [];
  const manifestLabels = Array.from(new Set(urnMatches)).slice(0, 5);

  return {
    hasJumbfContainer,
    containerFormat,
    hasClaimBox,
    hasSignatureBox,
    digitalSourceTypes,
    matchedGenerators,
    manifestLabels,
  };
}

/**
 * L0 C2PA Provenance & JUMBF Manifest Verifier (Zero-Compile Pure TypeScript).
 * Inspects ISO/IEC 19566-5 JUMBF boxes across JPEG, PNG, WebP, and MP4/MOV.
 */
export class L0C2paVerifierPlugin implements ForensicPlugin {
  readonly id = 'l0-c2pa-verifier';
  readonly name = 'C2PA Provenance & JUMBF Verifier';
  readonly version = '0.1.0';
  readonly description =
    '零编译 C2PA / JUMBF 数字内容溯源凭证解析器（支持 JPEG/PNG/WebP/MP4）';
  readonly layer = 'L0' as const;
  readonly supportedModalities: Array<'image' | 'video'> = ['image', 'video'];

  async ensureAssets(_assetManager: AssetManager): Promise<void> {
    // Pure TypeScript zero-compile scanner; no external binaries required.
  }

  async analyze(
    input: MediaInput,
    _context: PipelineContext,
  ): Promise<PluginEvidence> {
    const start = performance.now();
    let buffer = input.buffer;
    if (!buffer && input.filePath) {
      buffer = await readFile(input.filePath);
    }

    if (!buffer || buffer.length === 0) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary: '未提供二进制媒体内容，跳过 C2PA 校验。',
        warnings: [],
        references: [ACADEMIC_REFERENCES.C2PA_V2_1],
        artifacts: { metadata_fields: {}, bounding_boxes: [], timestamps_sec: [] },
        latency_ms: Math.round(performance.now() - start),
      };
    }

    const scan = scanC2paBuffer(buffer);
    const latencyMs = Math.round(performance.now() - start);

    if (!scan.hasJumbfContainer) {
      return {
        plugin_id: this.id,
        layer: this.layer,
        evidence_type: 'hard_metadata',
        raw_score: null,
        reliability: 0,
        is_hard_ai_signature: false,
        abstained: true,
        summary:
          '未检测到 C2PA / JUMBF 数字溯源凭证（社交平台二次压缩通常会剥离元数据，需进入 L1/L2 检测）。',
        warnings: [],
        references: [ACADEMIC_REFERENCES.C2PA_V2_1],
        artifacts: {
          metadata_fields: { c2pa_present: false },
          bounding_boxes: [],
          timestamps_sec: [],
        },
        latency_ms: latencyMs,
      };
    }

    const hasAiAssertion =
      scan.digitalSourceTypes.length > 0 || scan.matchedGenerators.length > 0;
    const isHardAiSignature =
      hasAiAssertion && (scan.hasClaimBox || scan.hasSignatureBox);

    const warnings: string[] = [];
    if (scan.hasSignatureBox) {
      warnings.push(
        '已检测到 C2PA 签名容器结构；完整 X.509 证书链密码学验签可按需接入 @contentauth/c2pa WASM 模块。',
      );
    }

    const summary = isHardAiSignature
      ? `检测到 C2PA 数字溯源凭证（${scan.containerFormat}），包含 AI 生成声明（DigitalSourceType: ${scan.digitalSourceTypes.join(', ') || '未标明'}；签发工具特征: ${scan.matchedGenerators.join(', ') || '未知'}）。`
      : `检测到 C2PA 数字溯源容器（${scan.containerFormat}），但未发现明确的 AI 生成声明。`;

    return {
      plugin_id: this.id,
      layer: this.layer,
      evidence_type: 'hard_metadata',
      raw_score: isHardAiSignature ? 1.0 : 0.15,
      reliability: isHardAiSignature ? 1.0 : 0.6,
      is_hard_ai_signature: isHardAiSignature,
      abstained: false,
      summary,
      warnings,
      references: [ACADEMIC_REFERENCES.C2PA_V2_1],
      artifacts: {
        metadata_fields: {
          c2pa_present: true,
          container_format: scan.containerFormat,
          has_claim_box: scan.hasClaimBox,
          has_signature_box: scan.hasSignatureBox,
          digital_source_types: scan.digitalSourceTypes,
          matched_generators: scan.matchedGenerators,
          manifest_labels: scan.manifestLabels,
        },
        bounding_boxes: [],
        timestamps_sec: [],
      },
      latency_ms: latencyMs,
    };
  }
}
