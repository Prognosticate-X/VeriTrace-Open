import { createHash } from 'node:crypto';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  aggregateFrameScores,
  applyTemperatureScaling,
  calibrateEvidences,
  createDefaultVeriTraceEngine,
  EvidenceReportSchema,
  isLikelySourceCode,
  L2_IMAGE_PROMPT_TEMPLATES,
  LocalAssetManager,
  parseImageForensicHeader,
  probeHardwareCapabilities,
  RADAR_ONNX_ASSET,
} from '../src/index.js';
import { createVeriTraceApp } from '../src/server/api.js';

function createFakePngWithTextChunk(key: string, value: string): Buffer {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const payload = Buffer.concat([
    Buffer.from(key, 'latin1'),
    Buffer.from([0]),
    Buffer.from(value, 'latin1'),
  ]);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(payload.length, 0);
  const type = Buffer.from('tEXt', 'ascii');
  const crc = Buffer.alloc(4);
  const iend = Buffer.from([
    0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
  ]);
  return Buffer.concat([sig, len, type, payload, crc, iend]);
}

function createFakePngWithC2pa(): Buffer {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const payload = Buffer.from(
    'jumb c2pa.claim claim_generator:OpenAI DALL-E c2pa.actions trainedAlgorithmicMedia c2pa.signature urn:uuid:12345678-1234-4123-8123-123456789abc',
    'latin1',
  );
  const len = Buffer.alloc(4);
  len.writeUInt32BE(payload.length, 0);
  const type = Buffer.from('caBX', 'ascii');
  const crc = Buffer.alloc(4);
  return Buffer.concat([sig, len, type, payload, crc]);
}

describe('VeriTrace Core Pipeline & Guardrails', () => {
  it('abstains on short text (< 50 chars) and returns uncertain verdict', async () => {
    const { orchestrator } = createDefaultVeriTraceEngine();
    const report = await orchestrator.analyze(
      { mediaType: 'text', text: '这是一段很短的话。' },
      { disableL2: true },
    );
    expect(() => EvidenceReportSchema.parse(report)).not.toThrow();
    expect(report.overall_verdict).toBe('uncertain');
    expect(report.evidences[0].abstained).toBe(true);
    expect(report.evidences[0].references.length).toBeGreaterThan(0);
  });

  it('detects source code and abstains to prevent false positives', async () => {
    const code = `
import { readFile } from 'node:fs/promises';
export async function loadData(path: string): Promise<string> {
  const raw = await readFile(path, 'utf8');
  return raw.trim();
}
`;
    expect(isLikelySourceCode(code)).toBe(true);
    const { orchestrator } = createDefaultVeriTraceEngine();
    const report = await orchestrator.analyze(
      { mediaType: 'text', text: code },
      { disableL2: true },
    );
    expect(report.overall_verdict).toBe('uncertain');
    expect(report.evidences[0].abstained).toBe(true);
  });

  it('scores formulaic LLM-style prose higher than human informal prose', async () => {
    const { orchestrator } = createDefaultVeriTraceEngine();
    const aiLike = `综上所述，人工智能技术在现代社会中具有重要意义。值得注意的是，不仅如此，这项技术还在多个行业中发挥着不可或缺的作用。与此同时，一方面它显著提升了生产效率，另一方面也带来了新的合规挑战。总而言之，展望未来，我们需要在创新与安全之间取得平衡。`;
    const humanLike = `昨天加班到十一点半，楼下便利店关东煮居然只剩萝卜了。唉，随便啃了个饭团回家！本来想把这段架构重构完再睡，结果一查日志发现是第三方接口悄悄改了字段名，气死我了——明天早上开会必须吐槽一下。`;

    const aiReport = await orchestrator.analyze(
      { mediaType: 'text', text: aiLike },
      { disableL2: true },
    );
    const humanReport = await orchestrator.analyze(
      { mediaType: 'text', text: humanLike },
      { disableL2: true },
    );

    expect(aiReport.calibrated_score).toBeGreaterThan(
      humanReport.calibrated_score,
    );
    expect(aiReport.overall_verdict).toBe('likely_ai');
  });

  it('short-circuits immediately when L0 C2PA finds verified AI signature', async () => {
    const { orchestrator } = createDefaultVeriTraceEngine();
    const c2paPng = createFakePngWithC2pa();
    const report = await orchestrator.analyze({
      mediaType: 'image',
      buffer: c2paPng,
      fileName: 'signed.png',
    });

    expect(report.short_circuited).toBe(true);
    expect(report.overall_verdict).toBe('verified_ai_signature');
    expect(report.confidence).toBe('high');
    expect(
      report.evidences.some(
        (e) => e.plugin_id === 'l0-c2pa-verifier' && e.is_hard_ai_signature,
      ),
    ).toBe(true);
  });

  it('detects Stable Diffusion parameters in PNG tEXt chunks via L0 metadata inspector', async () => {
    const { orchestrator } = createDefaultVeriTraceEngine();
    const sdPng = createFakePngWithTextChunk(
      'parameters',
      'masterpiece, cybernetic city\nNegative prompt: blurry\nSteps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7',
    );
    const report = await orchestrator.analyze({
      mediaType: 'image',
      buffer: sdPng,
      fileName: 'sd_output.png',
    });

    expect(report.overall_verdict).toBe('verified_ai_signature');
    const metaEv = report.evidences.find(
      (e) => e.plugin_id === 'l0-metadata-inspector',
    );
    expect(metaEv?.is_hard_ai_signature).toBe(true);
  });

  it('applies temperature scaling properly and preserves uncertain band', () => {
    const softened = applyTemperatureScaling(0.95, 1.5);
    expect(softened).toBeLessThan(0.95);
    expect(softened).toBeGreaterThan(0.5);

    const cal = calibrateEvidences([
      {
        plugin_id: 'mock',
        layer: 'L1',
        evidence_type: 'statistical',
        raw_score: 0.52,
        reliability: 0.8,
        is_hard_ai_signature: false,
        abstained: false,
        summary: 'ambiguous',
        warnings: [],
        references: [],
        artifacts: { metadata_fields: {}, bounding_boxes: [], timestamps_sec: [] },
        latency_ms: 1,
      },
    ]);
    expect(cal.verdict).toBe('uncertain');
    expect(cal.inUncertainBand).toBe(true);
  });

  it('rewrites Hugging Face URLs to hf-mirror and verifies SHA-256 checksums', async () => {
    const manager = new LocalAssetManager({ mirrorMode: 'hf-mirror' });
    const url = manager.resolveDownloadUrl(RADAR_ONNX_ASSET);
    expect(url).toContain('hf-mirror.com');

    const tmp = await mkdtemp(join(tmpdir(), 'veritrace-test-'));
    const sampleFile = join(tmp, 'sample.bin');
    const content = Buffer.from('veritrace-checksum-test');
    await writeFile(sampleFile, content);
    const expectedHash = createHash('sha256').update(content).digest('hex');

    expect(await manager.verifySha256(sampleFile, expectedHash)).toBe(true);
    expect(await manager.verifySha256(sampleFile, '0'.repeat(64))).toBe(false);
  });

  it('serves REST API endpoints (/api/health, /api/plugins, /api/references, /api/analyze/text)', async () => {
    const app = createVeriTraceApp();

    const healthRes = await app.request('/api/health');
    expect(healthRes.status).toBe(200);
    const health = (await healthRes.json()) as { status: string; plugin_count: number };
    expect(health.status).toBe('ok');
    expect(health.plugin_count).toBeGreaterThanOrEqual(5);

    const refsRes = await app.request('/api/references');
    expect(refsRes.status).toBe(200);
    const refs = (await refsRes.json()) as { references: unknown[] };
    expect(refs.references.length).toBeGreaterThanOrEqual(8);

    const analyzeRes = await app.request('/api/analyze/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: '这是一段过短文本',
        options: { disableL2: true },
      }),
    });
    expect(analyzeRes.status).toBe(200);
    const report = await analyzeRes.json();
    expect(() => EvidenceReportSchema.parse(report)).not.toThrow();
  });

  it('probes local ONNX hardware backends and parses PNG diffusion native resolution', async () => {
    const hw = await probeHardwareCapabilities();
    expect(hw.preferredProviders.includes('cpu')).toBe(true);
    expect(hw.recommendedProvider).toBeTruthy();

    // Minimal PNG header with IHDR 1024x1024 (SDXL/Flux canonical bucket)
    const png1024 = Buffer.alloc(32);
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(png1024, 0);
    Buffer.from('IHDR', 'ascii').copy(png1024, 12);
    png1024.writeUInt32BE(1024, 16);
    png1024.writeUInt32BE(1024, 20);

    const header = parseImageForensicHeader(png1024);
    expect(header.format).toBe('png');
    expect(header.width).toBe(1024);
    expect(header.height).toBe(1024);

    const { orchestrator } = createDefaultVeriTraceEngine();
    const report = await orchestrator.analyze(
      { mediaType: 'image', buffer: png1024, fileName: 'gen.png' },
      { disableL2: true },
    );
    const l1Img = report.evidences.find((e) => e.plugin_id === 'l1-image-detector');
    expect(l1Img).toBeDefined();
    expect(l1Img?.artifacts.metadata_fields.is_diffusion_native_resolution).toBe(true);
    expect(l1Img?.references.length).toBeGreaterThanOrEqual(3);
  });

  it('aggregates video frame scores into temporal confidence and anomaly timestamps', () => {
    const agg = aggregateFrameScores([
      { frameIndex: 0, timestampSec: 0.0, score: 0.45 },
      { frameIndex: 1, timestampSec: 2.0, score: 0.72 },
      { frameIndex: 2, timestampSec: 4.0, score: 0.68 },
      { frameIndex: 3, timestampSec: 6.0, score: 0.42 },
    ]);
    expect(agg.peakScore).toBe(0.72);
    expect(agg.anomalousTimestampsSec).toEqual([2, 4]);
    expect(agg.aggregatedScore).toBeGreaterThan(agg.meanScore);
    expect(Object.keys(L2_IMAGE_PROMPT_TEMPLATES)).toContain('ecommerce_refund');
  });
});
