import { createHash } from 'node:crypto';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { deflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import {
  aggregateFrameScores,
  applyTemperatureScaling,
  buildImageNchwTensor,
  calibrateEvidences,
  COMMFOR_ONNX_ASSET,
  computeRecoverySimilarity,
  computeSecondOrderTemporalDiscrepancy,
  computeSplitScore,
  createDefaultVeriTraceEngine,
  DESKLIB_ONNX_ASSET,
  detectPrimaryTextScript,
  encodeTextForOnnx,
  evaluateWithConflictAbstention,
  EvidenceReportSchema,
  extractDocumentText,
  HfTokenizer,
  isLikelySourceCode,
  L2_IMAGE_PROMPT_TEMPLATES,
  LocalAssetManager,
  logitsToAiProbability,
  MPU_EN_ONNX_ASSET,
  MPU_ZH_ONNX_ASSET,
  OnnxSessionManager,
  parseImageForensicHeader,
  probeHardwareCapabilities,
  resolveTokenizerJsonPath,
  sanitizeAndSplitText,
  SidecarForensicClient,
  TAMARILLO_V3_ONNX_ASSET,
  VERITRACE_BILINGUAL_LOGIT_BIAS,
  VERITRACE_BILINGUAL_ONNX_ASSET,
  VERITRACE_BILINGUAL_TEMPERATURE,
  withinChunkShuffle,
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

  it('routes Chinese and English text accurately and scores formulaic LLM prose higher', async () => {
    expect(detectPrimaryTextScript('这是一段标准的中文自然语言测试样本')).toBe('zh');
    expect(
      detectPrimaryTextScript(
        'This is a standard English natural language sample for routing.',
      ),
    ).toBe('en');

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
    expect(aiReport.evidences[0].artifacts.metadata_fields.routed_onnx_asset).toBe(
      MPU_ZH_ONNX_ASSET.id,
    );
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

  it('applies modality temperature scaling and decouples local tampering scores', () => {
    const softened = applyTemperatureScaling(0.95, 1.5);
    expect(softened).toBeLessThan(0.95);
    expect(softened).toBeGreaterThan(0.5);

    const cal = calibrateEvidences(
      [
        {
          plugin_id: 'mock-global',
          layer: 'L1',
          evidence_type: 'visual_artifact',
          raw_score: 0.22,
          reliability: 0.85,
          is_hard_ai_signature: false,
          abstained: false,
          summary: 'global image appears mostly real',
          warnings: [],
          references: [],
          artifacts: {
            metadata_fields: { local_tampering_score: 0.91 },
            bounding_boxes: [],
            timestamps_sec: [],
          },
          latency_ms: 10,
        },
      ],
      undefined,
      'image',
    );
    expect(cal.syntheticGenerationScore).toBeLessThan(0.35);
    expect(cal.localTamperingScore).toBe(0.91);
    expect(cal.calibratedScore).toBeGreaterThan(0.65);
    expect(cal.verdict).toBe('likely_ai');
  });

  it('defaults to hf-mirror for Apache-2.0/MIT Hugging Face assets and verifies SHA-256', async () => {
    const manager = new LocalAssetManager();
    expect(manager.mirrorMode).toBe('hf-mirror');
    const url = manager.resolveDownloadUrl(DESKLIB_ONNX_ASSET);
    expect(url).toContain('hf-mirror.com');
    expect(COMMFOR_ONNX_ASSET.id).toBe('l1-image-commfor-384-onnx');

    const tmp = await mkdtemp(join(tmpdir(), 'veritrace-test-'));
    const sampleFile = join(tmp, 'sample.bin');
    const content = Buffer.from('veritrace-checksum-test');
    await writeFile(sampleFile, content);
    const expectedHash = createHash('sha256').update(content).digest('hex');

    expect(await manager.verifySha256(sampleFile, expectedHash)).toBe(true);
    expect(await manager.verifySha256(sampleFile, '0'.repeat(64))).toBe(false);
  });

  it('initializes OnnxSessionManager and SidecarForensicClient cleanly without native deps', async () => {
    const onnxMgr = new OnnxSessionManager({ maxCachedSessions: 2 });
    const info = await onnxMgr.getRuntimeInfo();
    expect(info.providers.includes('cpu')).toBe(true);
    expect(onnxMgr.getCachedModelCount()).toBe(0);

    const sidecar = new SidecarForensicClient({ baseUrl: '' });
    expect(sidecar.isConfigured()).toBe(false);
    const hc = await sidecar.healthCheck();
    expect(hc.ok).toBe(false);
  });

  it('computes D&R (ICLR 2026) Within-Chunk Shuffling and recovery similarity accurately', () => {
    const text =
      'Artificial intelligence forensics requires transparent evidence chains and calibrated confidence scores.';
    const shuffled = withinChunkShuffle(text, 5, 2026);
    expect(shuffled).not.toBe(text);

    const exact = computeRecoverySimilarity(text, text);
    const poor = computeRecoverySimilarity(text, 'completely unrelated random words here');
    expect(exact.recoveryScore).toBeGreaterThan(0.9);
    expect(poor.recoveryScore).toBeLessThan(0.2);
  });

  it('computes D3 (ICCV 2025) second-order temporal discrepancy and frame aggregation', () => {
    const smoothFrames = [
      [0.1, 0.2, 0.3],
      [0.2, 0.3, 0.4],
      [0.3, 0.4, 0.5],
      [0.4, 0.5, 0.6],
    ];
    const jitteryFrames = [
      [0.1, 0.2, 0.3],
      [0.8, 0.1, 0.9],
      [0.2, 0.9, 0.1],
      [0.9, 0.2, 0.8],
    ];
    const d3Smooth = computeSecondOrderTemporalDiscrepancy(smoothFrames);
    const d3Jittery = computeSecondOrderTemporalDiscrepancy(jitteryFrames);
    expect(d3Jittery.meanSecondOrderDelta).toBeGreaterThan(
      d3Smooth.meanSecondOrderDelta,
    );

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

  it('serves REST API endpoints (/api/health, /api/plugins, /api/references, /api/analyze/text)', async () => {
    const app = createVeriTraceApp();

    const healthRes = await app.request('/api/health');
    expect(healthRes.status).toBe(200);
    const health = (await healthRes.json()) as {
      status: string;
      plugin_count: number;
    };
    expect(health.status).toBe('ok');
    expect(health.plugin_count).toBeGreaterThanOrEqual(7);

    const refsRes = await app.request('/api/references');
    expect(refsRes.status).toBe(200);
    const refs = (await refsRes.json()) as { references: unknown[] };
    expect(refs.references.length).toBeGreaterThanOrEqual(16);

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

    const png1024 = Buffer.alloc(32);
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(
      png1024,
      0,
    );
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
    const l1Img = report.evidences.find(
      (e) => e.plugin_id === 'l1-image-detector',
    );
    expect(l1Img).toBeDefined();
    expect(
      l1Img?.artifacts.metadata_fields.is_diffusion_native_resolution,
    ).toBe(true);
    expect(l1Img?.references.length).toBeGreaterThanOrEqual(1);
    expect(typeof report.synthetic_generation_score).toBe('number');
  });

  it('validates ONNX logit conversion, NCHW tensor normalization, and /api/assets endpoint', async () => {
    // Single-logit sigmoid & 2-class softmax
    const pSingle = logitsToAiProbability(new Float32Array([2.0]));
    expect(pSingle).not.toBeNull();
    expect(pSingle!).toBeGreaterThan(0.85);

    const pTwo = logitsToAiProbability(new Float32Array([0.0, 2.0]));
    expect(pTwo).not.toBeNull();
    expect(pTwo!).toBeGreaterThan(0.85);

    // 2x2 RGB -> NCHW Float32 tensor
    const rgb = new Uint8Array(2 * 2 * 3).fill(255);
    const tensor = buildImageNchwTensor(rgb, {
      targetSize: 2,
      mean: [0.5, 0.5, 0.5],
      std: [0.5, 0.5, 0.5],
    });
    expect(tensor.type).toBe('float32');
    expect(tensor.dims).toEqual([1, 3, 2, 2]);
    expect((tensor.data as Float32Array)[0]).toBeCloseTo(1.0, 4);

    // /api/assets & enhanced /api/health
    const app = createVeriTraceApp();
    const healthRes = await app.request('/api/health');
    expect(healthRes.status).toBe(200);
    const health = (await healthRes.json()) as {
      sidecar_configured: boolean;
      onnx_cached_sessions: number;
    };
    expect(typeof health.sidecar_configured).toBe('boolean');
    expect(typeof health.onnx_cached_sessions).toBe('number');

    const assetsRes = await app.request('/api/assets');
    expect(assetsRes.status).toBe(200);
    const assetsBody = (await assetsRes.json()) as {
      mirror_mode: string;
      assets: Array<{ id: string }>;
    };
    expect(assetsBody.assets.length).toBeGreaterThanOrEqual(7);
    expect(assetsBody.assets.some((a) => a.id === 'l1-text-desklib-en-onnx')).toBe(true);
  });

  it('isolates text model directories and prefers model-specific tokenizer.json', async () => {
    const dirs = new Set([
      dirname(DESKLIB_ONNX_ASSET.fileName),
      dirname(MPU_ZH_ONNX_ASSET.fileName),
      dirname(MPU_EN_ONNX_ASSET.fileName),
    ]);
    expect(dirs.size).toBe(3);

    const tmp = await mkdtemp(join(tmpdir(), 'veritrace-tok-'));
    const modelPath = join(tmp, 'sample.onnx');
    const siblingTok = join(tmp, 'tokenizer.json');
    const sidecarTok = join(tmp, 'sample.tokenizer.json');

    await writeFile(
      siblingTok,
      JSON.stringify({ model: { vocab: { '[CLS]': 1, '[SEP]': 2, '[UNK]': 0, hello: 10 } } }),
    );
    expect(resolveTokenizerJsonPath(modelPath)).toBe(siblingTok);
    const encSibling = await encodeTextForOnnx('hello', modelPath);
    expect(encSibling?.feeds.input_ids.data).toEqual(new BigInt64Array([1n, 10n, 2n]));

    await writeFile(
      sidecarTok,
      JSON.stringify({ model: { vocab: { '[CLS]': 1, '[SEP]': 2, '[UNK]': 0, hello: 42 } } }),
    );
    expect(resolveTokenizerJsonPath(modelPath)).toBe(sidecarTok);
    const encSidecar = await encodeTextForOnnx('hello', modelPath);
    expect(encSidecar?.feeds.input_ids.data).toEqual(new BigInt64Array([1n, 42n, 2n]));
  });

  it('supports real WordPiece, ByteLevel BPE, and Unigram Viterbi tokenization with [SEP]-safe truncation', () => {
    // WordPiece: BertNormalizer (CJK spacing + lowercase) + ## continuing subword
    const wp = new HfTokenizer({
      model: {
        type: 'WordPiece',
        unk_token: '[UNK]',
        continuing_subword_prefix: '##',
        vocab: {
          '[PAD]': 0,
          '[UNK]': 100,
          '[CLS]': 101,
          '[SEP]': 102,
          play: 10,
          '##ing': 11,
          '你': 20,
          '好': 21,
          '!': 30,
        },
      },
      normalizer: {
        type: 'BertNormalizer',
        clean_text: true,
        handle_chinese_chars: true,
        strip_accents: null,
        lowercase: true,
      },
    });
    const wpEnc = wp.encode('你好Playing!', 32);
    expect(wpEnc.inputIds).toEqual([101, 20, 21, 10, 11, 30, 102]);
    expect(wpEnc.truncated).toBe(false);

    // ByteLevel BPE: Ġ prefix space + merge priority
    const bpe = new HfTokenizer({
      model: {
        type: 'BPE',
        unk_token: '<unk>',
        vocab: {
          '<s>': 0,
          '<pad>': 1,
          '</s>': 2,
          '<unk>': 3,
          h: 10,
          i: 11,
          hi: 12,
          'Ġ': 20,
          'Ġh': 21,
          'Ġhi': 22,
        },
        merges: ['Ġ h', 'Ġh i', 'h i'],
      },
      pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false },
      post_processor: { type: 'RobertaProcessing', cls: ['<s>', 0], sep: ['</s>', 2] },
    });
    const bpeEnc = bpe.encode('hi hi', 32);
    expect(bpeEnc.inputIds).toEqual([0, 12, 22, 2]);

    // Unigram Viterbi DP: picks higher log-prob split + Metaspace + preserves trailing [SEP]
    const uni = new HfTokenizer({
      model: {
        type: 'Unigram',
        unk_id: 3,
        vocab: [
          ['[PAD]', 0],
          ['[CLS]', 0],
          ['[SEP]', 0],
          ['[UNK]', 0],
          ['▁a', -1.0],
          ['b', -1.0],
          ['▁ab', -5.0], // worse than -1.0 + -1.0 = -2.0
          ['▁c', -1.0],
        ],
      },
      normalizer: {
        type: 'Sequence',
        normalizers: [{ type: 'Strip', strip_left: true, strip_right: true }],
      },
      pre_tokenizer: { type: 'Metaspace', replacement: '▁', prepend_scheme: 'always', split: true },
    });
    const uniEnc = uni.encode('ab c', 16);
    expect(uniEnc.inputIds).toEqual([1, 4, 5, 7, 2]);
    const uniTrunc = uni.encode('ab c ab c', 5);
    expect(uniTrunc.truncated).toBe(true);
    expect(uniTrunc.inputIds.length).toBe(5);
    expect(uniTrunc.inputIds[0]).toBe(1);
    expect(uniTrunc.inputIds[4]).toBe(2);
  });

  it('extracts text from synthetic .docx ZIP, FlateDecode .pdf, and code files via API', async () => {
    // Minimal stored (method=0) ZIP containing word/document.xml
    const xml = Buffer.from(
      '<?xml version="1.0"?><w:document><w:body><w:p><w:r><w:t>综上所述，这段 Word 文档正文用于测试提取链路是否正常。</w:t></w:r></w:p><w:p><w:r><w:t>值得注意的是，第二段也应被正确引用并带段落编号。</w:t></w:r></w:p></w:body></w:document>',
      'utf8',
    );
    const nameBuf = Buffer.from('word/document.xml', 'utf8');
    const local = Buffer.alloc(30 + nameBuf.length + xml.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt32LE(xml.length, 18);
    local.writeUInt32LE(xml.length, 22);
    nameBuf.copy(local, 30);
    xml.copy(local, 30 + nameBuf.length);

    const cd = Buffer.alloc(46 + nameBuf.length);
    cd.writeUInt32LE(0x02014b50, 0);
    cd.writeUInt16LE(20, 4);
    cd.writeUInt16LE(20, 6);
    cd.writeUInt32LE(xml.length, 20);
    cd.writeUInt32LE(xml.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    cd.writeUInt32LE(0, 42);
    nameBuf.copy(cd, 46);

    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(0x06054b50, 0);
    eocd.writeUInt16LE(1, 8);
    eocd.writeUInt16LE(1, 10);
    eocd.writeUInt32LE(cd.length, 12);
    eocd.writeUInt32LE(local.length, 16);

    const docxBuf = Buffer.concat([local, cd, eocd]);
    const docxRes = extractDocumentText(docxBuf, 'sample.docx');
    expect(docxRes.format).toBe('docx');
    expect(docxRes.paragraphs.length).toBe(2);
    expect(docxRes.text).toContain('综上所述');

    // Minimal FlateDecode PDF content stream
    const streamData = deflateSync(
      Buffer.from('BT /F1 12 Tf (In conclusion, this PDF text stream verifies extraction.) Tj ET', 'latin1'),
    );
    const pdfBuf = Buffer.concat([
      Buffer.from(`%PDF-1.4\n1 0 obj << /Length ${streamData.length} /Filter /FlateDecode >>\nstream\n`, 'latin1'),
      streamData,
      Buffer.from('\nendstream\nendobj\n%%EOF', 'latin1'),
    ]);
    const pdfRes = extractDocumentText(pdfBuf, 'report.pdf');
    expect(pdfRes.format).toBe('pdf');
    expect(pdfRes.text).toContain('In conclusion, this PDF text stream');

    // Code file classification
    const codeRes = extractDocumentText(Buffer.from('export const x = 1;\n', 'utf8'), 'app.ts');
    expect(codeRes.format).toBe('code');

    // /api/analyze/file returns document_context for .docx
    const app = createVeriTraceApp();
    const form = new FormData();
    form.append('file', new File([docxBuf], 'sample.docx', { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' }));
    form.append('disableL2', 'true');
    const res = await app.request('/api/analyze/file', { method: 'POST', body: form });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { document_context?: { format: string; paragraphs: string[] } };
    expect(body.document_context?.format).toBe('docx');
    expect(body.document_context?.paragraphs.length).toBe(2);
  });

  it('sanitizes zero-width/homoglyph evasion and separates <think> reasoning traces at L0/L1', async () => {
    const raw = `<think>Let me carefully plan this response.</think>In c\u043Enclusi\u043En, \u200B\u200B\u200B\u200Bthis\u00A0\u00A0\u00A0\u00A0\u00A0\u00A0comprehensive overview plays a crucial role. Furthermore, it is worth noting that moreover this is of paramount importance in today's fast-paced world.`;
    const res = sanitizeAndSplitText(raw);
    expect(res.evasionDetected).toBe(true);
    expect(res.stats.zeroWidthRemoved).toBe(4);
    expect(res.stats.homoglyphsNormalized).toBe(2);
    expect(res.stats.abnormalWhitespaceNormalized).toBe(6);
    expect(res.stats.hadReasoningTrace).toBe(true);
    expect(res.reasoningTrace).toContain('Let me carefully plan');
    expect(res.cleanText).toContain('In conclusion');
    expect(res.cleanText).not.toContain('<think>');

    const { orchestrator } = createDefaultVeriTraceEngine();
    const report = await orchestrator.analyze(
      { mediaType: 'text', text: raw },
      { disableL2: true },
    );
    const l1 = report.evidences.find((e) => e.plugin_id === 'l1-text-detector');
    expect(l1?.artifacts.metadata_fields.evasion_detected).toBe(true);
    expect(l1?.artifacts.metadata_fields.had_reasoning_trace).toBe(true);
  });

  it('computes ECCV 2026 SPLIT (TTR + LSMI) video scores accurately', () => {
    const smoothFrames = [
      [1, 0, 0],
      [0.98, 0.2, 0],
      [0.92, 0.39, 0],
      [0.83, 0.56, 0],
    ];
    const jitterFrames = [
      [1, 0, 0],
      [0.2, 0.98, 0],
      [0.99, 0.14, 0],
      [0.1, 0.99, 0],
    ];
    const smoothRes = computeSplitScore(smoothFrames);
    const jitterRes = computeSplitScore(jitterFrames);
    expect(jitterRes.ttrScore).toBeGreaterThan(smoothRes.ttrScore);
    expect(jitterRes.calibratedAiProb).toBeGreaterThan(smoothRes.calibratedAiProb);
    expect(jitterRes.frameAnomalies.length).toBe(2);
  });

  it('enforces conflict-aware abstention and length-conditional calibration', () => {
    // Conflicting strong detectors -> conflicting_evidence
    const conflict = evaluateWithConflictAbstention([
      { source: 'l1-onnx', layer: 'L1', score: 0.92, reliability: 0.9 },
      { source: 'l2-mllm', layer: 'L2', score: 0.12, reliability: 0.85 },
    ]);
    expect(conflict.verdict).toBe('conflicting_evidence');
    expect(conflict.confidence).toBe('low');
    expect(conflict.conflictSpread).toBeGreaterThanOrEqual(0.45);

    // Valid hardware C2PA contradicting high AI score -> conflicting_evidence
    const c2paConflict = evaluateWithConflictAbstention(
      [{ source: 'l1-image', layer: 'L1', score: 0.88, reliability: 0.9 }],
      { hasValidHardwareC2pa: true },
    );
    expect(c2paConflict.verdict).toBe('conflicting_evidence');

    // Short text length-conditional damping (<150 chars)
    const shortDamped = evaluateWithConflictAbstention(
      [{ source: 'l1-text', layer: 'L1', score: 0.85, reliability: 0.8 }],
      { textCharLength: 60 },
    );
    expect(shortDamped.lengthPenaltyApplied).toBe(true);
    expect(shortDamped.confidence).toBe('low');
    expect(shortDamped.calibratedScore).toBeLessThan(0.85);
  });

  it('registers Tamarillo v3 ONNX asset with hf-mirror support', () => {
    const mgr = new LocalAssetManager({ mirrorMode: 'hf-mirror' });
    mgr.registerAsset(TAMARILLO_V3_ONNX_ASSET);
    expect(mgr.resolveDownloadUrl(TAMARILLO_V3_ONNX_ASSET)).toContain('hf-mirror.com');
    expect(TAMARILLO_V3_ONNX_ASSET.license).toBe('Apache-2.0');
  });

  it('registers VeriTrace bilingual mDeBERTa-v3 ONNX asset and applies temperature scaling to logits', () => {
    expect(VERITRACE_BILINGUAL_ONNX_ASSET.license).toBe('MIT');
    expect(VERITRACE_BILINGUAL_ONNX_ASSET.sha256).toBe(
      'c48fe92e324e5220cd088d35cab21fbe87b80a8c97a9a6cf2bf3cf102f2de840',
    );
    const rawProb = logitsToAiProbability([0, 2.0]);
    const scaledProb = logitsToAiProbability([0, 2.0], VERITRACE_BILINGUAL_TEMPERATURE, VERITRACE_BILINGUAL_LOGIT_BIAS);
    const biasedProb = logitsToAiProbability([0, 2.0], VERITRACE_BILINGUAL_TEMPERATURE, -1.0);
    expect(rawProb).not.toBeNull();
    expect(scaledProb).not.toBeNull();
    expect(biasedProb).not.toBeNull();
    expect(scaledProb!).toBeGreaterThan(0.5);
    expect(scaledProb!).toBeLessThan(rawProb!);
    expect(biasedProb!).toBeGreaterThan(0);
    expect(biasedProb!).toBeLessThan(scaledProb!);
    const dirs = new Set([
      dirname(DESKLIB_ONNX_ASSET.fileName),
      dirname(MPU_ZH_ONNX_ASSET.fileName),
      dirname(MPU_EN_ONNX_ASSET.fileName),
      dirname(TAMARILLO_V3_ONNX_ASSET.fileName),
      dirname(VERITRACE_BILINGUAL_ONNX_ASSET.fileName),
    ]);
    expect(dirs.size).toBe(5);
  });
});
