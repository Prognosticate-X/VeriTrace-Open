#!/usr/bin/env node
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { Command } from 'commander';
import {
  ACADEMIC_REFERENCES,
  COMMFOR_ONNX_ASSET,
  createDefaultVeriTraceEngine,
  D3_XCLIP_ONNX_ASSET,
  defaultSidecarClient,
  DESKLIB_ONNX_ASSET,
  MPU_EN_ONNX_ASSET,
  MPU_ZH_ONNX_ASSET,
  probeHardwareCapabilities,
  SIGLIP_AI_DETECTOR_ONNX_ASSET,
  TAMARILLO_V3_ONNX_ASSET,
  UNIVFD_CLIP_ONNX_ASSET,
  VERITRACE_BILINGUAL_ONNX_ASSET,
  type AssetDescriptor,
  type EvidenceReport,
  type L2PromptPreset,
} from './index.js';

const BUILTIN_ONNX_ASSETS: AssetDescriptor[] = [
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
import { inferMediaType, startVeriTraceServer } from './server/api.js';
import { startMcpServer } from './server/mcp.js';

function formatHumanReport(report: EvidenceReport): string {
  const verdictLabels: Record<EvidenceReport['overall_verdict'], string> = {
    verified_ai_signature: 'VERIFIED AI SIGNATURE (硬证据确凿)',
    cryptographically_verified: 'CRYPTOGRAPHICALLY VERIFIED (硬件级 C2PA 校验通过)',
    likely_ai: 'LIKELY AI (疑似 AI 生成)',
    likely_human: 'LIKELY HUMAN (倾向人类创作)',
    conflicting_evidence: 'CONFLICTING EVIDENCE (高可信检测层显著冲突，需人工复核)',
    uncertain: 'UNCERTAIN (证据不足 / 不确定区间)',
  };

  const lines: string[] = [
    '',
    '============================================================',
    ` VeriTrace Forensic Report  |  Task: ${report.task_id}`,
    '============================================================',
    ` Modality        : ${report.media_type}`,
    ` Overall Verdict : ${verdictLabels[report.overall_verdict]}`,
    ` Calibrated Score: ${(report.calibrated_score * 100).toFixed(1)}% (Confidence: ${report.confidence})`,
    ...(typeof report.synthetic_generation_score === 'number'
      ? [` Synthetic Score : ${(report.synthetic_generation_score * 100).toFixed(1)}% (Global AI Generation)`]
      : []),
    ...(typeof report.local_tampering_score === 'number'
      ? [` Local Tampering : ${(report.local_tampering_score * 100).toFixed(1)}% (Inpaint / Splice / Metadata Tamper)`]
      : []),
    ` Short-Circuited : ${report.short_circuited ? 'Yes (L0 hard evidence)' : 'No'}`,
    ` Total Latency   : ${report.total_latency_ms} ms`,
    '------------------------------------------------------------',
    ' Evidences:',
  ];

  for (const ev of report.evidences) {
    const scoreStr =
      ev.abstained || ev.raw_score === null
        ? 'ABSTAINED'
        : `${(ev.raw_score * 100).toFixed(1)}%`;
    lines.push(
      `  [${ev.layer}] ${ev.plugin_id} (${ev.evidence_type}) -> ${scoreStr} (${ev.latency_ms}ms)`,
    );
    lines.push(`       ${ev.summary}`);
    if (ev.references.length > 0) {
      const refs = ev.references
        .map((r) => `${r.id} (${r.venue}, ${r.year})`)
        .join('; ');
      lines.push(`       Refs: ${refs}`);
    }
  }

  if (report.caveats.length > 0) {
    lines.push('------------------------------------------------------------');
    lines.push(' Caveats:');
    for (const c of report.caveats) {
      lines.push(`  - ${c}`);
    }
  }
  lines.push('============================================================\n');
  return lines.join('\n');
}

const program = new Command();

program
  .name('veritrace')
  .description('VeriTrace Open — Zero-compile multimodal AI content forensics engine')
  .version('0.2.0');

program
  .command('analyze')
  .description('Analyze a local file (image/video/text) or inline text')
  .argument('[target]', 'File path or inline text')
  .option('-t, --text <content>', 'Analyze inline text directly')
  .option('--json', 'Output raw Evidence JSON Schema', false)
  .option('--force-l2', 'Force L2 deep reasoning via configured OpenAI-compatible API', false)
  .option('--offline', 'Disable L2 network calls (strictly offline L0+L1)', false)
  .option(
    '--preset <preset>',
    'L2 image forensic prompt preset (general | ecommerce_refund | document_tampering)',
    'general',
  )
  .action(async (target: string | undefined, opts: {
    text?: string;
    json?: boolean;
    forceL2?: boolean;
    offline?: boolean;
    preset?: string;
  }) => {
    const engine = createDefaultVeriTraceEngine();
    for (const asset of BUILTIN_ONNX_ASSETS) {
      engine.assetManager.registerAsset(asset);
    }
    const l2PromptPreset: L2PromptPreset =
      opts.preset === 'ecommerce_refund' || opts.preset === 'document_tampering'
        ? opts.preset
        : 'general';
    const pipelineOptions = {
      forceL2: Boolean(opts.forceL2),
      disableL2: Boolean(opts.offline),
      l2PromptPreset,
    };

    let report: EvidenceReport;
    if (opts.text) {
      report = await engine.orchestrator.analyze(
        { mediaType: 'text', text: opts.text },
        pipelineOptions,
      );
    } else if (target && existsSync(target)) {
      const buffer = await readFile(target);
      const mediaType = inferMediaType(target);
      report = await engine.orchestrator.analyze(
        {
          mediaType,
          filePath: target,
          fileName: target,
          buffer,
          text: mediaType === 'text' ? buffer.toString('utf8') : undefined,
        },
        pipelineOptions,
      );
    } else if (target) {
      report = await engine.orchestrator.analyze(
        { mediaType: 'text', text: target },
        pipelineOptions,
      );
    } else {
      console.error('Please provide a file path or --text "<content>".');
      process.exit(1);
    }

    if (opts.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(formatHumanReport(report));
    }
  });

program
  .command('serve')
  .description('Start built-in Web UI and REST API server')
  .option('-p, --port <number>', 'Port to listen on', '3456')
  .option('-H, --host <host>', 'Host to bind', '127.0.0.1')
  .action((opts: { port: string; host: string }) => {
    startVeriTraceServer({
      port: Number(opts.port),
      host: opts.host,
    });
  });

program
  .command('mcp')
  .description('Start VeriTrace MCP Server over stdio (JSON-RPC 2.0)')
  .action(() => {
    startMcpServer();
  });

program
  .command('plugins')
  .description('List registered forensic plugins')
  .action(() => {
    const engine = createDefaultVeriTraceEngine();
    console.table(
      engine.registry.list().map((p) => ({
        ID: p.id,
        Layer: p.layer,
        Modalities: p.supportedModalities.join(', '),
        Commercial: p.isCommercial ? 'Pro' : 'Open',
        Name: p.name,
      })),
    );
  });

program
  .command('hardware')
  .description('Probe local ONNX hardware acceleration backends (CUDA / CoreML / DirectML / CPU)')
  .action(async () => {
    const hw = await probeHardwareCapabilities(true);
    console.log(JSON.stringify(hw, null, 2));
  });

program
  .command('sidecar')
  .description('Check optional Python GPU Sidecar connection status (VERITRACE_SIDECAR_URL)')
  .action(async () => {
    const configured = defaultSidecarClient.isConfigured();
    if (!configured) {
      console.log(
        JSON.stringify(
          {
            configured: false,
            ok: false,
            hint: 'Set VERITRACE_SIDECAR_URL to connect an optional Python GPU Sidecar.',
          },
          null,
          2,
        ),
      );
      return;
    }
    const health = await defaultSidecarClient.healthCheck();
    console.log(JSON.stringify({ configured: true, ...health }, null, 2));
  });

program
  .command('pull')
  .description('List or download Apache-2.0/MIT ONNX model assets (defaults to China hf-mirror)')
  .argument('[assetId]', 'Optional asset ID to download; omit to list all assets')
  .option('--all', 'Download all registered ONNX assets with configured remote URLs', false)
  .action(async (assetId: string | undefined, opts: { all?: boolean }) => {
    const engine = createDefaultVeriTraceEngine();
    for (const asset of BUILTIN_ONNX_ASSETS) {
      engine.assetManager.registerAsset(asset);
    }
    const allAssets = engine.assetManager.listRegisteredAssets();

    if (!assetId && !opts.all) {
      console.table(
        allAssets.map((a) => ({
          ID: a.id,
          License: a.license,
          Downloaded: engine.assetManager.hasAsset(a.id) ? 'Yes' : 'No',
          Mirror: engine.assetManager.mirrorMode,
          Repo: a.huggingFaceRepo ?? '-',
        })),
      );
      return;
    }

    const targets = opts.all
      ? allAssets
      : allAssets.filter((a) => a.id === assetId);
    if (targets.length === 0) {
      console.error(`Unknown asset ID: ${assetId}`);
      process.exit(1);
    }

    for (const target of targets) {
      try {
        console.log(`Pulling ${target.id} (mirror: ${engine.assetManager.mirrorMode})...`);
        const savedPath = await engine.assetManager.ensureAsset(target);
        console.log(`  -> Ready: ${savedPath}`);
      } catch (err) {
        console.error(
          `  -> Skipped/Failed (${target.id}): ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
  });

program
  .command('refs')
  .description('Print verified academic papers & standards referenced by VeriTrace')
  .action(() => {
    for (const ref of Object.values(ACADEMIC_REFERENCES)) {
      console.log(
        `[${ref.id}] ${ref.authors} (${ref.year}). "${ref.title}". ${ref.venue}. ${ref.url}`,
      );
    }
  });

program.parseAsync(process.argv).catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
