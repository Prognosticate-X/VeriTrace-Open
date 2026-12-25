#!/usr/bin/env node
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { Command } from 'commander';
import {
  ACADEMIC_REFERENCES,
  createDefaultVeriTraceEngine,
  probeHardwareCapabilities,
  type EvidenceReport,
  type L2PromptPreset,
} from './index.js';
import { inferMediaType, startVeriTraceServer } from './server/api.js';
import { startMcpServer } from './server/mcp.js';

function formatHumanReport(report: EvidenceReport): string {
  const verdictLabels: Record<EvidenceReport['overall_verdict'], string> = {
    verified_ai_signature: 'VERIFIED AI SIGNATURE (硬证据确凿)',
    likely_ai: 'LIKELY AI (疑似 AI 生成)',
    likely_human: 'LIKELY HUMAN (倾向人类创作)',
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
  .version('0.1.0');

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
