import { readFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import { createDefaultVeriTraceEngine } from '../index.js';
import { inferMediaType } from './api.js';

interface JsonRpcRequest {
  jsonrpc: '2.0';
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: string | number | null;
  result?: unknown;
  error?: { code: number; message: string };
}

/**
 * Zero-dependency MCP Server over stdio (JSON-RPC 2.0).
 * Exposes VeriTrace forensic analysis directly to AI coding agents & MCP clients.
 */
export function startMcpServer(): void {
  const engine = createDefaultVeriTraceEngine();
  const rl = createInterface({ input: process.stdin, terminal: false });

  const writeResponse = (res: JsonRpcResponse) => {
    process.stdout.write(`${JSON.stringify(res)}\n`);
  };

  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;

    let req: JsonRpcRequest;
    try {
      req = JSON.parse(trimmed) as JsonRpcRequest;
    } catch {
      writeResponse({
        jsonrpc: '2.0',
        id: null,
        error: { code: -32700, message: 'Parse error' },
      });
      return;
    }

    const id = req.id ?? null;

    if (req.method === 'notifications/initialized') {
      return;
    }

    if (req.method === 'initialize') {
      writeResponse({
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'veritrace-open', version: '0.1.0' },
        },
      });
      return;
    }

    if (req.method === 'tools/list') {
      writeResponse({
        jsonrpc: '2.0',
        id,
        result: {
          tools: [
            {
              name: 'veritrace_analyze_text',
              description:
                'Run VeriTrace L0->L1->L2 forensic analysis on a text string and return an Evidence JSON report.',
              inputSchema: {
                type: 'object',
                properties: {
                  text: { type: 'string', description: 'Text content to analyze' },
                  disableL2: { type: 'boolean', description: 'Run strictly offline without L2 MLLM' },
                  forceL2: { type: 'boolean', description: 'Force L2 deep reasoning' },
                },
                required: ['text'],
              },
            },
            {
              name: 'veritrace_analyze_file',
              description:
                'Run VeriTrace L0->L1->L2 forensic analysis on a local image, video, or text file.',
              inputSchema: {
                type: 'object',
                properties: {
                  filePath: { type: 'string', description: 'Absolute or relative path to media file' },
                  disableL2: { type: 'boolean', description: 'Run strictly offline without L2 MLLM' },
                  forceL2: { type: 'boolean', description: 'Force L2 deep reasoning' },
                },
                required: ['filePath'],
              },
            },
            {
              name: 'veritrace_list_plugins',
              description: 'List all registered VeriTrace L0/L1/L2 forensic plugins.',
              inputSchema: { type: 'object', properties: {} },
            },
          ],
        },
      });
      return;
    }

    if (req.method === 'tools/call') {
      const params = req.params ?? {};
      const toolName = String(params.name ?? '');
      const args = (params.arguments ?? {}) as Record<string, unknown>;

      try {
        if (toolName === 'veritrace_list_plugins') {
          const plugins = engine.registry.list().map((p) => ({
            id: p.id,
            name: p.name,
            layer: p.layer,
            modalities: p.supportedModalities,
            isCommercial: Boolean(p.isCommercial),
          }));
          writeResponse({
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(plugins, null, 2) }],
            },
          });
          return;
        }

        if (toolName === 'veritrace_analyze_text') {
          const text = String(args.text ?? '');
          const report = await engine.orchestrator.analyze(
            { mediaType: 'text', text },
            {
              disableL2: Boolean(args.disableL2),
              forceL2: Boolean(args.forceL2),
            },
          );
          writeResponse({
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(report, null, 2) }],
            },
          });
          return;
        }

        if (toolName === 'veritrace_analyze_file') {
          const filePath = String(args.filePath ?? '');
          const buffer = await readFile(filePath);
          const mediaType = inferMediaType(filePath);
          const report = await engine.orchestrator.analyze(
            {
              mediaType,
              filePath,
              fileName: filePath,
              buffer,
              text: mediaType === 'text' ? buffer.toString('utf8') : undefined,
            },
            {
              disableL2: Boolean(args.disableL2),
              forceL2: Boolean(args.forceL2),
            },
          );
          writeResponse({
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(report, null, 2) }],
            },
          });
          return;
        }

        writeResponse({
          jsonrpc: '2.0',
          id,
          error: { code: -32601, message: `Unknown tool: ${toolName}` },
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        writeResponse({
          jsonrpc: '2.0',
          id,
          error: { code: -32000, message },
        });
      }
      return;
    }

    writeResponse({
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${req.method}` },
    });
  });
}
