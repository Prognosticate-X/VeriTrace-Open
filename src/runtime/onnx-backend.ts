import { execFile } from 'node:child_process';
import { arch, cpus, platform } from 'node:os';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export type ExecutionProvider = 'cuda' | 'coreml' | 'dml' | 'wasm' | 'cpu';

export interface HardwareCapabilities {
  platform: NodeJS.Platform;
  arch: string;
  cpuModel: string;
  cpuCores: number;
  preferredProviders: ExecutionProvider[];
  recommendedProvider: ExecutionProvider;
  onnxRuntimePackage: 'onnxruntime-node' | 'onnxruntime-web' | null;
  cudaAvailable: boolean;
  coreMlAvailable: boolean;
  directMlAvailable: boolean;
}

let cachedCapabilities: HardwareCapabilities | null = null;

async function detectCuda(): Promise<boolean> {
  if (platform() === 'darwin') return false;
  try {
    const { stdout } = await execFileAsync(
      'nvidia-smi',
      ['--query-gpu=name', '--format=csv,noheader'],
      { timeout: 2000 },
    );
    return stdout.trim().length > 0;
  } catch {
    return false;
  }
}

async function detectInstalledOnnxPackage(): Promise<
  'onnxruntime-node' | 'onnxruntime-web' | null
> {
  for (const pkg of ['onnxruntime-node', 'onnxruntime-web'] as const) {
    try {
      await import(pkg);
      return pkg;
    } catch {
      // Optional runtime not installed
    }
  }
  return null;
}

/**
 * Probes local hardware accelerators (CUDA / CoreML / DirectML / WASM / CPU)
 * without requiring any native compilation at install time.
 */
export async function probeHardwareCapabilities(
  forceRefresh = false,
): Promise<HardwareCapabilities> {
  if (cachedCapabilities && !forceRefresh) {
    return cachedCapabilities;
  }

  const osPlatform = platform();
  const osArch = arch();
  const cpuList = cpus();
  const cpuModel = cpuList[0]?.model ?? 'unknown';
  const cpuCores = cpuList.length;

  const cudaAvailable = await detectCuda();
  const coreMlAvailable = osPlatform === 'darwin' && osArch === 'arm64';
  const directMlAvailable = osPlatform === 'win32';
  const onnxRuntimePackage = await detectInstalledOnnxPackage();

  const preferredProviders: ExecutionProvider[] = [];
  if (cudaAvailable) preferredProviders.push('cuda');
  if (coreMlAvailable) preferredProviders.push('coreml');
  if (directMlAvailable) preferredProviders.push('dml');
  if (onnxRuntimePackage === 'onnxruntime-web') {
    preferredProviders.push('wasm');
  }
  preferredProviders.push('cpu');

  cachedCapabilities = {
    platform: osPlatform,
    arch: osArch,
    cpuModel,
    cpuCores,
    preferredProviders,
    recommendedProvider: preferredProviders[0],
    onnxRuntimePackage,
    cudaAvailable,
    coreMlAvailable,
    directMlAvailable,
  };

  return cachedCapabilities;
}

/**
 * Attempts to dynamically load an installed ONNX Runtime package (zero-compile optional).
 */
export async function loadOnnxRuntime(): Promise<{
  packageName: 'onnxruntime-node' | 'onnxruntime-web';
  module: Record<string, unknown>;
} | null> {
  for (const pkg of ['onnxruntime-node', 'onnxruntime-web'] as const) {
    try {
      const mod = (await import(pkg)) as Record<string, unknown>;
      return { packageName: pkg, module: mod };
    } catch {
      // Try next package
    }
  }
  return null;
}
