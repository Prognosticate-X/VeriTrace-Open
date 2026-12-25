import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { ForensicPlugin, PluginRegistry } from './plugin.js';

export interface ExternalPluginModule {
  default?: ForensicPlugin | ForensicPlugin[] | (() => ForensicPlugin | ForensicPlugin[] | Promise<ForensicPlugin | ForensicPlugin[]>);
  createPlugins?: () => ForensicPlugin | ForensicPlugin[] | Promise<ForensicPlugin | ForensicPlugin[]>;
  plugins?: ForensicPlugin[];
}

function isForensicPlugin(obj: unknown): obj is ForensicPlugin {
  if (!obj || typeof obj !== 'object') return false;
  const p = obj as Partial<ForensicPlugin>;
  return (
    typeof p.id === 'string' &&
    typeof p.name === 'string' &&
    (p.layer === 'L0' || p.layer === 'L1' || p.layer === 'L2') &&
    Array.isArray(p.supportedModalities) &&
    typeof p.analyze === 'function' &&
    typeof p.ensureAssets === 'function'
  );
}

/**
 * Dynamically loads an external ESM plugin module (community or commercial Pro plugin)
 * without any compile-time coupling to VeriTrace-Open.
 */
export async function loadExternalPluginModule(
  moduleSpec: string,
  registry: PluginRegistry,
): Promise<ForensicPlugin[]> {
  const resolved = existsSync(moduleSpec)
    ? pathToFileURL(resolve(moduleSpec)).href
    : moduleSpec;

  const mod = (await import(resolved)) as ExternalPluginModule;
  const candidates: unknown[] = [];

  if (typeof mod.createPlugins === 'function') {
    const created = await mod.createPlugins();
    candidates.push(...(Array.isArray(created) ? created : [created]));
  } else if (Array.isArray(mod.plugins)) {
    candidates.push(...mod.plugins);
  } else if (typeof mod.default === 'function') {
    const created = await mod.default();
    candidates.push(...(Array.isArray(created) ? created : [created]));
  } else if (Array.isArray(mod.default)) {
    candidates.push(...mod.default);
  } else if (mod.default) {
    candidates.push(mod.default);
  }

  const loaded: ForensicPlugin[] = [];
  for (const c of candidates) {
    if (isForensicPlugin(c)) {
      registry.register(c);
      loaded.push(c);
    }
  }
  return loaded;
}

/**
 * Loads all comma-separated external plugin module paths from VERITRACE_PLUGIN_PATHS.
 */
export async function loadPluginsFromEnv(
  registry: PluginRegistry,
  envValue: string | undefined = process.env.VERITRACE_PLUGIN_PATHS,
): Promise<ForensicPlugin[]> {
  if (!envValue || !envValue.trim()) return [];
  const specs = envValue
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

  const loaded: ForensicPlugin[] = [];
  for (const spec of specs) {
    const items = await loadExternalPluginModule(spec, registry);
    loaded.push(...items);
  }
  return loaded;
}
