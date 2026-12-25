const { app, BrowserWindow, ipcMain, dialog, shell } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const http = require('node:http');
const { spawn, spawnSync } = require('node:child_process');

const HOST = process.env.VERITRACE_HOST || '127.0.0.1';
const PORT = Number(process.env.VERITRACE_PORT || 3456);
const BASE_URL = ['http://', HOST, ':', PORT].join('');

const SIDECAR_HOST = process.env.VERITRACE_SIDECAR_HOST || '127.0.0.1';
const SIDECAR_PORT = Number(process.env.VERITRACE_SIDECAR_PORT || 8000);
const SIDECAR_URL = process.env.VERITRACE_SIDECAR_URL || ['http://', SIDECAR_HOST, ':', SIDECAR_PORT].join('');

const REPO_ROOT = path.resolve(__dirname, '..');
const WORKSPACE_ROOT = path.resolve(REPO_ROOT, '..');
const MODEL_ROOT = path.join(WORKSPACE_ROOT, 'VeriTrace-Model');
const SIDECAR_DIR = path.join(MODEL_ROOT, 'sidecar');
const VENV_PY = path.join(MODEL_ROOT, '.venv', 'Scripts', 'python.exe');

let mainWindow = null;
let backendChild = null;
let spawnedBackend = false;
let sidecarChild = null;
let spawnedSidecar = false;

function probeUrl(url) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForUrl(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await probeUrl(url)) return true;
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

function killProcessTree(child) {
  if (!child || child.killed || !child.pid) return;
  try {
    if (process.platform === 'win32') {
      spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
    } else {
      child.kill('SIGTERM');
    }
  } catch {}
}

async function startSidecarIfNeeded() {
  if (process.env.VERITRACE_NO_GPU === '1') return false;
  if (await probeUrl(SIDECAR_URL + '/health')) return true;
  if (!fs.existsSync(VENV_PY) || !fs.existsSync(path.join(SIDECAR_DIR, 'app.py'))) {
    return false;
  }

  const hfRoot = process.env.VERITRACE_HF_WORKSPACE || 'C:\\Users\\Admin\\.gemini\\tasks\\user1\\c_995109b1f9867b7b\\workspace';
  const sidecarEnv = {
    ...process.env,
    HF_HOME: process.env.HF_HOME || path.join(hfRoot, 'hf_cache'),
    HF_HUB_DISABLE_XET: process.env.HF_HUB_DISABLE_XET || '1',
    VERITRACE_TEXT_ZH_REPO: process.env.VERITRACE_TEXT_ZH_REPO || path.join(hfRoot, 'hf_local', 'mpu-zh'),
    VERITRACE_TEXT_EN_REPO: process.env.VERITRACE_TEXT_EN_REPO || path.join(hfRoot, 'hf_local', 'mpu-en'),
    VERITRACE_IMAGE_REPO: process.env.VERITRACE_IMAGE_REPO || path.join(hfRoot, 'hf_local', 'commfor'),
    VERITRACE_XCLIP_REPO: process.env.VERITRACE_XCLIP_REPO || path.join(hfRoot, 'hf_local', 'd3-xclip'),
    VERITRACE_GPT2_REPO: process.env.VERITRACE_GPT2_REPO || path.join(hfRoot, 'hf_local', 'gpt2'),
    VERITRACE_FAST_DETECT_LM: process.env.VERITRACE_FAST_DETECT_LM || path.join(hfRoot, 'hf_local', 'gpt2'),
  };

  sidecarChild = spawn(
    VENV_PY,
    ['-m', 'uvicorn', 'app:app', '--host', SIDECAR_HOST, '--port', String(SIDECAR_PORT)],
    {
      cwd: SIDECAR_DIR,
      env: sidecarEnv,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    }
  );
  spawnedSidecar = true;

  sidecarChild.stdout?.on('data', (d) => process.stdout.write('[GpuSidecar] ' + d.toString()));
  sidecarChild.stderr?.on('data', (d) => process.stderr.write('[GpuSidecar] ' + d.toString()));
  sidecarChild.on('exit', () => {
    sidecarChild = null;
  });

  const ready = await waitForUrl(SIDECAR_URL + '/health', 18000);
  return ready;
}

async function startBackendIfNeeded(sidecarReady) {
  if (await probeUrl(BASE_URL + '/api/health')) {
    return false;
  }

  const distCli = path.join(REPO_ROOT, 'dist', 'cli.js');
  const hasDist = fs.existsSync(distCli);
  const cmd = process.platform === 'win32' && !hasDist ? 'npx.cmd' : hasDist ? 'node' : 'npx';
  const args = hasDist
    ? [distCli, 'serve', '--host', HOST, '--port', String(PORT)]
    : ['tsx', path.join(REPO_ROOT, 'src', 'cli.ts'), 'serve', '--host', HOST, '--port', String(PORT)];

  const backendEnv = { ...process.env };
  if (sidecarReady) {
    backendEnv.VERITRACE_SIDECAR_URL = SIDECAR_URL;
  }

  backendChild = spawn(cmd, args, {
    cwd: REPO_ROOT,
    env: backendEnv,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  spawnedBackend = true;

  backendChild.stdout?.on('data', (d) => process.stdout.write('[OpenEngine] ' + d.toString()));
  backendChild.stderr?.on('data', (d) => process.stderr.write('[OpenEngine] ' + d.toString()));
  backendChild.on('exit', (code) => {
    backendChild = null;
    if (code && code !== 0 && !app.isQuitting) {
      console.error('[OpenEngine] exited with code', code);
    }
  });

  const ok = await waitForUrl(BASE_URL + '/api/health', 20000);
  if (!ok) {
    throw new Error('VeriTrace Open 本地引擎启动超时，请先在 VeriTrace-Open 目录执行 npm run build。');
  }
  return true;
}

function stopManagedChildren() {
  if (spawnedBackend && backendChild) {
    killProcessTree(backendChild);
    backendChild = null;
  }
  if (spawnedSidecar && sidecarChild) {
    killProcessTree(sidecarChild);
    sidecarChild = null;
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1380,
    height: 860,
    minWidth: 1080,
    minHeight: 680,
    frame: false,
    title: 'VeriTrace Open — 数字内容取证工作台',
    backgroundColor: '#f1f4f9',
    show: false,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
  });

  mainWindow.on('maximize', () => {
    mainWindow?.webContents.send('window:maximized-changed', true);
  });
  mainWindow.on('unmaximize', () => {
    mainWindow?.webContents.send('window:maximized-changed', false);
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https://') || url.startsWith('http://')) {
      shell.openExternal(url);
    }
    return { action: 'deny' };
  });

  mainWindow.loadURL(BASE_URL);
}

function registerIpc() {
  ipcMain.handle('window:minimize', () => mainWindow?.minimize());
  ipcMain.handle('window:toggleMaximize', () => {
    if (!mainWindow) return false;
    if (mainWindow.isMaximized()) {
      mainWindow.unmaximize();
      return false;
    }
    mainWindow.maximize();
    return true;
  });
  ipcMain.handle('window:close', () => mainWindow?.close());
  ipcMain.handle('window:isMaximized', () => Boolean(mainWindow?.isMaximized()));

  ipcMain.handle('app:getInfo', () => ({
    appName: 'VeriTrace Open',
    edition: 'open',
    backendUrl: BASE_URL,
    sidecarUrl: SIDECAR_URL,
    platform: process.platform,
    electronVersion: process.versions.electron,
    nodeVersion: process.versions.node,
  }));

  ipcMain.handle('dialog:saveFile', async (_event, { defaultName, content, filters }) => {
    if (!mainWindow) return { canceled: true };
    const result = await dialog.showSaveDialog(mainWindow, {
      title: '保存取证报告',
      defaultPath: defaultName || 'veritrace-open-report.md',
      filters: filters || [
        { name: 'Markdown 文档', extensions: ['md'] },
        { name: 'JSON 数据', extensions: ['json'] },
        { name: '所有文件', extensions: ['*'] },
      ],
    });
    if (result.canceled || !result.filePath) return { canceled: true };
    fs.writeFileSync(result.filePath, content, 'utf-8');
    return { canceled: false, filePath: result.filePath };
  });

  ipcMain.handle('dialog:exportPdf', async (_event, { defaultName }) => {
    if (!mainWindow) return { canceled: true };
    const result = await dialog.showSaveDialog(mainWindow, {
      title: '导出 PDF 取证报告',
      defaultPath: defaultName || 'veritrace-open-report.pdf',
      filters: [{ name: 'PDF 文档', extensions: ['pdf'] }],
    });
    if (result.canceled || !result.filePath) return { canceled: true };
    const pdfBuffer = await mainWindow.webContents.printToPDF({
      printBackground: true,
      pageSize: 'A4',
      margins: { top: 0.4, bottom: 0.4, left: 0.4, right: 0.4 },
    });
    fs.writeFileSync(result.filePath, pdfBuffer);
    return { canceled: false, filePath: result.filePath };
  });

  ipcMain.handle('shell:openExternal', async (_event, url) => {
    if (typeof url === 'string' && (url.startsWith('https://') || url.startsWith('http://'))) {
      await shell.openExternal(url);
    }
  });
}

app.whenReady().then(async () => {
  registerIpc();
  try {
    const sidecarReady = await startSidecarIfNeeded();
    await startBackendIfNeeded(sidecarReady);
    createWindow();
  } catch (err) {
    stopManagedChildren();
    dialog.showErrorBox('VeriTrace Open 启动失败', err.message || String(err));
    app.quit();
  }
});

app.on('before-quit', () => {
  app.isQuitting = true;
  stopManagedChildren();
});

app.on('window-all-closed', () => {
  stopManagedChildren();
  if (process.platform !== 'darwin') app.quit();
});
