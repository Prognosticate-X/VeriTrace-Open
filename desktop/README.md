# VeriTrace Open Desktop (Tauri v2)

Multi-platform native desktop shell (`Windows` `.msi`/`.exe`, `macOS` `.dmg`, `Linux` `.AppImage`/`.deb`, plus optional iOS/Android) wrapping the **VeriTrace Open** local forensics engine.

## Architecture

- **Frontend (`../public/index.html`)**: Synced into `./dist/index.html` via `npm run sync-ui`. Automatically detects `window.__TAURI_INTERNALS__` and connects to the local engine on `http://127.0.0.1:3456`.
- **Rust Host (`src-tauri/`)**:
  - Auto-spawns `node ../dist/cli.js serve --host 127.0.0.1 --port 3456` if not already running, and terminates it cleanly on exit.
  - Exposes IPC commands: `get_backend_url`, `read_local_file_base64`, `save_text_file`.

## Prerequisites (Windows)

```powershell
# 1. Install Rust toolchain
winget install --id Rustlang.Rustup -e

# 2. Install Visual Studio Build Tools (C++ Desktop workload)
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

WebView2 is pre-installed on modern Windows 10/11. Restart your terminal after installing Rust and Build Tools.

## Build & Run

```powershell
# 1. Build the parent TypeScript engine first
cd ..
npm run build

# 2. Install Tauri CLI and run dev mode
cd desktop
npm install
npm run tauri:dev

# 3. Package native installers (.msi / .exe / .dmg / .AppImage / .deb)
npm run tauri:build
```

> Next milestone: bundle the Node engine via Tauri `externalBin` sidecar (or migrate inference directly to Rust `ort`) and add app icons under `src-tauri/icons/`.
