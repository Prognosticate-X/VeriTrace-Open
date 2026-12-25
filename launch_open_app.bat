@echo off
setlocal
chcp 65001 >nul

set "OPEN_DIR=%~dp0"
if "%OPEN_DIR:~-1%"=="\" set "OPEN_DIR=%OPEN_DIR:~0,-1%"
for %%I in ("%OPEN_DIR%\..") do set "ROOT=%%~fI"

set "VENV_SCRIPTS=%ROOT%\VeriTrace-Model\.venv\Scripts"
if exist "%VENV_SCRIPTS%" set "PATH=%VENV_SCRIPTS%;%PATH%"

set "ELECTRON_DIR=%OPEN_DIR%\electron"
set "ELECTRON_EXE=%ELECTRON_DIR%\node_modules\electron\dist\electron.exe"

cd /d "%OPEN_DIR%" || (
  echo [Error] Cannot enter "%OPEN_DIR%"
  pause
  exit /b 1
)

if not exist "%OPEN_DIR%\dist\cli.js" (
  echo [VeriTrace Open] Building TypeScript engine...
  call npm run build
  if errorlevel 1 (
    echo [Error] Build failed.
    pause
    exit /b 1
  )
)

if not exist "%ELECTRON_EXE%" (
  echo [Error] Electron binary not found: "%ELECTRON_EXE%"
  echo Please run npm install inside "%ELECTRON_DIR%" first.
  pause
  exit /b 1
)

echo [VeriTrace Open] Launching desktop application (auto-starting RTX GPU Sidecar + Open Engine)...
start "" /D "%ELECTRON_DIR%" "%ELECTRON_EXE%" "."
endlocal
exit /b 0

