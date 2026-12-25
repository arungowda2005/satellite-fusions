@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Local Install (No Docker)

echo ====================================================================
echo   AgriSat Fusion - Native Windows Setup (No Docker Required)
echo ====================================================================
echo Supported versions:
echo   - Python:  3.10 to 3.13  (recommended: 3.11 or 3.12)
echo   - Node.js: 18 LTS or newer (recommended: 20 or 22 LTS)
echo.

REM 1. Check Python
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Install Python 3.11 or 3.12 from https://www.python.org/downloads/
    echo IMPORTANT: Check "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
for /f "tokens=*" %%V in ('python --version 2^>^&1') do echo [OK] %%V
python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] Python version is outside tested range 3.10 - 3.13. Proceeding anyway...
)

REM 2. Check Node.js & npm
where node >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Node.js is not installed or not in PATH.
    echo Install Node.js 20 or 22 LTS from https://nodejs.org/
    pause
    exit /b 1
)
for /f "tokens=*" %%V in ('node --version 2^>^&1') do echo [OK] Node.js %%V
where npm >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] npm is not available in PATH. Reinstall Node.js LTS.
    pause
    exit /b 1
)

REM 3. Create required directories
for %%D in (data\raw data\splits data\processed data\runtime features\arrays checkpoints experiments results logs) do (
    if not exist "%%D" mkdir "%%D"
)
echo [OK] Verified project directories.

REM 4. Create .env from .env.example if missing
if not exist ".env" if exist ".env.example" (
    copy /Y ".env.example" ".env" >nul
    echo [OK] Created .env from .env.example
)

REM 5. Create Python virtual environment (.venv)
if not exist ".venv\Scripts\python.exe" (
    echo [STEP] Creating Python virtual environment in .venv ...
    python -m venv .venv
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [OK] Reusing existing .venv
)

REM 6. Install backend Python dependencies
echo [STEP] Upgrading pip and installing Python dependencies (may take several minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python dependency installation failed.
    echo If behind a corporate/antivirus HTTPS proxy, try installing CPU PyTorch manually or check internet access.
    pause
    exit /b 1
)
echo [OK] Python dependencies installed.

REM 7. Install frontend Node dependencies (with --use-system-ca for Windows corporate/antivirus TLS)
echo [STEP] Installing frontend dependencies in frontend\ ...
pushd frontend
set "NODE_OPTIONS=--use-system-ca"
if exist "package-lock.json" (
    call npm ci
    if %ERRORLEVEL% NEQ 0 (
        echo [WARN] npm ci failed; retrying with npm install...
        call npm install
    )
) else (
    call npm install
)
set "NPM_ERR=%ERRORLEVEL%"
popd
if %NPM_ERR% NEQ 0 (
    echo [ERROR] Frontend npm install failed. Check internet/TLS error above.
    pause
    exit /b 1
)
echo [OK] Frontend dependencies installed.

REM 8. Initialize SQLite database schema and validate dataset directories
echo [STEP] Initializing SQLite database and seeding metadata...
".venv\Scripts\python.exe" -c "from backend.app.database.db import init_db; from backend.app.services.dataset_service import seed_dataset_records; from backend.app.services.model_service import seed_models_registry; init_db(); seed_dataset_records(); seed_models_registry(); print('[OK] Database ready.')"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Database initialization failed.
    pause
    exit /b 1
)

echo.
".venv\Scripts\python.exe" scripts\setup_dataset.py status
echo.
echo ====================================================================
echo   [SUCCESS] Native local installation completed!
echo ====================================================================
echo   Next step: Double-click  run_local.bat  to start both servers.
echo   Frontend:  http://localhost:5173
echo   API Docs:  http://localhost:8000/docs
echo ====================================================================
echo.
pause
