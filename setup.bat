@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Docker Setup

echo ====================================================================
echo   AgriSat Fusion - First-Time Docker Setup
echo ====================================================================
echo Project Directory: %CD%
echo.

REM 1. Verify Docker CLI is installed
where docker >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker is not installed or not in PATH.
    echo.
    echo Corrective action:
    echo   1. Download and install Docker Desktop for Windows:
    echo      https://www.docker.com/products/docker-desktop/
    echo   2. Restart your computer if prompted, open Docker Desktop,
    echo      and run setup.bat again.
    echo   OR use native local installation without Docker: run install.bat
    echo.
    pause
    exit /b 1
)

REM 2. Verify Docker Compose v2 plugin
docker compose version >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] 'docker compose' plugin is unavailable.
    echo Update Docker Desktop to the latest version and try again.
    echo.
    pause
    exit /b 1
)

REM 3. Verify Docker Desktop engine is running
docker info >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker Desktop is installed, but the Docker engine is NOT running.
    echo.
    echo Corrective action:
    echo   1. Launch "Docker Desktop" from the Start Menu.
    echo   2. Wait until the bottom-left indicator says "Engine running".
    echo   3. Double-click setup.bat again.
    echo.
    pause
    exit /b 1
)

REM 4. Check free disk space (recommend >= 10 GB for images + optional dataset)
for /f "usebackq" %%F in (`powershell -NoProfile -Command "[math]::Round((Get-PSDrive -Name '%CD:~0,1%').Free / 1GB, 1)"`) do set "FREE_GB=%%F"
echo [INFO] Free disk space on drive %CD:~0,1%: %FREE_GB% GB (recommended: at least 10 GB)
echo.

REM 5. Ensure .env exists from template
if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [OK] Created .env from .env.example
    ) else (
        echo [ERROR] .env.example is missing. Verify you extracted the complete ZIP.
        pause
        exit /b 1
    )
) else (
    echo [OK] Existing .env preserved
)

REM Load ports from .env
set "BACKEND_PORT=8000"
set "FRONTEND_PORT=3000"
for /f "usebackq tokens=1,2 delims==" %%A in (".env") do (
    if "%%A"=="BACKEND_PORT" set "BACKEND_PORT=%%B"
    if "%%A"=="FRONTEND_PORT" set "FRONTEND_PORT=%%B"
)

REM 6. Warn if required ports are already in use
netstat -ano | findstr ":%BACKEND_PORT% " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [WARN] Port %BACKEND_PORT% is currently in use. Stop other backend processes or edit BACKEND_PORT in .env before running run.bat.
)
netstat -ano | findstr ":%FRONTEND_PORT% " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [WARN] Port %FRONTEND_PORT% is currently in use. Stop other frontend processes or edit FRONTEND_PORT in .env before running run.bat.
)

REM 7. Ensure persistent host directories exist
for %%D in (data\raw data\splits data\processed data\runtime features\arrays checkpoints experiments results logs) do (
    if not exist "%%D" mkdir "%%D"
)
echo [OK] Persistent directories verified.
echo.

REM 8. Build Docker images (CPU-first default, dataset excluded from images)
echo [STEP] Building AgriSat Fusion Docker images (this takes 3-8 minutes on first run)...
docker compose build
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Docker image build failed.
    echo Check the error output above. Common causes:
    echo   - No internet connection to pull base images / PyTorch wheels
    echo   - Corporate firewall or antivirus intercepting HTTPS
    echo   - Insufficient disk space inside Docker Desktop
    echo.
    pause
    exit /b 1
)

echo.
echo ====================================================================
echo   [SUCCESS] AgriSat Fusion Docker setup completed!
echo ====================================================================
echo   Next step: Double-click  run.bat  to start the platform.
echo   App URL:   http://localhost:%FRONTEND_PORT%
echo   API Docs:  http://localhost:%BACKEND_PORT%/docs
echo.
echo   Note on dataset: If you do not yet have CropHarvest data under
echo   data\raw\ and data\processed\, the app will still start and guide
echo   you through downloading or copying the real dataset.
echo ====================================================================
echo.
pause
