@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Update & Rebuild (Docker)

echo ====================================================================
echo   AgriSat Fusion - Rebuild & Update Containers (Data Preserved)
echo ====================================================================
echo Rebuilding images from current source files while keeping all
echo datasets, caches, checkpoints, experiments, and platform.db intact.
echo.

docker info >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker Desktop is not running. Start Docker Desktop first.
    pause
    exit /b 1
)

docker compose up -d --build
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Update failed. Review the error messages above.
    pause
    exit /b 1
)

set "BACKEND_PORT=8000"
set "FRONTEND_PORT=3000"
if exist ".env" (
    for /f "usebackq tokens=1,2 delims==" %%A in (".env") do (
        if "%%A"=="BACKEND_PORT" set "BACKEND_PORT=%%B"
        if "%%A"=="FRONTEND_PORT" set "FRONTEND_PORT=%%B"
    )
)

echo.
echo [OK] Updated and restarted.
echo   Frontend UI: http://localhost:%FRONTEND_PORT%
echo   Backend API: http://localhost:%BACKEND_PORT%/docs
echo.
pause
