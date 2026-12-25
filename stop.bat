@echo off
setlocal
cd /d "%~dp0"
title AgriSat Fusion - Stop (Docker)

echo ====================================================================
echo   AgriSat Fusion - Stopping Docker Containers
echo ====================================================================
echo All datasets, caches, checkpoints, experiments, and database files
echo are stored on your host drive and will be PRESERVED.
echo.

where docker >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker is not installed. Use stop_local.bat if running without Docker.
    pause
    exit /b 1
)

docker compose down
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to stop containers cleanly. Check Docker Desktop status.
    pause
    exit /b 1
)

echo.
echo [OK] AgriSat Fusion containers stopped safely. Data preserved.
echo.
pause
