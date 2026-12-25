@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo ====================================================================
echo   AgriSat Fusion - System Diagnostics
echo ====================================================================
echo Project Root: %CD%
echo.

echo [1/5] Runtime Versions
where python >nul 2>nul && (python --version) || (echo   Python: NOT FOUND)
if exist ".venv\Scripts\python.exe" (echo   Local .venv: FOUND ^& .venv\Scripts\python.exe --version) else (echo   Local .venv: NOT CREATED)
where node >nul 2>nul && (node --version) || (echo   Node.js: NOT FOUND)
where docker >nul 2>nul && (docker --version) || (echo   Docker: NOT FOUND)
echo.

echo [2/5] Docker Daemon ^& Compose Containers
docker info >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo   Docker daemon: RUNNING
    docker compose ps
) else (
    echo   Docker daemon: NOT RUNNING or not installed
)
echo.

echo [3/5] Listening Ports ^(3000, 5173, 8000^)
netstat -ano | findstr ":3000 :5173 :8000" | findstr "LISTENING"
if %ERRORLEVEL% NEQ 0 echo   No services listening on 3000, 5173, or 8000.
echo.

echo [4/5] Platform Status Summary
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" scripts\status.py --frontend-url http://127.0.0.1:3000 --backend-url http://127.0.0.1:8000
echo.

echo [5/5] Recent Backend Log ^(logs\backend.log^)
if exist "logs\backend.log" (
    powershell -NoProfile -Command "Get-Content 'logs\backend.log' -Tail 30"
) else (
    echo   logs\backend.log does not exist yet.
)
echo.
pause
