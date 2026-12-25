@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Stop Local Servers

echo ====================================================================
echo   AgriSat Fusion - Stopping Local Backend ^& Frontend
echo ====================================================================

if exist "logs\backend.pid" (
    set /p BPID=<"logs\backend.pid"
    if defined BPID (
        echo Stopping backend PID !BPID!...
        taskkill /PID !BPID! /T /F >nul 2>nul
    )
    del /Q "logs\backend.pid" >nul 2>nul
)

if exist "logs\frontend.pid" (
    set /p FPID=<"logs\frontend.pid"
    if defined FPID (
        echo Stopping frontend PID !FPID!...
        taskkill /PID !FPID! /T /F >nul 2>nul
    )
    del /Q "logs\frontend.pid" >nul 2>nul
)

REM Safety check: report if ports 8000 or 5173 are still held by another process
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 echo [WARN] Port 8000 is still listening (possibly started outside run_local.bat).
netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 echo [WARN] Port 5173 is still listening (possibly started outside run_local.bat).

echo [OK] Local stop complete. All data, checkpoints, and DB files preserved.
echo.
pause
