@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Local Launcher (No Docker)

echo ====================================================================
echo   AgriSat Fusion - Starting Local Backend ^& Frontend
echo ====================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found. Run install.bat first.
    pause
    exit /b 1
)
if not exist "frontend\node_modules" (
    echo [ERROR] frontend\node_modules not found. Run install.bat first.
    pause
    exit /b 1
)

if not exist "logs" mkdir "logs"

REM Check ports before starting so we do not spawn duplicate/failing servers
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [ERROR] Port 8000 is already in use. Run stop_local.bat or stop the conflicting process.
    pause
    exit /b 1
)
netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [ERROR] Port 5173 is already in use. Run stop_local.bat or stop the conflicting process.
    pause
    exit /b 1
)

echo [STEP] Launching FastAPI backend on http://127.0.0.1:8000 ...
powershell -NoProfile -Command "$p = Start-Process -FilePath '%CD%\.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory '%CD%' -WindowStyle Minimized -PassThru; $p.Id | Set-Content '%CD%\logs\backend.pid'"

echo [STEP] Waiting for backend health check...
set /a ATTEMPTS=0
:WAIT_BACKEND
set /a ATTEMPTS+=1
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if %ERRORLEVEL% EQU 0 goto BACKEND_UP
if %ATTEMPTS% GEQ 30 (
    echo [ERROR] Backend failed to become healthy within 60 seconds.
    if exist "logs\backend.log" powershell -NoProfile -Command "Get-Content 'logs\backend.log' -Tail 30"
    call stop_local.bat
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto WAIT_BACKEND

:BACKEND_UP
echo [OK] Backend healthy!

echo [STEP] Launching React Vite frontend on http://localhost:5173 ...
powershell -NoProfile -Command "$env:NODE_OPTIONS='--use-system-ca'; $p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','npm run dev' -WorkingDirectory '%CD%\frontend' -WindowStyle Minimized -PassThru; $p.Id | Set-Content '%CD%\logs\frontend.pid'"

timeout /t 4 /nobreak >nul
".venv\Scripts\python.exe" scripts\status.py --backend-url "http://127.0.0.1:8000" --frontend-url "http://127.0.0.1:5173"

echo.
echo Opening http://localhost:5173 in your default browser...
start "" "http://localhost:5173"
echo To stop both servers cleanly without orphan processes, run stop_local.bat.
echo.
pause
