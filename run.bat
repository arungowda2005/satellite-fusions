@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title AgriSat Fusion - Start (Docker)

echo ====================================================================
echo   AgriSat Fusion - Starting Docker Platform
echo ====================================================================

where docker >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker is not installed. Run install.bat for non-Docker local setup.
    pause
    exit /b 1
)

docker info >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker Desktop is not running. Start Docker Desktop, wait for "Engine running", then re-run run.bat.
    pause
    exit /b 1
)

if not exist ".env" if exist ".env.example" copy /Y ".env.example" ".env" >nul

set "BACKEND_PORT=8000"
set "FRONTEND_PORT=3000"
for /f "usebackq tokens=1,2 delims==" %%A in (".env") do (
    if "%%A"=="BACKEND_PORT" set "BACKEND_PORT=%%B"
    if "%%A"=="FRONTEND_PORT" set "FRONTEND_PORT=%%B"
)

for %%D in (data\raw data\splits data\processed data\runtime features\arrays checkpoints experiments results logs) do (
    if not exist "%%D" mkdir "%%D"
)

echo [STEP] Starting backend and frontend containers...
docker compose up -d
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Failed to start containers. Run 'docker compose logs' to inspect.
    pause
    exit /b 1
)

echo [STEP] Waiting for backend health check at http://127.0.0.1:%BACKEND_PORT%/api/health ...
set /a ATTEMPTS=0
:WAIT_LOOP
set /a ATTEMPTS+=1
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%BACKEND_PORT%/api/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if %ERRORLEVEL% EQU 0 goto HEALTHY
if %ATTEMPTS% GEQ 35 (
    echo.
    echo [ERROR] Backend did not become healthy within ~70 seconds.
    echo Recent backend logs:
    docker compose logs --tail=40 backend
    echo.
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto WAIT_LOOP

:HEALTHY
echo [OK] Backend is healthy!
echo.
if exist "scripts\status.py" (
    where python >nul 2>nul && (
        python scripts\status.py --backend-url "http://127.0.0.1:%BACKEND_PORT%" --frontend-url "http://127.0.0.1:%FRONTEND_PORT%"
    ) || (
        echo   Frontend UI: http://localhost:%FRONTEND_PORT%
        echo   Backend API: http://localhost:%BACKEND_PORT%/docs
    )
) else (
    echo   Frontend UI: http://localhost:%FRONTEND_PORT%
    echo   Backend API: http://localhost:%BACKEND_PORT%/docs
)
echo.
echo Opening http://localhost:%FRONTEND_PORT% in your default browser...
start "" "http://localhost:%FRONTEND_PORT%"
echo To stop safely later, double-click stop.bat.
echo.
pause
