# Start both FastAPI backend (:8000) and React Vite frontend (:5173) for AgriSat Fusion Platform.
Write-Host "Starting AgriSat Fusion Intelligence Platform..." -ForegroundColor Green

$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root'; uvicorn backend.app.main:app --reload --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm run dev"

Write-Host "Backend API:  http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "Frontend UI:  http://localhost:5173" -ForegroundColor Cyan
