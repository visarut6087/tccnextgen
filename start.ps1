$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".nenv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "ไม่พบ .nenv\Scripts\python.exe กรุณาตรวจสอบ environment"
}

Write-Host "Starting DramaRAG Agentic Studio on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Write-Host "ENV : $(Join-Path $ProjectRoot '.nenv\.env')" -ForegroundColor DarkGray
Write-Host "DB  : $(Join-Path $ProjectRoot 'backend\data\studio_app.sqlite')" -ForegroundColor DarkGray
Write-Host "IN  : $(Join-Path $ProjectRoot 'input')" -ForegroundColor DarkGray
Write-Host "OUT : $(Join-Path $ProjectRoot 'output')" -ForegroundColor DarkGray

& $Python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
