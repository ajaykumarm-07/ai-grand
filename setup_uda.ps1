# UDA System Setup PowerShell Script
Write-Host "🌊 UDA System Setup" -ForegroundColor Cyan
Write-Host "==================" -ForegroundColor Cyan

# Check if Python is installed
try {
    $pythonVersion = python --version
    Write-Host "✅ Python found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Python not found. Please install Python 3.11+ from https://www.python.org/downloads/" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "1. Creating virtual environment..." -ForegroundColor Yellow
python -m venv uda_env

Write-Host ""
Write-Host "2. Activating virtual environment..." -ForegroundColor Yellow
& ".\uda_env\Scripts\Activate.ps1"

Write-Host ""
Write-Host "3. Installing backend dependencies..." -ForegroundColor Yellow
Set-Location backend
pip install -r requirements.txt

Write-Host ""
Write-Host "4. Installing additional dependencies..." -ForegroundColor Yellow
pip install requests aiosqlite

Write-Host ""
Write-Host "5. Setting up environment configuration..." -ForegroundColor Yellow
Set-Location ..
Copy-Item .env.example .env

# Update .env for local development
$envContent = @"
# UDA Local Development Configuration
ENV=development
DATABASE_URL=sqlite+aiosqlite:///uda.db
REDIS_URL=
APP_KEY_PEPPER=local_development_pepper_key_change_in_production
API_KEY_HEADER_NAME=X-API-Key
SMTP_HOST=
SMTP_PORT=587
SMTP_USER=
SMTP_PASS=
FROM_EMAIL=alerts@localhost
SMTP_USE_TLS=true
WEBHOOK_TIMEOUT=10.0
SUPPRESSION_WINDOW=300
MAX_PER_WINDOW=5
FUSION_WINDOW_SECONDS=30
MIN_SENSORS_FOR_FUSION=2
THREAT_SCORE_THRESHOLD=0.6
MAX_INFERENCE_LATENCY_MS=100
WORKER_POOL_SIZE=4
DEFAULT_LAT=40.7128
DEFAULT_LON=-74.0060
MAP_ZOOM_LEVEL=10
"@

$envContent | Out-File -FilePath ".env" -Encoding UTF8

Write-Host ""
Write-Host "🚀 Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Run: .\start_uda_local.bat" -ForegroundColor White
Write-Host "2. Or manually:" -ForegroundColor White
Write-Host "   - Backend: cd backend && python -m uvicorn app.main:app --reload --port 8000" -ForegroundColor Gray
Write-Host "   - Dashboard: cd streamlit && streamlit run dashboard.py" -ForegroundColor Gray
Write-Host ""
Write-Host "Access points:" -ForegroundColor Cyan
Write-Host "- API: http://localhost:8000" -ForegroundColor White
Write-Host "- Docs: http://localhost:8000/docs" -ForegroundColor White
Write-Host "- Dashboard: http://localhost:8501" -ForegroundColor White

Read-Host "Press Enter to continue"