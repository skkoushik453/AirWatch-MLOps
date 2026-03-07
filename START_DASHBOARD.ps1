# Start Streamlit Dashboard - Air Quality ML Pipeline
# This script starts the Streamlit dashboard for monitoring the ML pipeline

Write-Host ""
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  🌍 Air Quality ML Pipeline - Streamlit Dashboard" -ForegroundColor Cyan  
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "📋 Prerequisites:" -ForegroundColor Yellow
Write-Host "  ✓ Data Producer running (python data_producer/producer.py)" -ForegroundColor Gray
Write-Host "  ✓ Stream Processor running (python stream_processor/processor.py)" -ForegroundColor Gray
Write-Host "  ✓ API Server running (python api/main.py)" -ForegroundColor Gray
Write-Host "  ✓ PostgreSQL database accessible" -ForegroundColor Gray
Write-Host ""

# Activate environment
Write-Host "🔧 Activating GPU environment..." -ForegroundColor Cyan
& .\gpu_env\Scripts\Activate.ps1

# Check if streamlit is installed
Write-Host "📦 Checking dependencies..." -ForegroundColor Cyan
try {
    python -c "import streamlit" 2>$null
    Write-Host "  ✓ Streamlit installed" -ForegroundColor Green
} catch {
    Write-Host "  ⚠️  Streamlit not found, installing..." -ForegroundColor Yellow
    pip install streamlit plotly
}

# Launch dashboard
Write-Host ""
Write-Host "🚀 Launching Streamlit dashboard..." -ForegroundColor Cyan
Write-Host "    Open http://localhost:8501 in your browser" -ForegroundColor Green
Write-Host ""

streamlit run streamlit_dashboard.py

Write-Host ""
Write-Host "Dashboard stopped." -ForegroundColor Cyan
