@echo off
REM Simple Pipeline Starter - Run all components in sequence with visible output

setlocal enabledelayedexpansion

cd /d "%~dp0"

REM Activate virtual environment
call gpu_env\Scripts\activate.bat

echo.
echo ================================================================================
echo    ML PIPELINE - STARTING ALL COMPONENTS
echo ================================================================================
echo.
echo This script will start:
echo   1. Data Producer (fetches from API, pushes to Redis)
echo   2. Stream Processor (consumes Redis, stores in PostgreSQL)
echo   3. API Server (serves predictions on :8000)
echo.
echo Each component runs in a new window. Close them to stop.
echo.
pause

echo.
echo [1/3] Starting Data Producer...
start "Data Producer" cmd /k "cd /d %~dp0 && call gpu_env\Scripts\activate.bat && python data_producer/producer.py"
timeout /t 3 /nobreak

echo [2/3] Starting Stream Processor...
start "Stream Processor" cmd /k "cd /d %~dp0 && call gpu_env\Scripts\activate.bat && python stream_processor/processor.py"
timeout /t 3 /nobreak

echo [3/3] Starting API Server...
start "API Server" cmd /k "cd /d %~dp0 && call gpu_env\Scripts\activate.bat && python api/main.py"
timeout /t 3 /nobreak

echo.
echo ================================================================================
echo    ALL COMPONENTS STARTED!
echo ================================================================================
echo.
echo Endpoints:
echo   - API Server: http://localhost:8000
echo   - API Docs:   http://localhost:8000/docs
echo.
echo Components running in separate windows. Close individual windows to stop them.
echo.
pause
