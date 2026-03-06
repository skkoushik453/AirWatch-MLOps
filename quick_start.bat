@echo off
REM Quick Start Script for ML Pipeline
REM Run this to verify setup and start components

setlocal enabledelayedexpansion

cls
echo.
echo ============================================================================
echo  ML PIPELINE - QUICK START
echo ============================================================================
echo.

REM Check Python
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if !errorlevel! neq 0 (
    echo ERROR: Python not found. Please install Python 3.11+
    exit /b 1
)
echo OK: Python found
echo.

REM Check Virtual Environment
echo [2/5] Activating virtual environment...
if not exist "gpu_env\Scripts\Activate.bat" (
    echo ERROR: gpu_env not found. Please set up the virtual environment first.
    exit /b 1
)
call gpu_env\Scripts\Activate.bat
echo OK: Environment activated
echo.

REM Run verification script
echo [3/5] Running verification script...
python verify_setup.py
echo.

REM Ask user what to run
echo ============================================================================
echo What would you like to do?
echo ============================================================================
echo.
echo 1 - Run Data Producer
echo 2 - Run Stream Processor
echo 3 - Train Model
echo 4 - Run Drift Detector
echo 5 - Start API Server
echo 6 - Start MLflow UI
echo 7 - Exit
echo.

set /p choice="Enter your choice (1-7): "

if "%choice%"=="1" (
    echo.
    echo Starting Data Producer...
    python data_producer/producer.py
) else if "%choice%"=="2" (
    echo.
    echo Starting Stream Processor...
    python stream_processor/processor.py
) else if "%choice%"=="3" (
    echo.
    echo Starting Model Training...
    python model_training/train.py
) else if "%choice%"=="4" (
    echo.
    echo Starting Drift Detector...
    python drift_detector/detector.py
) else if "%choice%"=="5" (
    echo.
    echo Starting FastAPI Server on http://localhost:8000...
    python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
) else if "%choice%"=="6" (
    echo.
    echo Starting MLflow UI on http://localhost:5000...
    mlflow ui --backend-store-uri ./mlruns
) else if "%choice%"=="7" (
    echo.
    echo Exiting...
) else (
    echo.
    echo Invalid choice. Exiting...
)

pause
