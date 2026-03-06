@echo off
REM Master Pipeline Runner for Windows
REM Starts all ML pipeline components in one terminal

cd /d "%~dp0"

REM Activate virtual environment
call gpu_env\Scripts\activate.bat

echo.
echo ================================================================================
echo.
echo    ^^!^^!  ML PIPELINE - RUNNING ALL COMPONENTS  ^^!^^!
echo.
echo ================================================================================
echo.
echo WARNING: This will start multiple processes. Press Ctrl+C to stop all.
echo.
pause

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found in activated environment
    pause
    exit /b 1
)

REM Run the master runner
python run_all.py full

pause
