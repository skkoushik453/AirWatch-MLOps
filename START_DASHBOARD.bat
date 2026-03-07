@echo off
REM Start Streamlit Dashboard - Air Quality ML Pipeline
REM Make sure to activate the environment and install dependencies first:
REM   & .\gpu_env\Scripts\Activate.ps1
REM   pip install -r requirements.txt

echo.
echo ===================================================
echo   🌍 Air Quality ML Pipeline - Streamlit Dashboard
echo ===================================================
echo.
echo Starting dashboard...
echo Dashboard will open at: http://localhost:8501
echo.
echo Make sure all services are running:
echo   ✓ Data Producer (python data_producer/producer.py)
echo   ✓ Stream Processor (python stream_processor/processor.py)
echo   ✓ API Server (python api/main.py)
echo   ✓ PostgreSQL database
echo.
echo Activating environment and launching Streamlit...
echo.

REM Activate environment
call .\gpu_env\Scripts\activate.bat

REM Run Streamlit dashboard
streamlit run streamlit_dashboard.py

pause
