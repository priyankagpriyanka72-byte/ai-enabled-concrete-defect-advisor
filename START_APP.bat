@echo off
cd /d "%~dp0"
title AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP
echo ========================================================================
echo   AI ENABLED CONCRETE DEFECT DETECTION AND REPAIR ADVISOR APP
echo ========================================================================
if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment .venv ...
    call ".venv\Scripts\activate.bat"
)
set PYTHONUNBUFFERED=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
echo Starting Flask/Waitress server on http://127.0.0.1:5000 ...
python -u app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with an error. Check the output above.
    pause
)
