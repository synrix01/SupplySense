@echo off
setlocal EnableExtensions
title SupplySense - Logistics Cost ^& Delivery Intelligence

REM Always run from the folder containing this batch file
cd /d "%~dp0"

echo ============================================================
echo   SupplySense - Logistics Cost ^& Delivery Intelligence
echo ============================================================
echo.

REM 1. Locate Python (prefer local venv if present)
set "PYTHON_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=python"
    ) else (
        where py >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_CMD=py"
        )
    )
)

if not defined PYTHON_CMD (
    echo [ERROR] Python was not found on your system PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo and check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [1/3] Using Python: %PYTHON_CMD%

REM 2. Verify required dependencies are installed
"%PYTHON_CMD%" -c "import streamlit, plotly, sklearn, pandas, numpy, joblib, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing missing packages from requirements.txt...
    "%PYTHON_CMD%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install dependencies. Check your internet connection and try again.
        pause
        exit /b 1
    )
) else (
    echo [2/3] All required packages are already installed.
)

REM 3. Ensure trained models exist before launching the dashboard
if not exist "models\cost_model.pkl" goto :train_models
if not exist "models\delivery_model.pkl" goto :train_models
if not exist "models\metadata.json" goto :train_models
if not exist "models\evaluation_artifacts.pkl" goto :train_models
if not exist "models\zip_lookup.pkl" goto :train_models
goto :launch_app

:train_models
echo [3/3] Trained models not found. Running training pipeline...
set "HAS_REAL=1"
if not exist "data\raw\olist_orders_dataset.csv" set "HAS_REAL=0"
if not exist "data\raw\olist_order_items_dataset.csv" set "HAS_REAL=0"
if not exist "data\raw\olist_products_dataset.csv" set "HAS_REAL=0"
if not exist "data\raw\olist_sellers_dataset.csv" set "HAS_REAL=0"
if not exist "data\raw\olist_customers_dataset.csv" set "HAS_REAL=0"
if not exist "data\raw\olist_geolocation_dataset.csv" set "HAS_REAL=0"
if "%HAS_REAL%"=="1" (
    echo       Detected real Olist CSV files in data\raw\
    "%PYTHON_CMD%" src\train_models.py
) else (
    echo       Real Olist CSVs not found in data\raw\. Using DEMO / SYNTHETIC dev dataset.
    "%PYTHON_CMD%" src\train_models.py --generate-demo
)
if errorlevel 1 (
    echo.
    echo [ERROR] Model training failed. See the error output above.
    pause
    exit /b 1
)
goto :launch_app

:launch_app
echo [3/3] Launching SupplySense Streamlit dashboard...
echo.
echo   Your browser will open automatically at http://localhost:8501
echo   Keep this window open while using the app. Press Ctrl+C to stop.
echo.
"%PYTHON_CMD%" -m streamlit run app.py --server.headless false
if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit exited with an error.
    pause
    exit /b 1
)

endlocal
