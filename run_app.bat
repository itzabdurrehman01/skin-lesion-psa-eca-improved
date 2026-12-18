@echo off
setlocal
title SkinLesion Lab
rem Starts the SkinLesion Lab app. Double-click this file; the app opens in your browser.
rem Extra arguments are passed to Streamlit, e.g.  run_app.bat --server.port 8600

cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup, then run this file again.
    pause
    exit /b 1
)

python -c "import streamlit, torch, torchvision, plotly, pandas, scipy, PIL, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo Installing the libraries the app needs. This happens only once and can take a few minutes...
    python -m pip install streamlit plotly pandas scipy pillow matplotlib
    python -c "import torch, torchvision" >nul 2>nul || python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    python -c "import streamlit, torch, torchvision, plotly, pandas, scipy, PIL, matplotlib" >nul 2>nul
    if errorlevel 1 (
        echo.
        echo The libraries could not be installed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

if not exist "data\dermamnist_64.npz" (
    echo Note: the DermaMNIST images are missing from "%cd%\data". The lab pages explain how to download them.
    echo.
)
if not exist "results_lab\cnn\model.pt" (
    echo Note: the lab models are not trained yet. Run  python scripts\train_lab.py  or train one on the "Train a model" page.
    echo.
)

echo Starting SkinLesion Lab. Your browser will open it in a few seconds.
echo Keep this window open while you use the app. Close it, or press Ctrl+C, to stop the app.
echo.
python -m streamlit run app\app.py --browser.gatherUsageStats false %*

if errorlevel 1 pause
endlocal
