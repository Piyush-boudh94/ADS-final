@echo off
REM ============================================================
REM START_DEMO.bat - opens the Flight Delay Checker in your browser
REM Double-click this file. Keep this black window open while you use the app.
REM To stop the app: close this window.
REM The very first time on a new computer it runs SETUP.bat first (5-10 minutes, needs internet).
REM ============================================================
cd /d "%~dp0"

if not exist "venv\setup_done.txt" (
    echo First time on this computer: setting up the project first - this takes 5-10 minutes ...
    echo.
    call SETUP.bat --no-pause
    if errorlevel 1 goto failed
)

echo Starting the Flight Delay Checker ...
echo Your browser will open in a few seconds at http://localhost:8501
echo To stop the app, close this window.
REM open the browser after 8 seconds (the app needs a moment to start)
start "" cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8501"
REM start the app (python -m streamlit is used on purpose: it works even when Windows blocks streamlit.exe)
venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
pause
exit /b 0

:failed
pause
exit /b 1
