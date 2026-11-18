@echo off
REM ============================================================
REM OPEN_NOTEBOOK.bat - opens Flight_Delay_Project.ipynb in Jupyter (in your browser)
REM Double-click this file. Keep this black window open while you use the notebook.
REM To run everything: in Jupyter choose  Run - Run All Cells  (takes about 1 minute).
REM To stop Jupyter: close this window.
REM The very first time on a new computer it runs SETUP.bat first (5-10 minutes, needs internet).
REM ============================================================
cd /d "%~dp0"

if not exist "venv\setup_done.txt" (
    echo First time on this computer: setting up the project first - this takes 5-10 minutes ...
    echo.
    call SETUP.bat --no-pause
    if errorlevel 1 goto failed
)

echo Opening the notebook in your browser ...
echo To stop Jupyter, close this window.
REM python -m notebook is used on purpose: it works even when Windows blocks jupyter-notebook.exe
venv\Scripts\python.exe -m notebook Flight_Delay_Project.ipynb
pause
exit /b 0

:failed
pause
exit /b 1
