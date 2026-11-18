@echo off
REM ============================================================
REM SETUP.bat - prepares this project on a new computer (runs once, about 5-10 minutes)
REM WHAT : 1) finds Python   2) makes the project's own Python folder "venv"
REM        3) installs the libraries listed in requirements.txt
REM        4) unzips the flights data file
REM You normally do NOT need to run this yourself: START_DEMO.bat runs it the first time.
REM NEEDS: Python 3.10, 3.11 or 3.12 (https://www.python.org/downloads/) and an internet connection.
REM ============================================================
cd /d "%~dp0"

REM if the venv folder already exists, only the install steps are repeated
if exist "venv\Scripts\python.exe" goto install

echo [1/4] Looking for Python 3.10, 3.11 or 3.12 ...
set "PYTHON="
for %%V in (3.10 3.11 3.12) do (
    if not defined PYTHON (
        py -%%V -c "import sys" >nul 2>&1 && set "PYTHON=py -%%V"
    )
)
if not defined PYTHON (
    python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" >nul 2>&1 && set "PYTHON=python"
)
if not defined PYTHON (
    echo.
    echo  Python 3.10, 3.11 or 3.12 was not found on this computer.
    echo  1. Download Python 3.10 from https://www.python.org/downloads/release/python-31011/
    echo  2. During the install, tick "Add python.exe to PATH".
    echo  3. Double-click START_DEMO.bat again.
    goto failed
)
echo       found: %PYTHON%

echo [2/4] Making the project's own Python folder "venv" ...
%PYTHON% -m venv venv
if errorlevel 1 goto failed

:install
echo [3/4] Installing the libraries - the first time this takes 5-10 minutes ...
venv\Scripts\python.exe -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto failed

echo [4/4] Unpacking the flights data ...
if not exist "data\raw\T_ONTIME_REPORTING.csv" (
    powershell -NoProfile -Command "Expand-Archive -Path 'data\raw\T_ONTIME_REPORTING.zip' -DestinationPath 'data\raw' -Force"
    if errorlevel 1 goto failed
)

echo done> venv\setup_done.txt
echo.
echo Setup finished. Start the app with START_DEMO.bat
if not "%~1"=="--no-pause" pause
exit /b 0

:failed
echo.
echo  SETUP DID NOT FINISH. Read the message above, fix it, then run START_DEMO.bat again.
if not "%~1"=="--no-pause" pause
exit /b 1
