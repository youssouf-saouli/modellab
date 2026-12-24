@echo off
REM ModelLab - launcher for Windows
REM   scripts\run.bat            the website on http://localhost:8000 (nothing to install)
REM   scripts\run.bat notebooks  Jupyter (installs about 3 GB the first time)
REM   scripts\run.bat api        the optional API, docs on http://localhost:8000/docs
setlocal
cd /d "%~dp0.."

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not installed. Install Python 3.12 from https://www.python.org/downloads/
  echo         and tick "Add python.exe to PATH" during the installation.
  pause
  exit /b 1
)

if "%~1"=="" (
  python tools\serve.py
  pause
  exit /b 0
)

set REQ=api\requirements.txt
if /I "%~1"=="notebooks" set REQ=notebooks\requirements.txt

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating a virtual environment in .venv ...
  python -m venv .venv || (echo [ERROR] Could not create the virtual environment & pause & exit /b 1)
)
echo [2/3] Installing the libraries, the first run takes a few minutes ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r %REQ% || (echo [ERROR] Installation failed, see docs\INSTALL.md & pause & exit /b 1)

echo [3/3] Starting, close this window to stop ...
if /I "%~1"=="notebooks" (
  ".venv\Scripts\python.exe" -m notebook notebooks
) else (
  ".venv\Scripts\python.exe" -m uvicorn api.main:app --port 8000
)
pause
