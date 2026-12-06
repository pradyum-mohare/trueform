@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   TrueForm AI Gym Exercise Corrector - Setup
echo ==================================================
echo.

if exist ".venv\Scripts\python.exe" (
    echo [1/3] Virtual environment already exists.
    goto :install_deps
)

set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.11 --version >nul 2>nul && set "PY_CMD=py -3.11"
    if not defined PY_CMD (
        py -3.12 --version >nul 2>nul && set "PY_CMD=py -3.12"
    )
    if not defined PY_CMD (
        py -3.10 --version >nul 2>nul && set "PY_CMD=py -3.10"
    )
    if not defined PY_CMD (
        py -3 --version >nul 2>nul && set "PY_CMD=py -3"
    )
)

if not defined PY_CMD (
    python --version >nul 2>nul && set "PY_CMD=python"
)

if not defined PY_CMD (
    echo ERROR: Python 3.10+ was not found on this PC.
    echo Please install Python 3.11 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment using %PY_CMD%...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)

:install_deps
echo [2/3] Installing required packages (this may take 1-2 minutes on first run)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies. Check your internet connection.
    pause
    exit /b 1
)

echo [3/3] Launching TrueForm...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo Application exited with an error.
    pause
)
