@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    call setup_and_run.bat
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
