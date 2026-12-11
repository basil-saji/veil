@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No virtual environment found. Run setup.bat first.
    exit /b 1
)
".venv\Scripts\python.exe" -m pytest tests -q
