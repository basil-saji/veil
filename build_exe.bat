@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No virtual environment found. Run setup.bat first.
    exit /b 1
)
echo Building Veil executable with PyInstaller...
".venv\Scripts\python.exe" -m pip install "pyinstaller>=6.10"
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --name Veil ^
    --add-data "veil\assets\face_landmarker.task;veil\assets" ^
    --collect-all mediapipe ^
    --collect-all windows_capture ^
    --hidden-import PySide6.QtSvg ^
    veil\__main__.py
echo.
echo Output: dist\Veil\Veil.exe
