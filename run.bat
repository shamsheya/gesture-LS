@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Follow the Installation steps in README.md first.
    exit /b 1
)
".venv\Scripts\python.exe" src\gesture_presenter.py %*
