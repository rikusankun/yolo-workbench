@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo Missing .venv, please run setup.ps1 first.
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src"
set "PYTHONIOENCODING=utf-8"
start "" "%~dp0.venv\Scripts\pythonw.exe" -m myyolo gui
exit /b 0
