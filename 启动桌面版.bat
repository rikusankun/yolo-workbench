@echo off
setlocal
cd /d "%~dp0"

set "PY=D:\pyenvs\yanyun-ml\Scripts\pythonw.exe"
if not exist "%PY%" (
    echo Missing shared env D:\pyenvs\yanyun-ml, please run setup.ps1 first.
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src"
set "PYTHONIOENCODING=utf-8"
start "" "%PY%" -m myyolo gui
exit /b 0
