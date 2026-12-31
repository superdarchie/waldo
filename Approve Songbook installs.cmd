@echo off
setlocal
rem Approve one PS3 install that was asked for on Songbook. Only this local command installs.
cd /d "%~dp0" || exit /b 1
set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
    echo This checkout needs the Waldo factory environment. See README.md.
    pause
    exit /b 1
)
"%python%" -I -u rb3f_dev.py sheets approve %*
pause
