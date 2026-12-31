@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
    echo This checkout needs the Waldo factory environment. See README.md.
    pause
    exit /b 1
)
"%python%" -I -c "import sys; sys.path.insert(0, '.'); import rb3f.connected, waitress, qrcode, gspread, PIL" >nul 2>&1
if errorlevel 1 (
    echo Setting up Songbook in the current Waldo environment...
    where uv >nul 2>&1
    if errorlevel 1 (
        "%python%" -m pip install -e ".[songbook]"
    ) else (
        uv pip install --python "%python%" -e ".[songbook]"
    )
    if errorlevel 1 (
        echo Setup failed. See README.md for manual setup.
        pause
        exit /b 1
    )
)
echo Leave this window and the signed-in Songbook tab open.
echo Songbook can only ask for PS3 installs. Approve each one on this PC with
echo "Approve Songbook installs.cmd" (the PS3 must be at the XMB).
"%python%" -I -u rb3f_dev.py sheets serve --connect --open-browser
if errorlevel 1 pause
