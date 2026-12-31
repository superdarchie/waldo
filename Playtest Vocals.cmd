@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "python=.venv\Scripts\python.exe"
set "mode=--revision"
if /i "%~1"=="handoffs" set "mode=--handoffs"
if "%mode%"=="--handoffs" (
    echo Waldo D vs E - only changed E copies that pass the checks can be installed.
) else (
    echo Waldo D Playtest - builds separate D copies.
)
echo Looking for Twist and Shout, Where You Are, Little Talks and Jersey Giant.
echo Close the local Songbook factory before continuing. Existing songs stay intact.
if not exist "%python%" (
    echo Run this in your Windows Waldo checkout with the comparison tools installed.
    goto failed
)
if not exist "songs\Waldo-Cues.json" if exist "%USERPROFILE%\Downloads\Waldo-Cues.json" (
    echo Copying your private Waldo-Cues.json from Downloads to the local songs folder.
    copy /-Y "%USERPROFILE%\Downloads\Waldo-Cues.json" "songs\Waldo-Cues.json" >nul
    if errorlevel 1 goto failed
)
if not exist "songs\Waldo-Cues.json" echo No private cues found. Only automatic changes will run.
"%python%" -I -u rb3f_dev.py vocals-ab %mode% --guided
if errorlevel 1 goto failed
if "%mode%"=="--handoffs" echo For feedback, attach dist\vocal-tests\handoffs-summary.json to your chat.
echo Restart Start Songbook.cmd to sync the test titles.
pause
exit /b 0
:failed
echo Waldo stopped. Only type INSTALL inside Waldo when it prompts you.
echo Review the messages above. You can rerun this launcher to resume.
pause
exit /b 1
