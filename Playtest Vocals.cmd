@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "python=.venv\Scripts\python.exe"
echo Waldo D Playtest - Twist and Shout, Where You Are, Little Talks, Jersey Giant
echo Close the local Songbook factory before continuing. Original songs and A/B/C stay intact.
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
"%python%" -I -u rb3f_dev.py vocals-ab --revision --guided
if errorlevel 1 goto failed
echo Restart Start Songbook.cmd to sync the test titles.
pause
exit /b 0
:failed
echo Waldo stopped. Only type INSTALL inside Waldo when it prompts you.
echo Review the messages above. You can rerun this launcher to resume.
pause
exit /b 1
