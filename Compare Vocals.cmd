@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "python=.venv\Scripts\python.exe"
echo Waldo vocal comparisons - Little Talks and Where You Are
echo Factory folder "%CD%"
echo Close the running Songbook factory first. Restart it after this session.
echo Builds new copies only. You choose whether to install after the builds.
if not exist "%python%" (
    echo This needs your existing Windows Waldo factory. See docs\VOCAL_AB.md.
    goto failed
)
"%python%" -I rb3f_dev.py vocals-ab --plan
if errorlevel 1 goto failed
"%python%" -I -c "import swift_f0, onnxruntime, librosa, soxr, einops" >nul 2>&1
if errorlevel 1 (
    echo Installing the optional vocal comparison dependencies in the factory environment...
    where uv >nul 2>&1
    if errorlevel 1 (
        "%python%" -m pip install -e ".[vocal-comparison]"
    ) else (
        uv pip install --python "%python%" -e ".[vocal-comparison]"
    )
    if errorlevel 1 goto failed
)
echo First run downloads the GAME and RMVPE models. GAME weights are for noncommercial use.
"%python%" -I -u rb3f_dev.py vocals-ab --guided
if errorlevel 1 goto failed
echo Restart Start Songbook.cmd to sync the test titles and record feedback.
pause
exit /b 0
:failed
echo Waldo stopped. Do not type INSTALL at the Windows prompt.
echo Review the messages above. You can rerun this launcher to resume.
pause
exit /b 1
