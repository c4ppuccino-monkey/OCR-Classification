@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
"python\python.exe" "app\app.py"
if not errorlevel 1 exit /b 0
echo The classifier could not start. See the error above.
pause
exit /b 1
