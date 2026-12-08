@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if exist "%OLLAMA%" goto prepare
where ollama.exe >nul 2>nul
if errorlevel 1 goto missing
set "OLLAMA=ollama.exe"
:prepare
echo Checking the bundled Windows runtime...
"python\python.exe" -c "import tkinter, cv2, onnxruntime, pypdfium2; tkinter.Tcl(); print('Runtime ready.')"
if errorlevel 1 goto runtime_failed
echo Preparing PP-OCRv5 models...
"python\python.exe" "app\prepare_ocr.py"
if errorlevel 1 goto failed
echo Preparing Qwen 7B...
"%OLLAMA%" pull qwen2.5:7b
if errorlevel 1 goto failed
echo Models are ready. Open Start Classifier.cmd to use the app.
pause
exit /b 0
:missing
echo Install Ollama for Windows from https://ollama.com/download/windows and open it.
pause
exit /b 1
:runtime_failed
echo See Start here.txt for the Microsoft Visual C++ runtime link if a DLL is missing.
pause
exit /b 1
:failed
echo Setup did not finish. Check the error above and retry while online with Ollama open.
pause
exit /b 1
