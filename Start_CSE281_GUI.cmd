@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the local Python environment...
  py -3.12 -m venv .venv
  if errorlevel 1 py -3.11 -m venv .venv
  if errorlevel 1 python -m venv .venv
  if errorlevel 1 goto :error
)
".venv\Scripts\python.exe" -c "import cv2, numpy, scipy" >nul 2>&1
if errorlevel 1 (
  echo Installing project dependencies...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :error
)
".venv\Scripts\python.exe" -m app.demo --open
if errorlevel 1 goto :error
goto :eof
:error
echo Could not start the demo. Check Python 3.11 or 3.12 and the error above.
pause
exit /b 1
