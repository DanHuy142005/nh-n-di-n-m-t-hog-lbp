@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Missing .venv. Please follow README.md setup instructions.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %*
if errorlevel 1 pause
