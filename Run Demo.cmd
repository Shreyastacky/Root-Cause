@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Windows setup in README.md to create the project environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m rca.demo
if errorlevel 1 pause
