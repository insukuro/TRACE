@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
 echo Run setup.bat first.
 pause
 exit /b 1
)
".venv312\Scripts\python.exe" -m trace_studio
if errorlevel 1 pause
