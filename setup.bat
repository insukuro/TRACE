@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  py -3.12 -m venv .venv312 || exit /b 1
)
".venv312\Scripts\python.exe" -m pip install -r requirements.lock || exit /b 1
".venv312\Scripts\python.exe" -m pip check || exit /b 1
echo TRACE is ready. Start run.bat.
