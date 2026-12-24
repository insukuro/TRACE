$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv312\Scripts\python.exe')) { throw 'Run setup.bat first.' }
& .\.venv312\Scripts\python.exe -m trace_studio
exit $LASTEXITCODE
