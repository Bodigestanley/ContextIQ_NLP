@echo off
setlocal
set "CONTEXTIQ_ROOT=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%CONTEXTIQ_ROOT%scripts\stop_contextiq.ps1" %*
exit /b %errorlevel%
