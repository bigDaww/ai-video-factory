@echo off
rem Runs setup_windows.ps1 with the execution policy bypassed for this process only.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
echo.
pause
