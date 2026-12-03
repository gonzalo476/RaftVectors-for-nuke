@echo off
rem Removes RaftVectors from the current Windows user.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Uninstall %*
echo.
pause
