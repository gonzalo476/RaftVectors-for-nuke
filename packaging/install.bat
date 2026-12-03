@echo off
rem Installs RaftVectors for the current Windows user (Nuke {NUKE}).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
