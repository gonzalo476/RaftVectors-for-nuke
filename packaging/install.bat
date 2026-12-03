@echo off
rem Installs RaftVectors for the current Windows user (Nuke 17.1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
