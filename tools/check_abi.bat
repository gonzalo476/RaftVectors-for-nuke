@echo off
rem Verifies build\nuke<version>\RaftVectors.dll only imports symbols that this
rem Nuke's DLLs export (tools\build.ps1 already runs this after every build).
rem   tools\check_abi.bat          ->  Nuke 17.1
rem   tools\check_abi.bat 14.0
rem Set NUKE_ROOT if that Nuke is not in C:\Program Files.
setlocal
set NUKEVER=%1
if "%NUKEVER%"=="" set NUKEVER=17.1
call "%~dp0vsenv.bat" || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -Command "Import-Module '%~dp0NukeVersions.psm1'; $p = Get-NukeProfile '%NUKEVER%'; if (-not $p.NukeRoot) { Write-Error 'Nuke %NUKEVER% not found (set NUKE_ROOT)'; exit 1 }; python '%~dp0check_nuke_abi.py' (Join-Path $p.BuildDir 'RaftVectors.dll') $p.NukeRoot; exit $LASTEXITCODE"
