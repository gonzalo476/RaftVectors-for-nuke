@echo off
rem Builds RaftVectors for one Nuke version (default 17.1). See tools\build.ps1.
rem   build.bat          ->  build\nuke17.1\RaftVectors.dll
rem   build.bat 14.0     ->  build\nuke14.0\RaftVectors.dll
rem Supported versions and their LibTorch/CUDA/MSVC: nuke_versions.json.
rem To make the installer + zip run tools\make_release.ps1 instead.
setlocal
set NUKEVER=%1
if "%NUKEVER%"=="" set NUKEVER=17.1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\build.ps1" -Nuke %NUKEVER%
