@echo off
rem Builds RaftVectors with MSVC 14.44 (same toolset family as Nuke 17.1) + Ninja.
rem Usage: build.bat            -> build\RaftVectors.dll
rem        build.bat install    -> also copies plugin + models to %USERPROFILE%\.nuke\RaftVectors
rem Production build: console logging is OFF. For a dev build with [RaftVectors]
rem messages run cmake manually with -DRAFT_VERBOSE_LOG=ON (never ship that).
rem
rem Overrides (environment variables):
rem   VSROOT           Visual Studio folder (default: newest install found by vswhere)
rem   RAFT_VCVARS_VER  MSVC toolset version (default 14.44)
rem   NUKE_ROOT        Nuke installation (default C:\Program Files\Nuke17.1v2)
setlocal
call "%~dp0tools\vsenv.bat" || exit /b 1
cd /d "%~dp0"
set CMAKE_EXTRA=
if defined NUKE_ROOT set CMAKE_EXTRA=-DNuke_ROOT="%NUKE_ROOT%"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAFT_VERBOSE_LOG=OFF %CMAKE_EXTRA% || exit /b 1
cmake --build build || exit /b 1
if not "%1"=="install" exit /b 0

rem An open Nuke locks the installed DLL. Windows allows renaming a loaded DLL,
rem so move it aside: the running Nuke keeps the old one, the next launch loads the new one.
set PLUGIN=%USERPROFILE%\.nuke\RaftVectors\RaftVectors.dll
if exist "%PLUGIN%.old" del /q "%PLUGIN%.old" 2>nul
if exist "%PLUGIN%" move /y "%PLUGIN%" "%PLUGIN%.old" >nul 2>&1
cmake --install build || exit /b 1
