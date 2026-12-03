@echo off
rem Verifies build\RaftVectors.dll only imports symbols that Nuke's DLLs export.
rem Set NUKE_ROOT if Nuke is not in C:\Program Files\Nuke17.1v2.
setlocal
call "%~dp0vsenv.bat" || exit /b 1
if not defined NUKE_ROOT set "NUKE_ROOT=C:\Program Files\Nuke17.1v2"
python "%~dp0check_nuke_abi.py" "%~dp0..\build\RaftVectors.dll" "%NUKE_ROOT%"
