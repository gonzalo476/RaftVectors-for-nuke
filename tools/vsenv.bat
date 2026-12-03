@echo off
rem Sets up the MSVC x64 build environment (toolset %RAFT_VCVARS_VER%, default 14.44)
rem and puts Visual Studio's bundled CMake and Ninja on PATH. Called by build.bat
rem and check_abi.bat; the caller's setlocal scope keeps the changes.
if not defined RAFT_VCVARS_VER set RAFT_VCVARS_VER=14.44
set "VSWHERE_DIR=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
if not defined VSROOT (
    for /f "usebackq delims=" %%i in (`"%VSWHERE_DIR%\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
)
if not defined VSROOT (
    echo Visual Studio with C++ tools not found. Install it or set VSROOT.
    exit /b 1
)
set "PATH=%VSWHERE_DIR%;%PATH%"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=%RAFT_VCVARS_VER% >nul
if errorlevel 1 (
    echo MSVC toolset %RAFT_VCVARS_VER% not found in "%VSROOT%".
    echo Install "MSVC v143 - C++ x64/x86 build tools (v%RAFT_VCVARS_VER%)" with the Visual Studio Installer.
    exit /b 1
)
set "PATH=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
exit /b 0
