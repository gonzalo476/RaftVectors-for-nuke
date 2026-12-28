# Builds RaftVectors.dll for one Nuke version (see nuke_versions.json) and
# checks that every symbol it imports exists in that Nuke's DLLs.
#
#   powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Nuke 17.1
#   powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Nuke 14.0
#
# Output: build\nuke<version>\RaftVectors.dll
# Production build (console logging OFF). -VerboseLog builds a dev DLL that
# prints [RaftVectors] messages; never ship that one.

param(
    [Parameter(Mandatory = $true)][string]$Nuke,
    [switch]$VerboseLog,
    [switch]$SkipAbiCheck
)

$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "NukeVersions.psm1") -Force
$root = Get-RepoRoot
$p = Get-NukeProfile $Nuke

if (-not $p.NukeRoot) {
    throw "Nuke $Nuke not found. Install it or set NUKE_ROOT (an NDK SDK folder also works to compile)."
}
if (-not (Test-Path $p.TorchDir)) {
    throw "LibTorch $($p.Torch) not found in $($p.Venv). Run: tools\setup_env.ps1 -Nuke $Nuke"
}
Write-Host "Nuke $Nuke  ($($p.NukeRoot))  LibTorch $($p.Torch)  CUDA $($p.Cuda)  MSVC $($p.MsvcToolset)"

# MSVC environment for the toolset this Nuke was built with, captured from vsenv.bat.
$env:RAFT_VCVARS_VER = $p.MsvcToolset
$vsenv = Join-Path $PSScriptRoot "vsenv.bat"
$lines = & cmd /c "`"$vsenv`" && set"
if ($LASTEXITCODE -ne 0) { $lines | Write-Host; throw "could not set up MSVC $($p.MsvcToolset)" }
foreach ($line in $lines) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}

$verbose = if ($VerboseLog) { "ON" } else { "OFF" }
$cmakeArgs = @(
    "-S", $root, "-B", $p.BuildDir, "-G", "Ninja",
    # Search Nuke again: the cached paths go stale when Nuke is updated (17.1v2 -> 17.1v3).
    "-U", "NUKE_DDIMAGE_LIBRARY", "-U", "NUKE_RIPFRAMEWORK_LIBRARY",
    "-U", "NUKE_INCLUDE_DIRS", "-U", "NUKE_EXECUTABLE",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DRAFT_VERBOSE_LOG=$verbose",
    "-DNuke_ROOT=$($p.NukeRoot)",
    "-DRAFT_NUKE_VERSION=$Nuke",
    "-DRAFT_TORCH_VERSION=$($p.Torch)",
    "-DRAFT_CUDART_DLL=$($p.CudartDll)",
    "-DRAFT_MIN_DRIVER_CUDA=$($p.MinDriverCuda)",
    "-DRAFT_MODELS_DIR=$($p.ModelsDir)",
    "-DNUKE_TORCH_ROOT=$($p.TorchDir)",
    "-DNUKE_CUDA_INCLUDE_DIR=$($p.CudaInclude)",
    "-DNUKE_CUDA_CRT_INCLUDE_DIR=$($p.CudaCrtInclude)"
)
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
& cmake --build $p.BuildDir
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$dll = Join-Path $p.BuildDir "RaftVectors.dll"
if (-not $SkipAbiCheck) {
    if (Test-Path (Join-Path $p.NukeRoot "torch_cpu.dll")) {
        & python (Join-Path $PSScriptRoot "check_nuke_abi.py") $dll $p.NukeRoot
        if ($LASTEXITCODE -ne 0) { throw "ABI check failed: Nuke $Nuke would not load this DLL" }
    } else {
        Write-Warning "No LibTorch DLLs in $($p.NukeRoot) (SDK only?): ABI check skipped, the DLL is untested."
    }
}
Write-Host "Built $dll"
