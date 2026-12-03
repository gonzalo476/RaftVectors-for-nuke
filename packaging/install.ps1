# RaftVectors {VERSION} installer for Nuke {NUKE} (Windows).
#
#   install.bat              -> installs into <home>\.nuke\RaftVectors and registers it in init.py
#   uninstall.bat            -> removes it again
#
# <home> is %HOME% when it is set (Nuke uses it), otherwise %USERPROFILE%.
# Nuke may stay open: a loaded RaftVectors.dll is renamed to *.old and the
# new one is used the next time Nuke starts.
#
# Kept ASCII-only on purpose: Windows PowerShell 5.1 reads scripts without a
# BOM in the ANSI code page.

param(
    [switch]$Uninstall,
    [string]$NukeUserDir = ""   # override for tests / studio setups
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$initLine = 'nuke.pluginAddPath("./RaftVectors")'

function Get-NukeUserDir {
    if ($NukeUserDir) { return $NukeUserDir }
    $home_ = if ($env:HOME) { $env:HOME } else { $env:USERPROFILE }
    return (Join-Path $home_ ".nuke")
}

# Moves a file that may be locked by a running Nuke out of the way.
function Move-Aside([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return }
    Get-ChildItem -LiteralPath (Split-Path $path) -Filter "*.old*" -ErrorAction SilentlyContinue |
        ForEach-Object { try { Remove-Item -LiteralPath $_.FullName -Force } catch {} }
    try { Remove-Item -LiteralPath $path -Force; return } catch {}
    $aside = "$path.old-" + (Get-Date -Format "yyyyMMddHHmmss")
    Move-Item -LiteralPath $path -Destination $aside -Force
    Write-Host "  (Nuke is open: the old DLL was renamed, restart Nuke to load the new one)"
}

function Write-Utf8([string]$path, [string]$text, [switch]$Append) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    if ($Append) { [IO.File]::AppendAllText($path, $text, $enc) }
    else { [IO.File]::WriteAllText($path, $text, $enc) }
}

$nukeDir = Get-NukeUserDir
$target = Join-Path $nukeDir "RaftVectors"
$initPy = Join-Path $nukeDir "init.py"

if ($Uninstall) {
    Write-Host "Removing $target"
    Move-Aside (Join-Path $target "RaftVectors.dll")
    Get-ChildItem -LiteralPath $target -Exclude "*.old*" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force
    if (Test-Path -LiteralPath $initPy) {
        $lines = [IO.File]::ReadAllLines($initPy) | Where-Object { $_.Trim() -ne $initLine }
        Write-Utf8 $initPy (($lines -join "`r`n") + "`r`n")
        Write-Host "Removed the RaftVectors line from $initPy"
    }
    Write-Host "Done."
    exit 0
}

# ---- Nuke cannot load plugins from folders with accents / non-ASCII ------
# (its own startup script fails to decode such paths, before any plugin loads).
if ($target -match '[^\x00-\x7F]') {
    Write-Warning "The Nuke folder '$nukeDir' contains accents or non-ASCII characters."
    Write-Warning "Nuke cannot load plugins from such paths (a Nuke limitation)."
    Write-Host ""
    Write-Host "Install it in an ASCII folder instead, for example:"
    Write-Host "  1. Copy the 'RaftVectors' folder to C:\NukePlugins\RaftVectors"
    Write-Host "  2. Set the Windows environment variable NUKE_PATH=C:\NukePlugins\RaftVectors"
    Write-Host "     (or set HOME to an ASCII folder, e.g. C:\NukeHome, and run install.bat again)"
    exit 2
}

# ---- Checks (warnings only: the user may know better) -----------------------
$nukeExe = Get-ChildItem "C:\Program Files\Nuke{NUKE}v*\Nuke{NUKE}.exe" -ErrorAction SilentlyContinue
if (-not $nukeExe) {
    Write-Warning "Nuke {NUKE} was not found in C:\Program Files. This build only works in Nuke {NUKE}."
}
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $gpu = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null |
        Select-Object -First 1
    if ($gpu) { Write-Host "GPU: $gpu" }
} else {
    Write-Warning "nvidia-smi not found: an NVIDIA GPU with a recent driver is required."
}

# The setup.exe installs for all users into Nuke's Common Files plugin folder.
# Having both would load two copies; the user should keep only one.
$systemInstall = Join-Path $env:CommonProgramFiles "Nuke\{NUKE}\plugins\RaftVectors\RaftVectors.dll"
if (Test-Path -LiteralPath $systemInstall) {
    Write-Warning "RaftVectors is already installed for all users by the setup.exe:"
    Write-Warning "  $systemInstall"
    Write-Warning "Uninstall it from Windows Settings > Apps first, or keep that one instead."
    exit 3
}

# ---- Copy the plugin ---------------------------------------------------------
Write-Host "Installing into $target"
New-Item -ItemType Directory -Force -Path (Join-Path $target "models") | Out-Null
Move-Aside (Join-Path $target "RaftVectors.dll")
Copy-Item -Path (Join-Path $here "RaftVectors\*") -Destination $target -Recurse -Force

# ---- Register the folder in init.py ------------------------------------------
if (-not (Test-Path -LiteralPath $initPy)) {
    Write-Utf8 $initPy ("import nuke`r`n" + $initLine + "`r`n")
    Write-Host "Created $initPy"
} else {
    $content = [IO.File]::ReadAllText($initPy)
    if ($content -notmatch [regex]::Escape($initLine)) {
        $prefix = if ($content.Length -gt 0 -and -not $content.EndsWith("`n")) { "`r`n" } else { "" }
        Write-Utf8 $initPy ($prefix + $initLine + "`r`n") -Append
        Write-Host "Added RaftVectors to $initPy"
    } else {
        Write-Host "$initPy already loads RaftVectors"
    }
}

Write-Host ""
Write-Host "Done. Start Nuke and find the node in Filter > RaftVectors (or Tab > RaftVectors)."
