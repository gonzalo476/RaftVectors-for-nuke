# Builds production RaftVectors.dll files and produces, for every Nuke version,
# two release assets in dist\:
#
#   RaftVectors-<version>-nuke<nuke>-win64-setup.exe   Installer (recommended). Installs into
#       C:\Program Files\Common Files\Nuke\<nuke>\plugins\RaftVectors, which Nuke scans by
#       itself: nothing to configure in .nuke. Needs Inno Setup 6 (packaging\installer).
#   RaftVectors-<version>-nuke<nuke>-win64.zip         Manual / studio install (NUKE_PATH, or
#       install.bat into the user's .nuke). Layout:
#
#   RaftVectors-1.0.0-nuke17.1-win64\
#     install.bat / uninstall.bat / install.ps1
#     README.txt / LEEME.txt    requirements, install, troubleshooting (English / Spanish)
#     LICENSE.txt               MIT license of RaftVectors
#     LICENSE_RAFT.txt          BSD-3 notice required to redistribute RAFT
#     RaftVectors\
#       RaftVectors.dll         built for that Nuke's DDImage + LibTorch
#       menu.py
#       models\RAFT_things.pt  RAFT_sintel.pt  RAFT_kitti.pt  RAFT_chairs.pt
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1                 # every Nuke installed here
#   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1 -Nuke 14.0,17.1
#   ... [-SkipBuild] [-SkipInstaller]
#
# Supported Nuke versions and their LibTorch/CUDA/MSVC: nuke_versions.json.

param([string[]]$Nuke, [switch]$SkipBuild, [switch]$SkipInstaller)

$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "NukeVersions.psm1") -Force
$root = Get-RepoRoot

# ---- Plugin version (single source of truth: src\core\Version.h) -------------
$versionHeader = Get-Content (Join-Path $root "src\core\Version.h") -Raw
$version = [regex]::Match($versionHeader, 'kVersion\s*=\s*"([^"]+)"').Groups[1].Value
if (-not $version) { throw "could not read kVersion from Version.h" }

# ---- Which Nuke versions ------------------------------------------------------
# "-Nuke 14.0,17.1" arrives as one string through "powershell -File": split it.
$Nuke = @($Nuke | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if (-not $Nuke) {
    $Nuke = @()
    foreach ($v in Get-SupportedNukeVersions) {
        if ((Get-NukeProfile $v).NukeRoot) { $Nuke += $v }
        else { Write-Warning "Nuke $v is not installed here: skipped (pass -Nuke $v with NUKE_ROOT set to force it)" }
    }
}
if ($Nuke.Count -eq 0) { throw "no Nuke version to package" }

$iscc = $null
if (-not $SkipInstaller) {
    $iscc = @($env:ISCC,
              "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
              "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $iscc) {
        throw "Inno Setup 6 not found (https://jrsoftware.org, or set ISCC). Use -SkipInstaller to build only the zips."
    }
}

$dist = Join-Path $root "dist"
$packaging = Join-Path $root "packaging"
New-Item -ItemType Directory -Force -Path $dist | Out-Null
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

function Write-Zip([string]$stage, [string]$zip, [string]$prefix) {
    # Not Compress-Archive: Windows PowerShell 5.1 writes '\' separators, which some
    # unzip tools do not understand. Entries are written with '/' as the zip spec says.
    if (Test-Path $zip) { Remove-Item $zip -Force }
    $archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
    try {
        Get-ChildItem $stage -Recurse -File | ForEach-Object {
            $entry = $prefix + "/" + $_.FullName.Substring($stage.Length + 1).Replace("\", "/")
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, $_.FullName, $entry, [IO.Compression.CompressionLevel]::Optimal)
        }
    } finally {
        $archive.Dispose()
    }
}

# Copies a text template, filling {VERSION}, {NUKE} and the per-version values of
# nuke_versions.json ("release"). Readmes get CRLF + UTF-8 BOM (Notepad shows
# accents); scripts stay ASCII.
function Format-ListItem([string]$text) {
    # "      - text", word-wrapped at 78 columns like the rest of the readmes.
    $lines = @(); $current = "      -"
    foreach ($word in $text -split " ") {
        if (($current.Length + 1 + $word.Length) -gt 78) { $lines += $current; $current = "       " }
        $current += " " + $word
    }
    return (($lines + $current) -join "`n") + "`n"
}

function Copy-Template([string]$source, [string]$target, $nukeProfile, [switch]$Bom) {
    $r = $nukeProfile.Release
    $text = [IO.File]::ReadAllText($source, [Text.Encoding]::UTF8)
    # {GPU_NOTE_EN} / {GPU_NOTE_ES} stand alone on a line: replaced by a list item,
    # or the whole line removed when that Nuke version has no note.
    foreach ($lang in "en", "es") {
        $note = $r.gpuNote.$lang
        $line = if ($note) { Format-ListItem $note } else { "" }
        $text = $text -replace "(?m)^[ \t]*\{GPU_NOTE_$($lang.ToUpper())\}\r?\n", $line.Replace('$', '$$')
    }
    $values = [ordered]@{
        "{VERSION}"   = $version
        "{NUKE}"      = $nukeProfile.Version
        "{TESTED_ON}" = $r.testedOn
        "{CUDA}"      = $r.driverCuda
        "{DRIVER}"    = $r.driver
        "{GPUS}"      = $r.recommendedGpus
    }
    foreach ($key in $values.Keys) { $text = $text.Replace($key, [string]$values[$key]) }
    if ($text -match "\{[A-Z_]+\}") { throw "unfilled placeholder $($Matches[0]) in $source" }
    $text = $text -replace "(?<!\r)\n", "`r`n"
    [IO.File]::WriteAllText($target, $text, (New-Object Text.UTF8Encoding($Bom.IsPresent)))
}

$assets = @()
foreach ($nukeVersion in $Nuke) {
    $p = Get-NukeProfile $nukeVersion
    $name = "RaftVectors-$version-nuke$nukeVersion-win64"
    Write-Host ""
    Write-Host "==== $name  (LibTorch $($p.Torch), CUDA $($p.Cuda))"

    # ---- Production build -----------------------------------------------------
    if (-not $SkipBuild) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build.ps1") -Nuke $nukeVersion
        if ($LASTEXITCODE -ne 0) { throw "build for Nuke $nukeVersion failed" }
    }
    $dll = Join-Path $p.BuildDir "RaftVectors.dll"
    if (-not (Test-Path $dll)) { throw "missing $dll (run tools\build.ps1 -Nuke $nukeVersion)" }

    # A release DLL must be silent (no console logging compiled in).
    $text = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($dll))
    if ($text.Contains("[RaftVectors]")) {
        throw "$dll was built with RAFT_VERBOSE_LOG=ON; rebuild without -VerboseLog"
    }

    $models = "things", "sintel", "kitti", "chairs" | ForEach-Object { Join-Path $p.ModelsDir "RAFT_$_.pt" }
    foreach ($m in $models) {
        if (-not (Test-Path $m)) { throw "missing $m (run tools\download_checkpoints.ps1 -Nuke $nukeVersion)" }
    }

    # ---- Stage ------------------------------------------------------------------
    $stage = Join-Path $dist $name
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    $pluginDir = Join-Path $stage "RaftVectors"
    New-Item -ItemType Directory -Force -Path (Join-Path $pluginDir "models") | Out-Null

    Copy-Item $dll $pluginDir
    Copy-Item (Join-Path $root "nuke\menu.py") $pluginDir
    Copy-Item $models (Join-Path $pluginDir "models")

    Copy-Item (Join-Path $packaging "uninstall.bat"), (Join-Path $packaging "LICENSE_RAFT.txt") $stage
    foreach ($script in "install.ps1", "install.bat") {
        Copy-Template (Join-Path $packaging $script) (Join-Path $stage $script) $p
    }
    foreach ($doc in "README.txt", "LEEME.txt") {
        Copy-Template (Join-Path $packaging $doc) (Join-Path $stage $doc) $p -Bom
    }
    Copy-Item (Join-Path $root "LICENSE") (Join-Path $stage "LICENSE.txt")

    # ---- Zip ------------------------------------------------------------------------
    $zip = Join-Path $dist "$name.zip"
    Write-Zip $stage $zip $name
    $assets += $zip

    # ---- Installer (.exe) -------------------------------------------------------
    if ($iscc) {
        $guid = $p.InstallerAppId.Trim('{', '}')
        & $iscc /Q "/DAppVersion=$version" "/DNukeVersion=$nukeVersion" "/DAppGuid=$guid" "/DCudaVersion=$($p.Release.driverCuda)" `
            "/DStageDir=$stage" "/DOutputDir=$dist" (Join-Path $packaging "installer\RaftVectors.iss")
        if ($LASTEXITCODE -ne 0) { throw "installer compilation for Nuke $nukeVersion failed" }
        $assets += Join-Path $dist "$name-setup.exe"
    }
}

Write-Host ""
foreach ($asset in $assets) {
    $hash = (Get-FileHash $asset -Algorithm SHA256).Hash
    $sizeMb = [math]::Round((Get-Item $asset).Length / 1MB, 1)
    Write-Host "Release: $asset  ($sizeMb MB)"
    Write-Host "SHA256 : $hash"
}
