# Builds a production RaftVectors.dll and packs everything another artist needs
# into dist\RaftVectors-<version>-nuke<nuke>-win64.zip:
#
#   RaftVectors-1.0.0-nuke17.1-win64\
#     install.bat / uninstall.bat / install.ps1
#     README.txt / LEEME.txt    requirements, install, troubleshooting (English / Spanish)
#     LICENSE.txt               MIT license of RaftVectors
#     LICENSE_RAFT.txt          BSD-3 notice required to redistribute RAFT
#     RaftVectors\
#       RaftVectors.dll
#       menu.py
#       models\RAFT_things.pt  RAFT_sintel.pt  RAFT_kitti.pt  RAFT_chairs.pt
#
# Usage:  powershell -ExecutionPolicy Bypass -File tools\make_release.ps1 [-SkipBuild]

param([switch]$SkipBuild)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

# ---- Version (single source of truth: src\core\Version.h) --------------------
$versionHeader = Get-Content (Join-Path $root "src\core\Version.h") -Raw
$version = [regex]::Match($versionHeader, 'kVersion\s*=\s*"([^"]+)"').Groups[1].Value
$nuke = [regex]::Match($versionHeader, 'kBuiltForNuke\s*=\s*"([^"]+)"').Groups[1].Value
if (-not $version -or -not $nuke) { throw "could not read the version from Version.h" }
$name = "RaftVectors-$version-nuke$nuke-win64"
Write-Host "Packaging $name"

# ---- Production build ---------------------------------------------------------
if (-not $SkipBuild) {
    & cmd /c (Join-Path $root "build.bat")
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
}
$dll = Join-Path $root "build\RaftVectors.dll"
if (-not (Test-Path $dll)) { throw "missing $dll" }

# A release DLL must be silent (no console logging compiled in).
$bytes = [IO.File]::ReadAllBytes($dll)
$text = [Text.Encoding]::ASCII.GetString($bytes)
if ($text.Contains("[RaftVectors]")) {
    throw "RaftVectors.dll was built with RAFT_VERBOSE_LOG=ON; rebuild with build.bat"
}

$models = "things", "sintel", "kitti", "chairs" | ForEach-Object { Join-Path $root "models\RAFT_$_.pt" }
foreach ($m in $models) {
    if (-not (Test-Path $m)) { throw "missing $m (run tools\download_checkpoints.ps1)" }
}

# ---- Stage ------------------------------------------------------------------------
$dist = Join-Path $root "dist"
$stage = Join-Path $dist $name
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
$pluginDir = Join-Path $stage "RaftVectors"
New-Item -ItemType Directory -Force -Path (Join-Path $pluginDir "models") | Out-Null

Copy-Item $dll $pluginDir
Copy-Item (Join-Path $root "nuke\menu.py") $pluginDir
Copy-Item $models (Join-Path $pluginDir "models")

$packaging = Join-Path $root "packaging"
Copy-Item (Join-Path $packaging "install.bat"), (Join-Path $packaging "uninstall.bat"),
          (Join-Path $packaging "install.ps1"), (Join-Path $packaging "LICENSE_RAFT.txt") $stage

# Readmes with the version filled in, CRLF, UTF-8 with BOM (Notepad shows accents).
foreach ($doc in "README.txt", "LEEME.txt") {
    $readme = [IO.File]::ReadAllText((Join-Path $packaging $doc), [Text.Encoding]::UTF8)
    $readme = $readme.Replace("{VERSION}", $version).Replace("{NUKE}", $nuke)
    $readme = $readme -replace "(?<!\r)\n", "`r`n"
    [IO.File]::WriteAllText((Join-Path $stage $doc), $readme, (New-Object Text.UTF8Encoding($true)))
}
Copy-Item (Join-Path $root "LICENSE") (Join-Path $stage "LICENSE.txt")

# ---- Zip -----------------------------------------------------------------------------
$zip = Join-Path $dist "$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
# Not Compress-Archive: Windows PowerShell 5.1 writes '\' separators, which some
# unzip tools do not understand. Entries are written with '/' as the zip spec says.
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
try {
    Get-ChildItem $stage -Recurse -File | ForEach-Object {
        $entry = $name + "/" + $_.FullName.Substring($stage.Length + 1).Replace("\", "/")
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $_.FullName, $entry, [IO.Compression.CompressionLevel]::Optimal)
    }
} finally {
    $archive.Dispose()
}

$hash = (Get-FileHash $zip -Algorithm SHA256).Hash
$sizeMb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host ""
Write-Host "Release: $zip  ($sizeMb MB)"
Write-Host "SHA256 : $hash"
