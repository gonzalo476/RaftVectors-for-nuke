# Creates the Python venv whose torch wheel matches the LibTorch bundled with a
# given Nuke version (nuke_versions.json). The venv provides the LibTorch headers
# and import libraries to compile against, and runs tools\export_raft.py.
#
#   powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1 -Nuke 17.1   # tools\.venv (torch 2.7.1)
#   powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1 -Nuke 14.0   # tools\.venv-torch1.12.1
#
# Old torch wheels need an old Python (torch 1.12.1: Python <= 3.10). The
# "python" entry of nuke_versions.json says which interpreter creates the venv;
# for Nuke 14.0 that is Nuke 14's own Python 3.9.
param([Parameter(Mandatory = $true)][string]$Nuke)

$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "NukeVersions.psm1") -Force
$p = Get-NukeProfile $Nuke

$python = if ($p.Python -match '[\/]') { Resolve-NewestPath $p.Python } else { $p.Python }
if (-not $python) { throw "Python for Nuke $Nuke not found ($($p.Python))" }

if (-not (Test-Path $p.VenvPython)) {
    & $python -m venv $p.Venv
    if ($LASTEXITCODE -ne 0) { throw "could not create $($p.Venv)" }
}
& $p.VenvPython -m pip install --upgrade pip
foreach ($line in $p.Pip) {
    & $p.VenvPython -m pip install @($line -split '\s+')
    if ($LASTEXITCODE -ne 0) { throw "pip install failed: $line" }
}
& $p.VenvPython -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
