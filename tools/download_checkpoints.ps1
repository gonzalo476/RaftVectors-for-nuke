# Downloads the original RAFT repository and checkpoints (princeton-vl/RAFT)
# and exports every large-model checkpoint to TorchScript with the torch
# version of the given Nuke:  models\torch-<torch>\RAFT_<variant>.pt
#
#   powershell -ExecutionPolicy Bypass -File tools\download_checkpoints.ps1 -Nuke 17.1
#
# Nukes that share a LibTorch version (see nuke_versions.json) share the models.
param([Parameter(Mandatory = $true)][string]$Nuke)

$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "NukeVersions.psm1") -Force
$p = Get-NukeProfile $Nuke
$root = Get-RepoRoot
$third = Join-Path $root "third_party"
New-Item -ItemType Directory -Force $third | Out-Null

if (-not (Test-Path "$third\RAFT")) {
    git clone --depth 1 https://github.com/princeton-vl/RAFT.git "$third\RAFT"
}
$zip = "$third\raft_models_dl\models.zip"
if (-not (Test-Path "$third\raft_models_dl\models\raft-things.pth")) {
    New-Item -ItemType Directory -Force "$third\raft_models_dl" | Out-Null
    curl.exe -L -C - --retry 5 -o $zip https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip
    Expand-Archive -Force $zip "$third\raft_models_dl"
}

if (-not (Test-Path $p.VenvPython)) { throw "Run tools\setup_env.ps1 -Nuke $Nuke first" }
foreach ($v in "things", "sintel", "kitti", "chairs") {
    & $p.VenvPython "$PSScriptRoot\export_raft.py" `
        --checkpoint "$third\raft_models_dl\models\raft-$v.pth" `
        --output (Join-Path $p.ModelsDir "RAFT_$v.pt")
    if ($LASTEXITCODE -ne 0) { throw "export of raft-$v failed" }
}
