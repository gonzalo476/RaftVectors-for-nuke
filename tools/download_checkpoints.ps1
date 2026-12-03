# Downloads the original RAFT repository and checkpoints (princeton-vl/RAFT)
# and exports every large-model checkpoint to models/RAFT_<variant>.pt.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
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

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
foreach ($v in "things", "sintel", "kitti", "chairs") {
    & $py "$PSScriptRoot\export_raft.py" --checkpoint "$third\raft_models_dl\models\raft-$v.pth" --output "$root\models\RAFT_$v.pt"
}
