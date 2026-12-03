# Creates tools/.venv with the exact LibTorch version Nuke 17.1 ships
# (2.7.1 + CUDA 12.8). Used to export the models and to compile the plugin.
$ErrorActionPreference = "Stop"
$venv = Join-Path $PSScriptRoot ".venv"
python -m venv $venv
& "$venv\Scripts\python.exe" -m pip install --upgrade pip
& "$venv\Scripts\python.exe" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& "$venv\Scripts\python.exe" -m pip install "nvidia-cuda-runtime-cu12==12.8.*" "nvidia-cuda-nvcc-cu12==12.8.*" numpy pillow
