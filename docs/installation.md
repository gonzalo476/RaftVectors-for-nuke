# Installation

## Requirements

| | |
|---|---|
| Nuke | **17.1** (tested on 17.1v2). Other Nuke versions need a rebuild (see [building.md](building.md)) |
| OS | Windows 10 / 11, 64-bit |
| GPU | NVIDIA with CUDA (GPU 0 is used) |
| Driver | Supports CUDA 12 or newer, i.e. driver 528 or newer. Latest is recommended |
| VRAM | 4 GB minimum, 8 GB+ recommended |

GPU support in detail:

| GPU family | Precision | Notes |
|---|---|---|
| RTX 20xx / 30xx / 40xx / 50xx, RTX A-series, Quadro RTX | fp16 | Recommended |
| GTX 16xx, GTX 10xx (Pascal) | fp32 (automatic) | Works, slower. fp16 is very slow on these cards, so the node ignores *half precision* |
| AMD, Intel, Apple | — | Not supported (CUDA only) |

Nothing else is needed: no CUDA Toolkit, Python or PyTorch. Every DLL that `RaftVectors.dll`
imports ships with Nuke (DDImage, LibTorch, CUDA runtime, MSVC runtime) or with Windows.

## Install with the installer

1. Download `RaftVectors-<version>-nuke17.1-win64.zip` from the Releases page.
2. Unzip it anywhere.
3. Double-click **`install.bat`**.

The installer:

- prints the detected GPU and driver, and warns if Nuke 17.1 is not found in `C:\Program Files`;
- copies the `RaftVectors` folder (DLL, models, `menu.py`) to `<home>\.nuke\RaftVectors`, where
  `<home>` is `%HOME%` if it is set (Nuke uses it) and otherwise `%USERPROFILE%`;
- creates `<home>\.nuke\init.py` if it does not exist, or appends
  `nuke.pluginAddPath("./RaftVectors")` to it. Nothing else in that file is touched, and running the
  installer twice does not add the line twice.

If Nuke is open, the loaded `RaftVectors.dll` cannot be overwritten. The installer renames it to
`RaftVectors.dll.old-<timestamp>` (Windows allows renaming a loaded DLL). Restart Nuke to use the new one.

Then start Nuke and use **Tab ▸ RaftVectors** or **Nodes ▸ Filter ▸ RaftVectors**.

## Uninstall

Double-click **`uninstall.bat`**. It removes `<home>\.nuke\RaftVectors` and only the
`nuke.pluginAddPath("./RaftVectors")` line from `init.py`.

## Manual / studio installation

The plugin is self-contained: the DLL looks for its models in a `models` folder next to itself.
Copy the `RaftVectors` folder anywhere and then either:

- add it to the `NUKE_PATH` environment variable, e.g. `NUKE_PATH=\\server\nuke\plugins\RaftVectors`, or
- add `nuke.pluginAddPath(r"<folder>")` to any `init.py` that Nuke runs.

The folder layout must stay like this:

```
RaftVectors/
├── RaftVectors.dll
├── menu.py                  adds Nodes ▸ Filter ▸ RaftVectors
└── models/
    ├── RAFT_things.pt
    ├── RAFT_sintel.pt
    ├── RAFT_kitti.pt
    └── RAFT_chairs.pt
```

## Paths with accents or non-ASCII characters

Nuke 17.1 cannot load **any** plugin from a folder whose path contains accents, `ñ` or other
non-ASCII characters. For example, its own startup script `_pathsetup.py` fails to decode the
path for a Windows user named `José`. This happens before any plugin is loaded, so it is a Nuke
limitation that the plugin cannot work around.

The installer detects this case, stops, and prints instructions. Use an ASCII folder instead:

1. Copy the `RaftVectors` folder to e.g. `C:\NukePlugins\RaftVectors`.
2. Set the Windows environment variable `NUKE_PATH=C:\NukePlugins\RaftVectors`.

Alternatively, set `HOME` to an ASCII folder such as `C:\NukeHome` and run `install.bat` again.

## Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| `RaftVectors needs a CUDA GPU: NVIDIA driver too old` | The driver supports a CUDA version below 12. Update the NVIDIA driver |
| `RaftVectors needs a CUDA GPU: NVIDIA driver not found` / `no NVIDIA CUDA GPU found` | No NVIDIA GPU or driver on this machine |
| `This GPU (sm_XX) is not supported by Nuke's LibTorch build` | The GPU is too old for the CUDA kernels in Nuke's LibTorch |
| `model file not found: …` | The `models` folder is not next to `RaftVectors.dll` |
| `Out of GPU memory` | Lower *process scale*, or turn off *auto tile size* and lower *max tile size*; close other GPU apps |
| The node does not appear in Nuke | Check that `.nuke\init.py` contains the `pluginAddPath` line, that it is Nuke 17.1, and that the path has no accents |
| `Unknown command RaftVectors` | The DLL could not be loaded. Most often this is the wrong Nuke version |
| Render seems frozen | Should not happen with auto tiling. Check that no other app is filling the VRAM (`nvidia-smi`) |

The node panel shows the GPU name, its VRAM, compute capability and the driver's CUDA version,
plus the plugin version at the bottom. Please include them when reporting an issue.
