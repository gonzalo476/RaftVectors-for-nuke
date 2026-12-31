# Installation

## Requirements

| | |
|---|---|
| Nuke | 14.0 to 17.1. Tested on 14.0v8 and 17.1v3; the builds for 14.1, 15.0, 15.1, 15.2, 16.0, 16.1 and 17.0 have not been run in their Nuke yet (see [building.md](building.md#nuke-versions)). Download the build for your Nuke version |
| OS | Windows 10 / 11, 64-bit |
| GPU | NVIDIA with CUDA (GPU 0 is used) |
| Driver | Nuke 17.x: supports CUDA 12 or newer (driver 528+). Nuke 14.1 to 16.1: CUDA 11.8 or newer (driver 522+). Nuke 14.0: CUDA 11.1 or newer (driver 456+). Latest is recommended |
| VRAM | 4 GB minimum, 8 GB+ recommended |

GPU support in detail:

| GPU family | Precision | Notes |
|---|---|---|
| RTX 20xx / 30xx / 40xx / 50xx, RTX A-series, Quadro RTX | fp16 | Recommended |
| RTX 40xx / 50xx with **Nuke 14.0 to 15.0**, RTX 50xx with **Nuke 15.1 to 16.1** | fp16 | Untested. The LibTorch of those Nukes (CUDA 11) predates these GPUs, so the driver compiles its kernels on the first render, which can take several minutes |
| GTX 16xx, GTX 10xx (Pascal) | fp32 (automatic) | Works, slower. fp16 is very slow on these cards, so the node ignores *half precision* |
| AMD, Intel, Apple | — | Not supported (CUDA only) |

Nothing else is needed: no CUDA Toolkit, Python or PyTorch. Every DLL that `RaftVectors.dll`
imports ships with Nuke (DDImage, LibTorch, CUDA runtime, MSVC runtime) or with Windows.

There are two kinds of package per Nuke version (`<nuke>` is e.g. `17.1`). The [releases](../../../releases)
have the setup.exe; the .zip is built with `tools\make_release.ps1`:

| Asset | For |
|---|---|
| `RaftVectors-<version>-nuke<nuke>-win64-setup.exe` | **Artists (recommended).** Installs for every user of the machine; nothing to configure |
| `RaftVectors-<version>-nuke<nuke>-win64.zip` | Studios / manual setups (`NUKE_PATH`, shared folders), or machines without admin rights |

## Install with the setup.exe (recommended)

1. Download `RaftVectors-<version>-nuke<nuke>-win64-setup.exe`.
2. Run it (English or Spanish) and accept the administrator (UAC) prompt.
3. Start Nuke and use **Tab ▸ RaftVectors** or **Nodes ▸ Filter ▸ RaftVectors**.

### Where it installs, and why nothing in `.nuke` is touched

Nuke has two kinds of plugin folders:

| Folder | Scanned how | Used by |
|---|---|---|
| `%USERPROFILE%\.nuke` (per user) | Only `.nuke` itself; subfolders need `nuke.pluginAddPath` in `init.py` | The `.zip` / `install.bat` |
| `C:\Program Files\Common Files\Nuke\<version>\plugins` (all users, per Nuke version) | **Recursively**: Nuke's own `plugins\init.py` adds every subfolder of `nuke.pluginInstallLocation()` to the plugin path | The setup.exe, KeenTools |

The setup.exe installs into the second one:

```
C:\Program Files\Common Files\Nuke\<nuke>\plugins\RaftVectors\
├── RaftVectors.dll, menu.py, models\
├── README.txt, LEEME.txt, LICENSE.txt, LICENSE_RAFT.txt
└── unins000.exe                (Windows Settings ▸ Apps ▸ RaftVectors … ▸ Uninstall)
```

Because the folder is per Nuke version, other Nuke versions on the same machine never
load this build, and the installers for different Nuke versions live side by side. The path is always ASCII, so it also works for Windows users with accents in
their name (see below). Writing to `Program Files` is why the installer asks for administrator rights.

The installer also:

- warns if that Nuke version is not found in `C:\Program Files`, or if there is no NVIDIA driver
  (`nvcuda.dll`), and lets you continue anyway;
- offers to remove an older per-user install (`.nuke\RaftVectors`, from the zip's `install.bat`)
  together with its `nuke.pluginAddPath("./RaftVectors")` line in `init.py`. Every other line
  of `init.py` is kept byte for byte. This avoids loading two copies;
- can run while Nuke is open: the loaded DLL is renamed to `RaftVectors.dll.old-<timestamp>`
  (Windows allows renaming a loaded DLL). It is deleted on the next update or uninstall.
  Restart Nuke to load the new version.

Upgrading is just running a newer setup.exe; it replaces the previous version in place.

Silent install for deployment: `RaftVectors-…-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART`
(add `/TASKS=removelegacy` to also remove a `.nuke` install).

> The setup.exe is not code-signed, so Windows SmartScreen may say "Windows protected your PC".
> Click **More info ▸ Run anyway**.

### Uninstall

Use **Windows Settings ▸ Apps ▸ RaftVectors <version> (Nuke <nuke>) ▸ Uninstall**. Close Nuke first:
the uninstaller asks you to.

## Install with the zip (per user, no admin)

1. Download `RaftVectors-<version>-nuke<nuke>-win64.zip` and unzip it anywhere.
2. Double-click **`install.bat`**.

`install.bat`:

- prints the detected GPU and driver, and warns if that Nuke version is not found in `C:\Program Files`;
- stops if the setup.exe version is already installed (two copies would be loaded);
- copies the `RaftVectors` folder (DLL, models, `menu.py`) to `<home>\.nuke\RaftVectors`, where
  `<home>` is `%HOME%` if it is set (Nuke uses it) and otherwise `%USERPROFILE%`;
- creates `<home>\.nuke\init.py` if it does not exist, or appends
  `nuke.pluginAddPath("./RaftVectors")` to it. Nothing else in that file is touched, and running it
  twice does not add the line twice.

If Nuke is open, the loaded DLL is renamed aside just like the setup.exe does.
`uninstall.bat` removes `<home>\.nuke\RaftVectors` and only that line from `init.py`.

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

Nuke (seen in 14.0 and 17.1) cannot load **any** plugin from a folder whose path contains accents, `ñ` or other
non-ASCII characters. For example, its own startup script `_pathsetup.py` fails to decode the
path for a Windows user named `José`. This happens before any plugin is loaded, so it is a Nuke
limitation that the plugin cannot work around.

The **setup.exe is not affected**: it installs under `C:\Program Files\Common Files`, which is
always ASCII.

The zip's `install.bat` detects this case, stops, and prints instructions. Either use the
setup.exe, or use an ASCII folder:

1. Copy the `RaftVectors` folder to e.g. `C:\NukePlugins\RaftVectors`.
2. Set the Windows environment variable `NUKE_PATH=C:\NukePlugins\RaftVectors`.

## Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| `RaftVectors needs a CUDA GPU: NVIDIA driver too old` | The driver supports a CUDA version below what that Nuke needs (12 for Nuke 17.x, 11.8 for Nuke 14.1 to 16.1, 11.1 for Nuke 14.0). Update the NVIDIA driver |
| `RaftVectors needs a CUDA GPU: NVIDIA driver not found` / `no NVIDIA CUDA GPU found` | No NVIDIA GPU or driver on this machine |
| `This GPU (sm_XX) is not supported by Nuke's LibTorch build` | The GPU is too old for the CUDA kernels in Nuke's LibTorch |
| `model file not found: …` | The `models` folder is not next to `RaftVectors.dll` |
| `Out of GPU memory` | Lower *process scale*, or turn off *auto tile size* and lower *max tile size*; close other GPU apps |
| The node does not appear in Nuke | Check that the download matches your Nuke version. setup.exe: check that `C:\Program Files\Common Files\Nuke\<nuke>\plugins\RaftVectors\RaftVectors.dll` exists. zip: check the `pluginAddPath` line in `.nuke\init.py` and that the path has no accents |
| `Unknown command RaftVectors` | The DLL could not be loaded. Most often this is the wrong Nuke version |
| First render on an RTX 40xx/50xx in Nuke 14.0 takes minutes | The driver is compiling CUDA kernels for that GPU (see above). Later renders are fast |
| Render seems frozen | Should not happen with auto tiling. Check that no other app is filling the VRAM (`nvidia-smi`) |

The node panel shows the GPU name, its VRAM, compute capability and the driver's CUDA version,
plus the plugin version at the bottom. Please include them when reporting an issue.
