# Building from source

## Requirements

| | |
|---|---|
| Nuke | 17.1 installed (default `C:\Program Files\Nuke17.1v2`; override with `-DNuke_ROOT=...`) |
| Compiler | Visual Studio 2022 or newer with the **MSVC v143 14.44** toolset (see below) |
| CMake | 3.20+ (the one bundled with Visual Studio works); Ninja (also bundled) |
| Python | 3.11 or newer, 64-bit (only for the venv with LibTorch headers and the model export) |
| git, curl | For `download_checkpoints.ps1` |
| NVIDIA GPU | Only needed to run and test, not to build |

### Why the pip wheel?

Nuke ships LibTorch **DLLs** (2.7.1 + CUDA 12.8) but no headers or `.lib` import libraries.
The `torch==2.7.1+cu128` pip wheel has exactly the same version, with headers and import
libraries. The plugin is compiled against the wheel, and at runtime it binds to Nuke's DLLs.
`tools/check_nuke_abi.py` verifies that every imported symbol exists in Nuke's DLLs.

`FindNukeTorch.cmake` also needs `cuda_runtime` and `crt/host_defines.h` headers. Those come
from the `nvidia-cuda-runtime-cu12` and `nvidia-cuda-nvcc-cu12` wheels (12.8), so no CUDA
Toolkit is required.

### Why MSVC 14.44?

The plugin uses Nuke's `msvcp140.dll`. Building with a newer toolset than Nuke's runtime
can import functions that runtime does not have. `build.bat` selects `-vcvars_ver=14.44`. Install
"MSVC v143 - VS 2022 C++ x64/x86 build tools (v14.44)" from the Visual Studio Installer if
it is missing.

## Steps

```powershell
# 1. Python venv with torch 2.7.1+cu128 and the CUDA headers (tools\.venv, ~3 GB)
.\tools\setup_env.ps1

# 2. Original RAFT repo + checkpoints (third_party\), exported to models\RAFT_*.pt
.\tools\download_checkpoints.ps1

# 3. Build → build\RaftVectors.dll
.\build.bat

# 4. Optional: install into %USERPROFILE%\.nuke\RaftVectors
.\build.bat install
```

After `build.bat install`, add the folder to `%USERPROFILE%\.nuke\init.py` once:

```python
nuke.pluginAddPath("./RaftVectors")
```

`build.bat install` can run while Nuke is open. The loaded DLL is renamed to `.old` and the new
one is picked up on the next Nuke start.

### CMake options

| Option | Default | |
|---|---|---|
| `Nuke_ROOT` | `C:/Program Files/Nuke17.1v2` | Nuke installation (NDK headers + `DDImage.lib`) |
| `NUKE_TORCH_ROOT` | `tools/.venv/Lib/site-packages/torch` | LibTorch headers and import libs |
| `RAFT_VERBOSE_LOG` | `OFF` | Prints `[RaftVectors] …` debug messages to the console. **Never ship it** |
| `RAFT_INSTALL_DIR` | `%USERPROFILE%/.nuke/RaftVectors` | Target of `cmake --install` |

## Exporting the models manually

```powershell
.\tools\.venv\Scripts\python.exe tools\export_raft.py `
    --checkpoint third_party\raft_models_dl\models\raft-sintel.pth `
    --output models\RAFT_sintel.pt --verify
```

`--verify` runs the original RAFT implementation on the demo frames of the repository and
compares the two flows.

## Checking the ABI

```powershell
.\tools\check_abi.bat
```

This lists any symbol the DLL imports that Nuke's DLLs do not export. If one is listed, Nuke
would fail to load the plugin with "The specified procedure could not be found".

## Calibrating the VRAM model

```powershell
.\tools\.venv\Scripts\python.exe tools\benchmark_vram.py models\RAFT_things.pt
```

This prints peak memory and time per tile size, in fp16 and fp32. The constants in
`src/inference/MemoryBudget.cpp` come from this output.

## Making a release

1. Bump `kVersion` in `src/core/Version.h` and add an entry to `CHANGELOG.md`.
2. Run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1
   ```

   This builds a production DLL and fails if it contains console logging. It checks the four
   models, then writes two assets to `dist\` and prints their SHA256:
   - `RaftVectors-<version>-nuke17.1-win64-setup.exe` (~76 MB): the installer, built with
     [Inno Setup 6](https://jrsoftware.org/isinfo.php) from `packaging\installer\RaftVectors.iss`.
     Install Inno Setup or set `ISCC` to its `ISCC.exe`; `-SkipInstaller` builds only the zip;
   - `RaftVectors-<version>-nuke17.1-win64.zip` (~75 MB): the manual / studio package.
3. Upload both files to a GitHub Release (models are not stored in git).

### The installer

`packaging/installer/RaftVectors.iss` installs into
`{commoncf64}\Nuke\<NukeVersion>\plugins\RaftVectors`
(`C:\Program Files\Common Files\Nuke\17.1\plugins\RaftVectors`). Nuke scans that folder
recursively at startup (see `plugins\init.py` in the Nuke install and `nuke.pluginInstallLocation()`),
so the installer never edits `.nuke`. Notes for maintainers:

- **Never change `AppId`.** Windows uses it to upgrade an existing install in place.
- `NukeVersion` comes from `kBuiltForNuke` in `Version.h`. A build for another Nuke version
  installs side by side in its own version folder.
- The `[Code]` section handles the running-Nuke cases (renames a loaded DLL, asks to close Nuke
  before uninstalling), the NVIDIA/Nuke checks, and the optional removal of an older `.nuke` install.
- `/DTestBuild=<folder>` compiles a per-user test installer that installs into `<folder>` without
  admin rights. Use it to test install, upgrade, legacy cleanup and uninstall without touching
  `Program Files`, then point `NUKE_PATH` at `<folder>` to load it in headless Nuke.

The zip contains:

```
RaftVectors-<version>-nuke17.1-win64/
├── install.bat, uninstall.bat, install.ps1
├── README.txt            requirements, install, troubleshooting (English)
├── LEEME.txt             the same in Spanish
├── LICENSE.txt           MIT license of RaftVectors
├── LICENSE_RAFT.txt      BSD-3 notice required to redistribute RAFT
└── RaftVectors/
    ├── RaftVectors.dll, menu.py
    └── models/RAFT_things.pt, RAFT_sintel.pt, RAFT_kitti.pt, RAFT_chairs.pt
```

## Testing in headless Nuke

```powershell
& "C:\Program Files\Nuke17.1v2\Nuke17.1.exe" -t your_test.py
```

In `-t` mode, sample with `nuke.frame(n)` followed by
`nuke.sample(node, "smartvector_f01_v01.n_u", x, y, 1, 1)`. When the test needs a clean user
setup, set `HOME` to an empty ASCII folder; Nuke then reads `<HOME>\.nuke` instead of yours.

## Other Nuke versions / Linux

To support another Nuke version, install the pip wheel matching that version's LibTorch, set
`Nuke_ROOT`, rebuild and run the ABI check. The code is portable to Linux: `CudaDevice` and
`PluginPaths` have `dlopen`/`dladdr` paths. `FindNukeTorch.cmake` currently assumes the
Windows wheel layout.
