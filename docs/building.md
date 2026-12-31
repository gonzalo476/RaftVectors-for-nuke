# Building from source

RaftVectors is built once per supported Nuke minor version. Each Nuke ships its own LibTorch,
CUDA runtime and MSVC runtime, and the plugin must be compiled against exactly those.
Everything version-specific lives in **`nuke_versions.json`**, and every script takes `-Nuke <version>`.

## Nuke versions

| Nuke | LibTorch | CUDA | MSVC toolset | Status |
|---|---|---|---|---|
| 14.0 | 1.12.1 | 11.1 | 14.29 (VS 2019 v142) | Supported, tested on 14.0v8 |
| 14.1 | 1.12.1 | 11.8 | 14.29 | Builds, not yet tested in that Nuke |
| 15.0 | 1.12.1 ? | 11.8 | 14.29 | Builds, not yet tested in that Nuke. Foundry's list for 15.0 is offline, so its LibTorch is unconfirmed |
| 15.1, 15.2, 16.0, 16.1 | 2.1.1 | 11.8 | 14.29 | Builds, not yet tested in that Nuke |
| 17.0 | 2.7.1 | 12.8 | 14.29 (its runtime is older than 14.44) | Builds, not yet tested in that Nuke |
| 17.1 | 2.7.1 | 12.8 | 14.44 (VS 2022 v143) | Supported, tested on 17.1v3 |

"?" marks values not yet confirmed. Nuke 13 and older are not supported. Foundry lists each version's LibTorch/CUDA/compiler on its
"third-party libraries" pages; check them before adding an entry.

### Adding a Nuke version

1. Add an entry to `nuke_versions.json`. Copy the closest existing one and adjust it.
   - `torch`, `cuda`, `msvcToolset`, `cudartDll`, `minDriverCuda`: what that Nuke ships.
   - `pip`: a torch wheel with **the same LibTorch version**. The CUDA flavor of the wheel
     does not need to match, because only headers and import libraries are used.
   - `python`: an interpreter that can install that wheel. Old wheels need an old Python;
     the Python bundled with that Nuke usually works.
   - `installerAppId`: a **new** GUID. Never reuse or change a released one.
   - `release`: values for the packaged readmes (tested build, minimum driver, GPU notes).
2. Then run `setup_env`, `download_checkpoints` and `build` with `-Nuke <version>` (below).
   Nuke versions with the same LibTorch share `models\torch-<version>\`.
3. Test it in that Nuke (see [Testing in headless Nuke](#testing-in-headless-nuke)).

## Requirements

| | |
|---|---|
| Nuke | The version you build for, installed (resolved from `nukeRoot`; `NUKE_ROOT` overrides it). An NDK SDK folder is enough to compile, but then the ABI check cannot run |
| Compiler | Visual Studio 2022 with the MSVC toolset of each Nuke: **v143 14.44** (Nuke 17.1) and/or **v142 14.29** (the others). Install the missing ones from the Visual Studio Installer, under "Individual components" |
| CMake / Ninja | 3.20+; the ones bundled with Visual Studio work |
| Python | 64-bit, for the venvs (LibTorch headers and the model export). 3.11+ for Nuke 17.x; older ones use that Nuke's own Python |
| git, curl | For `download_checkpoints.ps1` |
| NVIDIA GPU | Only needed to run and test, not to build |

### Why the pip wheel?

Nuke ships LibTorch **DLLs** but no headers or `.lib` import libraries. The torch pip wheel with
the same version has both. The plugin is compiled against the wheel, and at runtime it binds to
Nuke's DLLs. `tools/check_nuke_abi.py` verifies that every imported symbol exists in Nuke's DLLs.

`FindNukeTorch.cmake` also needs the `cuda_runtime` and `crt/host_defines.h` headers. Those come
from the `nvidia-cuda-runtime-cu1x` and `nvidia-cuda-nvcc-cu1x` wheels, so no CUDA Toolkit is needed.

LibTorch API differences between versions are isolated in `src/core/TorchCompat.h`.

### Why a specific MSVC toolset?

The plugin uses Nuke's `msvcp140.dll`. Building with a newer toolset than Nuke's runtime can
import functions that runtime does not have. `tools/build.ps1` selects the toolset from
`nuke_versions.json` (`-vcvars_ver=<msvcToolset>`).

## Steps

```powershell
# 1. Python venv with the matching torch wheel and the CUDA headers (~3 GB)
#    17.1 -> tools\.venv     14.0 -> tools\.venv-torch1.12.1
powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1 -Nuke 17.1

# 2. Original RAFT repo + checkpoints (third_party\), exported with that torch
#    to models\torch-<torch>\RAFT_*.pt
powershell -ExecutionPolicy Bypass -File tools\download_checkpoints.ps1 -Nuke 17.1

# 3. Build -> build\nuke17.1\RaftVectors.dll, then the ABI check against that Nuke
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Nuke 17.1
```

`build.bat [version]` is a shortcut for step 3; it defaults to 17.1.
`build.ps1 -VerboseLog` builds a development DLL that prints `[RaftVectors] …` messages to the
console. Never ship that one: `make_release.ps1` refuses it.

To try a build in Nuke without the installer, add its folder to `NUKE_PATH`. The folder should
hold `RaftVectors.dll`, `nuke\menu.py` and a `models\` folder. `cmake --install build\nuke17.1`
assembles it in `build\nuke17.1\RaftVectors`.

### CMake options

`build.ps1` passes all of these from `nuke_versions.json`. They are listed here for manual builds.
Given only `RAFT_NUKE_VERSION` (or `PLUGIN_NUKE_VERSION`, the name Nuke SDK Vault uses), CMake reads
the other version-specific values from `nuke_versions.json` itself.

| Option | Default | |
|---|---|---|
| `Nuke_ROOT` | `C:/Program Files/Nuke17.1v2` | Nuke install or NDK SDK folder (headers + `DDImage.lib`) |
| `RAFT_NUKE_VERSION` | `17.1` | Must match the Nuke found in `Nuke_ROOT` |
| `RAFT_TORCH_VERSION` | `2.7.1` | LibTorch of that Nuke; selects `models/torch-<version>` |
| `RAFT_CUDART_DLL`, `RAFT_MIN_DRIVER_CUDA` | `cudart64_12.dll`, `12000` | CUDA runtime of that Nuke, and the driver it needs |
| `NUKE_TORCH_ROOT` | `tools/.venv/Lib/site-packages/torch` | LibTorch headers and import libs |
| `RAFT_VERBOSE_LOG` | `OFF` | Console debug messages. **Never ship it** |
| `RAFT_INSTALL_DIR` | `<build>/RaftVectors` | Target of `cmake --install` |

## Exporting the models manually

```powershell
.\tools\.venv\Scripts\python.exe tools\export_raft.py `
    --checkpoint third_party\raft_models_dl\models\raft-sintel.pth `
    --output models\torch-2.7.1\RAFT_sintel.pt --verify
```

Use the venv of the target Nuke: a TorchScript file must be exported with a torch version
that the Nuke's LibTorch can load. `--verify` runs the original RAFT implementation on the
repository's demo frames and compares the two flows.

## Checking the ABI

```powershell
.\tools\check_abi.bat 14.0
```

`build.ps1` already runs this after every build. It lists any symbol the DLL imports that Nuke's
DLLs do not export. If one is listed, Nuke would fail to load the plugin with "The specified
procedure could not be found".

## Calibrating the VRAM model

```powershell
.\tools\.venv\Scripts\python.exe tools\benchmark_vram.py models\torch-2.7.1\RAFT_things.pt
```

This prints peak memory and time per tile size, in fp16 and fp32. The constants in
`src/inference/MemoryBudget.cpp` come from this output.

## Making a release

1. Bump `kVersion` in `src/core/Version.h` and `version` in `plugin.json` (the build stops if they differ) and add an entry to `CHANGELOG.md`.
2. Run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1                 # every supported Nuke installed here
   powershell -ExecutionPolicy Bypass -File tools\make_release.ps1 -Nuke 14.0,17.1
   ```

   For each Nuke version, this builds a production DLL and fails if it contains console logging.
   It checks the four models, then writes two assets to `dist\` and prints their SHA256:
   - `RaftVectors-<version>-nuke<nuke>-win64-setup.exe` (~76 MB): the installer, built with
     [Inno Setup 6](https://jrsoftware.org/isinfo.php) from `packaging\installer\RaftVectors.iss`.
     Install Inno Setup or set `ISCC` to its `ISCC.exe`. `-SkipInstaller` builds only the zips,
     and `-SkipBuild` repackages the existing DLLs.
   - `RaftVectors-<version>-nuke<nuke>-win64.zip` (~75 MB): the manual / studio package.
3. Upload the files to a GitHub Release. Models are not stored in git.

The packaged `install.ps1`, `install.bat`, `README.txt` and `LEEME.txt` are templates. Their
`{NUKE}`, `{VERSION}`, `{CUDA}`, `{DRIVER}`, `{GPUS}`, `{TESTED_ON}` and `{GPU_NOTE_EN/ES}`
placeholders are filled from `Version.h` and `nuke_versions.json`.

### The installer

`packaging/installer/RaftVectors.iss` installs into
`{commoncf64}\Nuke\<NukeVersion>\plugins\RaftVectors`
(e.g. `C:\Program Files\Common Files\Nuke\14.0\plugins\RaftVectors`). Nuke scans that folder
recursively at startup (see `plugins\init.py` in the Nuke install and `nuke.pluginInstallLocation()`),
so the installer never edits `.nuke`. Notes for maintainers:

- `make_release.ps1` passes `/DAppVersion /DNukeVersion /DAppGuid /DCudaVersion /DStageDir /DOutputDir`.
- **One `AppId` per Nuke version** (`installerAppId` in `nuke_versions.json`), so installs for
  different Nuke versions live side by side and each upgrades in place. Never change a released one.
- The `[Code]` section handles the running-Nuke cases (renames a loaded DLL, asks to close Nuke
  before uninstalling), the NVIDIA/Nuke checks, and the optional removal of an older `.nuke` install.
- `/DTestBuild=<folder>` compiles a per-user test installer that installs into `<folder>` without
  admin rights. Use it to test install, upgrade, legacy cleanup and uninstall without touching
  `Program Files`, then point `NUKE_PATH` at `<folder>` to load it in headless Nuke.

The zip contains:

```
RaftVectors-<version>-nuke<nuke>-win64/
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

Render through a `Write` node and compare the EXRs. That is the production path, and it works
the same in every Nuke version:

```python
# test.py — run with:  & "C:\Program Files\Nuke14.0v8\Nuke14.0.exe" -t test.py
import nuke
read = nuke.nodes.Read(file="C:/frames/plate.####.png", first=16, last=25)
rv = nuke.createNode("RaftVectors", inpanel=False)
rv.setInput(0, read)
w = nuke.nodes.Write(inputs=[rv], file="C:/out/vec.####.exr", file_type="exr", channels="all")
nuke.execute(w, 16, 25)
```

Do not use `nuke.sample()` on the RaftVectors node in `-t` mode. In Nuke 14 it does not
request the input frames at t±K, so the node sees the current frame everywhere and outputs
zero vectors. Sampling a `Read` of the rendered EXRs is fine.

Set `HOME` to an empty ASCII folder for a clean user setup: Nuke then reads `<HOME>\.nuke`
instead of yours. Plugins built for another Nuke version in your own `.nuke` can stop Nuke
from starting.

## Linux

The code is portable: `CudaDevice` and `PluginPaths` have `dlopen`/`dladdr` paths.
`FindNukeTorch.cmake` and the PowerShell scripts currently assume Windows.
