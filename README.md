# RaftVectors — RAFT smart vectors on the GPU for Nuke

A native C++ node for **Nuke 14.0 to 17.1** that generates Nuke smart vectors
(`smartvector_f01_v01` … `smartvector_f64_v01`, channels `n_u n_v p_u p_v`) with the
**RAFT** optical-flow network (Teed & Deng, ECCV 2020).

<p align="center">
  <img src="docs/images/node-panel.png" alt="RaftVectors node panel in Nuke: GPU information, Model, Colorspace, Process Scale, Iterations, half precision, Frame Distance, Matte, Matte Dilation, GPU memory and Export Write" width="485">
</p>

- Uses the **original** [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT) checkpoints,
  exported to TorchScript.
- Runs on the **LibTorch + CUDA that ships with Nuke**, so there is nothing else to install.
- Built so a **12 GB GPU never freezes**, even on UHD plates (see [GPU memory](docs/gpu-memory.md)).
- Output follows the **same convention as Nuke's SmartVector node**. It plugs straight into
  `VectorDistort`, `VectorCornerPin`, etc.

The node outputs **only** the vector layers (rgba is empty/black). Feed the plate to
VectorDistort through its `src` input.

---

## Why

RAFT builds an all-pairs correlation volume whose size grows with the **square** of the pixel
count. At 1080p in fp32 that is ~5.6 GB per frame pair, and at UHD it is ~84 GB. When CUDA runs out
of VRAM, the Windows driver silently spills to system RAM and the render looks frozen.
The usual workaround is Reformat down → RAFT → scale the vectors back up.

RaftVectors does that internally and adds more on top:

| | |
|---|---|
| **process scale** | RAFT runs at a lower resolution; vectors are rescaled (size *and* magnitude) to the input format |
| **fp16 end to end** | Including the correlation volume: half the VRAM, faster |
| **Automatic tiling** | A calibrated VRAM model picks the largest tile that fits in 80 % of the *free* VRAM of the GPU it runs on; whole frame if it fits |
| **OOM retry** | If memory still runs out, the cache is released and the tile size is halved |
| **Release VRAM** | Optionally returns memory to the driver after every frame (viewer, other GPU nodes) |
| **Matte input** | Keeps an object in front of your subject out of the vectors, with the same options as SmartVector |
| **SmartVector-exact convention** | `n`/`p` and the `f02 … f64` layers match Nuke's SmartVector, so VectorDistort does not drift |

---

## Requirements

| | |
|---|---|
| Nuke | **14.0**, **14.1**, **15.0**, **15.1**, **15.2**, **16.0**, **16.1**, **17.0** or **17.1**. Tested on 14.0v8 and 17.1v3; the other builds have [not been run in their Nuke yet](docs/building.md#nuke-versions). Each Nuke version has its own download, because the DLL links against that Nuke's DDImage and LibTorch |
| OS | Windows 10 / 11, 64-bit |
| GPU | NVIDIA with CUDA. RTX 20xx and newer run in fp16; GTX 10xx/16xx automatically run in fp32. With Nuke 14.0 to 15.0, RTX 40xx/50xx are untested; with Nuke 15.1 to 16.1, RTX 50xx (see [installation](docs/installation.md)). AMD/Intel/macOS are not supported |
| Driver | Nuke 17.x: supports CUDA 12 or newer (driver ≥ 528). Nuke 14.1 to 16.1: CUDA 11.8 or newer (driver ≥ 522). Nuke 14.0: CUDA 11.1 or newer (driver ≥ 456). The node panel shows the driver's CUDA version |
| VRAM | 4 GB minimum, 8 GB+ recommended. Less VRAM means smaller tiles (slower, same result) |

No CUDA Toolkit, Python or PyTorch is needed. Every DLL the plugin imports ships with Nuke or Windows.

## Installation

1. Download **`RaftVectors-<version>-nuke<your Nuke version>-win64-setup.exe`** from the
   [Releases](../../releases) page.
2. Run it and accept the administrator prompt.
3. Start Nuke and use **Tab ▸ RaftVectors** or **Nodes ▸ Filter ▸ RaftVectors**.

Like KeenTools, the installer puts the plugin in Nuke's third-party plugin folder for this
version, which Nuke scans by itself for every user. Nothing in `.nuke` or `init.py` needs to be configured:

```
C:\Program Files\Common Files\Nuke\<your Nuke version>\plugins\RaftVectors
```

Installers for different Nuke versions can be installed side by side.

Uninstall it from **Windows Settings ▸ Apps**. For studio setups (shared network folder,
`NUKE_PATH`), build the `.zip` with `tools\make_release.ps1`.
More details, including troubleshooting, are in [docs/installation.md](docs/installation.md).

## Usage

```
Read (plate) ──► RaftVectors ──► Write (EXR, 16-bit half, channels: all)
Roto / matte ──► RaftVectors.Matte   (optional)

Read (vectors EXR) ──► VectorDistort.vectors
Read (plate) ──────► VectorDistort.src
```

- **model**: `sintel` for people, cloth and motion blur (try it first for characters); `things` for general use.
- **process scale** 0.5 (default) is fast and stable. 1.0 gives more detail, and auto tiling keeps it inside VRAM.
- **max frame distance**: raise it, together with VectorDistort's *frame distance*, for long warps with less drift.
- **matte**: if something passes in front of what you are tracking, give its animated matte to the *Matte* input and
  choose *Matte Alpha*. RAFT ignores it and its area gets the motion of what surrounds it
  (see [Excluding objects with a matte](docs/smart-vectors.md#excluding-objects-with-a-matte)).
- Always pre-render the vectors (the **Create Write node** button sets one up). 16-bit half EXR is enough for vectors.

### Knobs

| Knob | Default | Description |
|---|---|---|
| model | things | Checkpoint: `sintel`, `things`, `kitti` (driving), `chairs` (synthetic pre-training only) |
| input colorspace | linear | RAFT was trained on sRGB; linear input is converted before inference |
| process scale | 0.5 | Resolution RAFT runs at; vectors are rescaled to the input format |
| iterations | 12 | Refinement steps (RAFT's default) |
| half precision | on | fp16: half the VRAM, faster (~0.007 px error). Ignored on pre-Turing GPUs |
| max frame distance | 1 frame | Also generates `f02 … fKK` like SmartVector. Match it in VectorDistort |
| matte | None | Areas excluded from the vectors: source alpha, or luminance/alpha of the *Matte* input. White = excluded; the *Inverted* options exclude black |
| matte dilation | 0 | Grows the excluded area, in input pixels. Raise it if the matte does not cover the whole object, its motion blur or its shadow |
| auto tile size | on | Largest tile that fits in 80 % of the free VRAM |
| max tile size / overlap | 1024 / 128 | Manual tiling, in processed pixels |
| release VRAM after each frame | on | Return cached memory to the driver after every frame |
| Create Write node | — | Adds an EXR Write with all channels for pre-rendering |

## Results (RTX 3060 12 GB, Nuke 17.1v2)

| Plate | process scale | Tiles | s/frame | Peak VRAM (whole GPU) |
|---|---|---|---|---|
| 1024×436 | 1.0 (fp16) | 1 | 0.34 | — |
| 3840×2160 | 0.5 (fp16) | 1 | 1.84 | — |
| 3840×2160 | 1.0 (fp16) | 3×2 auto | 5.18 | 5.5 GB (incl. 1.4 GB used by the system) |

Accuracy versus the original PyTorch RAFT is 0.0003 px (fp32) and 0.007 px (fp16), mean error.
VectorDistort drift is on par with Nuke's SmartVector. Full tables are in
[docs/smart-vectors.md](docs/smart-vectors.md) and [docs/gpu-memory.md](docs/gpu-memory.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/installation.md](docs/installation.md) | Installing, uninstalling, studio setups, troubleshooting |
| [docs/smart-vectors.md](docs/smart-vectors.md) | Smart vector convention, `fKK` layers, drift measurements |
| [docs/gpu-memory.md](docs/gpu-memory.md) | Why RAFT freezes, VRAM model, tiling, other GPUs |
| [docs/architecture.md](docs/architecture.md) | Source layout, data flow, design decisions |
| [docs/building.md](docs/building.md) | Building from source, exporting the models, ABI check, releases |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Building from source (short version)

```powershell
# One build per Nuke version; everything version-specific is in nuke_versions.json.
.\tools\setup_env.ps1 -Nuke 17.1              # venv with the torch wheel matching Nuke 17.1's LibTorch
.\tools\download_checkpoints.ps1 -Nuke 17.1   # original RAFT checkpoints → models\torch-2.7.1\RAFT_*.pt
.\tools\build.ps1 -Nuke 17.1                  # → build\nuke17.1\RaftVectors.dll (+ ABI check)
.\tools\make_release.ps1 -Nuke 14.0,17.1      # → dist\: zip + setup.exe per Nuke version
```

See [docs/building.md](docs/building.md) for requirements, adding a Nuke version and details.

## Limitations

- NVIDIA CUDA only, GPU 0 only. Windows only (the code is portable; the CMake setup assumes Windows wheels).
- Each binary is specific to one Nuke version. Versions not in the table above need an entry in
  `nuke_versions.json` and a rebuild against their DDImage and LibTorch. Nuke 13 and older are not supported.
- With tiling, motion larger than the tile overlap near seams loses accuracy. For large plates,
  `process scale` 0.5 is usually better than tiles at scale 1.
- `raft-small` is not supported (lower quality).
- VRAM calibration was done on an RTX 3060. The model is conservative, and the OOM retry covers the rest.

## License and credits

- RaftVectors source code: [MIT](LICENSE) © RaftVectors contributors.
- **RAFT** (network design and pretrained weights): Zachary Teed and Jia Deng,
  *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020.
  [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT), BSD 3-Clause. The exported `.pt`
  models are derived from those checkpoints. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Nuke, DDImage and the bundled LibTorch belong to their owners and are **not** included in
  this repository.

This project is not affiliated with or endorsed by Foundry or the RAFT authors.
