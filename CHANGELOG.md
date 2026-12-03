# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/); the version lives in `src/core/Version.h`.

## [1.0.0] - 2026-12-02

First public release, for Nuke 14.0 and Nuke 17.1 on Windows (one build per Nuke version).

### Added
- `RaftVectors` node that generates `smartvector_f01_v01` … `smartvector_f64_v01` with RAFT on
  the GPU, using the LibTorch + CUDA bundled with Nuke.
- Models exported from the original princeton-vl checkpoints: `things`, `sintel`, `kitti`, `chairs`.
- *process scale*, fp16 inference (including the correlation volume), automatic tiling from the
  free VRAM, retry with half-size tiles on out-of-memory, optional VRAM release after each frame.
- Smart vector convention and `fKK` layers identical to Nuke's SmartVector (verified against it).
- Output contains only the vector layers.
- Panel shows the GPU, VRAM, compute capability, driver CUDA version and plugin version.
- Automatic fp32 on GPUs without fast fp16 (pre-Turing).
- Clear errors for a missing/old driver, an unsupported GPU and missing models.
- Windows installer (`setup.exe`, Inno Setup, English/Spanish) that installs into Nuke's
  `Common Files/Nuke/<version>/plugins` folder for all users, with nothing to configure in `.nuke`.
  It upgrades in place, works while Nuke is open, and offers to remove an older `.nuke` install.
- Zip package for manual/studio installs with `install.bat`/`uninstall.bat` and English/Spanish readmes.
- Multi-version build: `nuke_versions.json` describes each supported Nuke (LibTorch, CUDA, MSVC
  toolset, installer AppId), and `tools/build.ps1`, `setup_env.ps1`, `download_checkpoints.ps1`
  and `make_release.ps1` take `-Nuke <version>`. Nuke 14.0 builds against LibTorch 1.12.1 / CUDA 11.1.
