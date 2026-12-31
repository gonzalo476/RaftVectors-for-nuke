# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/); the version lives in `src/core/Version.h`.

## [Unreleased]

### Added
- Builds for Nuke 14.1, 15.0, 15.1, 15.2, 16.0, 16.1 and 17.0, added to the 1.2.0 release on
  2026-12-30. The plugin's code is the same as in 1.2.0. They have not been run in their Nuke yet,
  and the LibTorch version of Nuke 15.0 is unconfirmed.
- `plugin.json` (name and version), so Nuke SDK Vault can build the plugin and its installers.

### Changed
- CMake reads the LibTorch, CUDA and driver values of each Nuke from `nuke_versions.json`, and stops
  if the LibTorch headers, the models or the version in `plugin.json` do not match.

## [1.2.0] - 2026-12-22

### Changed
- The matte now also works inside RAFT: excluded pixels are never matched and the network does not
  see them, instead of only replacing their vectors afterwards. Vectors stay clean right up to the
  edge of the matte, and the *Inverted* options isolate thin, fast objects correctly.
  Results without a matte are identical to 1.1.0.
- *matte dilation* defaults to 0 (was 16), because it is no longer needed in most cases.
- The exported models take two optional exclusion masks. The weights are unchanged, but the 1.2.0
  DLL needs the 1.2.0 models.

## [1.1.0] - 2026-12-22

### Added
- Optional *Matte* input and *matte* knob with SmartVector's options (source alpha, matte luminance
  or alpha, and their inverted versions), to keep objects in front of the subject out of the vectors.
  Excluded vectors are replaced with a smooth continuation of the ones around them.
- *matte dilation* knob.

### Fixed
- `tools/build.ps1` kept using the old Nuke folder after a Nuke update (17.1v2 → 17.1v3).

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
