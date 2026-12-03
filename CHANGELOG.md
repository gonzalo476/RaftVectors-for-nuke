# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/); the version lives in `src/core/Version.h`.

## [1.0.0] - 2026-12-02

First public release, for Nuke 17.1 on Windows.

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
- Release script, installer/uninstaller and English/Spanish readmes for the release zip.
