#pragma once
// VRAM model of RAFT, used to pick a tile size that fits on the GPU.
//
// RAFT builds an all-pairs correlation volume between the two frames at 1/8
// resolution: (H/8 * W/8)^2 values, plus a 4-level pyramid (+1/3). That volume
// is ~90% of the peak memory, and it grows with the *square* of the pixel
// count: a 1080p pair needs ~2.9 GB in fp16, a UHD pair would need ~42 GB.
// When CUDA runs out of VRAM on Windows the driver silently spills into system
// RAM, which is what makes renders look "frozen". Tiling avoids that.
//
// Calibrated on an RTX 3060 12 GB with tools/benchmark_vram.py:
//     peak ≈ corr_volume + pixels * bytes_per_pixel

#include <cstddef>

#include "inference/RaftModel.h"

namespace raft::memory
{
    /// Estimated peak VRAM (bytes) to run RAFT on a w x h pair.
    std::size_t estimatePeakBytes(int width, int height, Precision precision);

    /// Largest square tile side (multiple of 64, >= kMinTileSize) whose
    /// estimated peak fits in `budgetBytes`.
    int largestTileFitting(std::size_t budgetBytes, Precision precision);

    /// VRAM we allow one inference to use: a fraction of what is free now
    /// (including memory LibTorch already caches for us).
    std::size_t currentBudgetBytes();

    constexpr int kMinTileSize = 128; // RAFT's 4-level pyramid needs >= 64 px
} // namespace raft::memory
