#include "inference/MemoryBudget.h"

#include "gpu/CudaDevice.h"

#include <algorithm>

namespace raft::memory
{
    namespace
    {
        // Measured overhead outside the correlation volume (encoders, GRU
        // state, upsampling), per input pixel.
        constexpr double kBytesPerPixelFp16 = 180.0;
        constexpr double kBytesPerPixelFp32 = 220.0;

        constexpr double kSafetyMargin = 1.15;       // allocator fragmentation
        constexpr double kUsableFreeFraction = 0.80; // leave room for Nuke itself
    } // namespace

    std::size_t estimatePeakBytes(int width, int height, Precision precision)
    {
        const bool half = precision == Precision::Float16;
        const double cells = double((width + 7) / 8) * double((height + 7) / 8);
        const double corrPyramid = cells * cells * (half ? 2.0 : 4.0) * (4.0 / 3.0);
        const double perPixel = double(width) * height * (half ? kBytesPerPixelFp16 : kBytesPerPixelFp32);
        return static_cast<std::size_t>((corrPyramid + perPixel) * kSafetyMargin);
    }

    int largestTileFitting(std::size_t budgetBytes, Precision precision)
    {
        int best = kMinTileSize;
        for (int side = kMinTileSize; side <= 8192; side += 64)
        {
            if (estimatePeakBytes(side, side, precision) > budgetBytes)
                break;
            best = side;
        }
        return best;
    }

    std::size_t currentBudgetBytes()
    {
        const std::size_t available = gpu::freeMemoryBytes() + gpu::reusableCachedBytes();
        return static_cast<std::size_t>(available * kUsableFreeFraction);
    }
} // namespace raft::memory
