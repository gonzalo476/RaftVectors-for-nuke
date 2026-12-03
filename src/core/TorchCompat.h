#pragma once
// The only LibTorch API differences between the Nuke versions we support.
// Every Nuke minor version ships its own LibTorch (nuke_versions.json):
//   Nuke 14.0         LibTorch 1.12.1
//   Nuke 15.1 - 16.x  LibTorch 2.1.1
//   Nuke 17.x         LibTorch 2.7.1
// Keep version checks here so the rest of the code reads the same everywhere.

#include <torch/version.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/util/Exception.h>

namespace raft::compat
{
#if TORCH_VERSION_MAJOR >= 2
    /// Thrown by the CUDA caching allocator when the GPU is out of memory.
    using OutOfMemoryError = c10::OutOfMemoryError;
#else
    using OutOfMemoryError = c10::CUDAOutOfMemoryError;
#endif

    /// Index of StatType::AGGREGATE in the allocator's per-pool statistics.
    /// The enum moved namespaces across LibTorch versions but AGGREGATE has
    /// always been its first value.
    constexpr std::size_t kAggregateStat = 0;
} // namespace raft::compat
