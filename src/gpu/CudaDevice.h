#pragma once
// Everything the node needs to know about the CUDA GPU.
//
// Device name / memory / compute capability are read through the CUDA driver
// (nvcuda.dll) and free memory through the CUDA runtime that ships with Nuke
// (RAFT_CUDART_DLL: cudart64_12.dll in Nuke 17, cudart64_110.dll in Nuke 14). Both are loaded dynamically, so no CUDA Toolkit is
// needed to build or run the plugin.

#include <cstddef>
#include <string>

namespace raft::gpu
{
    struct DeviceInfo
    {
        bool found = false;
        std::string name = "no CUDA device";
        double totalGiB = 0.0;
        int ccMajor = 0;
        int ccMinor = 0;
        int driverCudaVersion = 0; ///< highest CUDA the driver supports, e.g. 12080 = 12.8

        std::string computeCapability() const; ///< e.g. "sm_86"
        std::string driverCudaText() const;    ///< e.g. "12.8"

        /// Turing (sm_75) and newer have fast fp16 tensor cores. Older cards
        /// (Pascal GTX 10xx: fp16 at 1/64 speed, Maxwell) are run in fp32.
        bool hasFastFp16() const { return ccMajor >= 7; }
    };

    /// The NVIDIA driver must support at least the CUDA major version of the
    /// LibTorch bundled with the target Nuke (from nuke_versions.json), e.g.
    /// 12000 for Nuke 17.x (CUDA 12.8, driver 528+), 11000 for Nuke 14.0 (CUDA 11.1).
#ifndef RAFT_MIN_DRIVER_CUDA
#define RAFT_MIN_DRIVER_CUDA 12000
#endif
    constexpr int kMinDriverCudaVersion = RAFT_MIN_DRIVER_CUDA;

    /// Queried once, on first use (CUDA device 0).
    const DeviceInfo &deviceInfo();

    /// Makes sure LibTorch's CUDA backend (torch_cuda.dll) is loaded and a GPU
    /// is usable. Returns false and fills `error` otherwise.
    bool ensureTorchCuda(std::string &error);

    /// Free VRAM right now, as reported by the driver (includes memory used by
    /// other applications). Returns 0 if it cannot be queried.
    std::size_t freeMemoryBytes();

    /// Bytes held by LibTorch's caching allocator but not used by tensors.
    /// They are free for *this process* even if the driver reports them used.
    std::size_t reusableCachedBytes();

    /// Returns cached-but-unused blocks to the driver so other GPU users
    /// (Nuke viewer, Blink nodes, other apps) can use them.
    void releaseCachedMemory();
} // namespace raft::gpu
