#include "gpu/CudaDevice.h"

#include "core/Log.h"
#include "core/TorchCompat.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/cuda.h>

#include <cstdio>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef RAFT_CUDART_DLL
#define RAFT_CUDART_DLL "cudart64_12.dll"
#endif
#ifndef RAFT_NUKE_VERSION
#define RAFT_NUKE_VERSION "17.1"
#endif

namespace raft::gpu
{
    namespace
    {
        // ── Tiny cross-platform dynamic loading helpers ──────────────────────
#ifdef _WIN32
        void *openLibrary(const char *name) { return reinterpret_cast<void *>(LoadLibraryA(name)); }
        void *findSymbol(void *lib, const char *name)
        {
            return reinterpret_cast<void *>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
        }
        constexpr const char *kDriverLib = "nvcuda.dll";
        constexpr const char *kRuntimeLib = RAFT_CUDART_DLL; // the one this Nuke ships
        constexpr const char *kTorchCudaLib = "torch_cuda.dll";
#else
        void *openLibrary(const char *name) { return dlopen(name, RTLD_NOW | RTLD_GLOBAL); }
        void *findSymbol(void *lib, const char *name) { return dlsym(lib, name); }
        constexpr const char *kDriverLib = "libcuda.so.1";
        constexpr const char *kRuntimeLib = "libcudart.so.12";
        constexpr const char *kTorchCudaLib = "libtorch_cuda.so";
#endif

        template <typename Fn>
        Fn loadFunction(void *lib, const char *name)
        {
            return lib ? reinterpret_cast<Fn>(findSymbol(lib, name)) : nullptr;
        }

        // CUDA driver API (subset). CUresult == 0 means success.
        using cuInit_t = int (*)(unsigned int);
        using cuDeviceGetName_t = int (*)(char *, int, int);
        using cuDeviceTotalMem_t = int (*)(std::size_t *, int);
        using cuDeviceGetAttribute_t = int (*)(int *, int, int);
        using cuDriverGetVersion_t = int (*)(int *);
        constexpr int kAttrComputeMajor = 75; // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        constexpr int kAttrComputeMinor = 76; // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR

        // CUDA runtime API (subset). cudaError_t == 0 means success.
        using cudaMemGetInfo_t = int (*)(std::size_t *, std::size_t *);

        DeviceInfo queryDevice()
        {
            DeviceInfo info;
            void *driver = openLibrary(kDriverLib);
            auto cuInit = loadFunction<cuInit_t>(driver, "cuInit");
            auto cuName = loadFunction<cuDeviceGetName_t>(driver, "cuDeviceGetName");
            auto cuMem = loadFunction<cuDeviceTotalMem_t>(driver, "cuDeviceTotalMem_v2");
            auto cuAttr = loadFunction<cuDeviceGetAttribute_t>(driver, "cuDeviceGetAttribute");
            auto cuVersion = loadFunction<cuDriverGetVersion_t>(driver, "cuDriverGetVersion");
            if (cuVersion)
                cuVersion(&info.driverCudaVersion); // works even without a GPU
            if (!cuInit || !cuName || !cuMem || !cuAttr || cuInit(0) != 0)
                return info;

            char name[256] = {};
            std::size_t total = 0;
            if (cuName(name, sizeof(name), 0) != 0 || cuMem(&total, 0) != 0)
                return info;

            info.found = true;
            info.name = name;
            info.totalGiB = static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0);
            cuAttr(&info.ccMajor, kAttrComputeMajor, 0);
            cuAttr(&info.ccMinor, kAttrComputeMinor, 0);
            return info;
        }
    } // namespace

    std::string DeviceInfo::computeCapability() const
    {
        return "sm_" + std::to_string(ccMajor) + std::to_string(ccMinor);
    }

    std::string DeviceInfo::driverCudaText() const
    {
        return std::to_string(driverCudaVersion / 1000) + "." + std::to_string((driverCudaVersion % 1000) / 10);
    }

    const DeviceInfo &deviceInfo()
    {
        static const DeviceInfo info = queryDevice();
        return info;
    }

    bool ensureTorchCuda(std::string &error)
    {
        const DeviceInfo &device = deviceInfo();
        if (device.driverCudaVersion == 0)
        {
            error = "NVIDIA driver not found (nvcuda.dll). Install the latest NVIDIA driver.";
            return false;
        }
        if (device.driverCudaVersion < kMinDriverCudaVersion)
        {
            error = "NVIDIA driver too old: it supports CUDA " + device.driverCudaText() +
                    ", Nuke " RAFT_NUKE_VERSION "'s LibTorch needs CUDA " + std::to_string(kMinDriverCudaVersion / 1000) +
                    " or newer. Update the NVIDIA driver.";
            return false;
        }
        if (!device.found)
        {
            error = "no NVIDIA CUDA GPU found";
            return false;
        }

        // torch_cuda registers the CUDA kernels when it is loaded. Nuke usually
        // loads it already; loading it again only bumps a reference count.
        static const bool loaded = openLibrary(kTorchCudaLib) != nullptr;
        if (!loaded)
        {
            error = std::string("could not load ") + kTorchCudaLib;
            return false;
        }
        if (!torch::cuda::is_available())
        {
            error = "no CUDA GPU available to LibTorch (driver missing or too old?)";
            return false;
        }
        return true;
    }

    std::size_t freeMemoryBytes()
    {
        static auto memGetInfo = loadFunction<cudaMemGetInfo_t>(openLibrary(kRuntimeLib), "cudaMemGetInfo");
        std::size_t freeBytes = 0, totalBytes = 0;
        if (!memGetInfo || memGetInfo(&freeBytes, &totalBytes) != 0)
            return 0;
        return freeBytes;
    }

    std::size_t reusableCachedBytes()
    {
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
        const auto idx = compat::kAggregateStat;
        const auto reserved = stats.reserved_bytes[idx].current;
        const auto allocated = stats.allocated_bytes[idx].current;
        return reserved > allocated ? static_cast<std::size_t>(reserved - allocated) : 0;
    }

    void releaseCachedMemory()
    {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
} // namespace raft::gpu
