#include "inference/RaftModel.h"

#include "core/Log.h"
#include "core/PluginPaths.h"

#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>

#include <torch/csrc/jit/runtime/graph_executor.h>

namespace raft
{
    std::shared_ptr<RaftModel> RaftModel::acquire(const std::filesystem::path &path, Precision precision)
    {
        static std::mutex registryMutex;
        static std::map<std::pair<std::filesystem::path, Precision>, std::shared_ptr<RaftModel>> registry;

        std::lock_guard<std::mutex> lock(registryMutex);
        auto &slot = registry[{path, precision}];
        if (!slot)
            slot = std::make_shared<RaftModel>(path, precision);
        return slot;
    }

    RaftModel::RaftModel(const std::filesystem::path &path, Precision precision)
    {
        // Opened through a wide path and handed to LibTorch as a stream:
        // torch::jit::load(std::string) would break on non-ASCII folders.
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("model file not found: " + paths::toDisplayString(path) +
                                     " (the 'models' folder must sit next to RaftVectors.dll)");

        // Tile sizes change from frame to frame; the profiling executor would
        // re-specialise the graph for every new shape. Plain execution is
        // just as fast for a conv network and avoids those hitches.
        torch::jit::setGraphExecutorOptimize(false);

        dtype_ = (precision == Precision::Float16) ? torch::kHalf : torch::kFloat32;
        module_ = torch::jit::load(file, device_);
        module_.eval();
        module_.to(dtype_);

        log::info("loaded ", paths::toDisplayString(path), " on CUDA:0 (",
                  precision == Precision::Float16 ? "fp16" : "fp32", ")");
    }

    torch::Tensor RaftModel::estimateFlow(const torch::Tensor &image1, const torch::Tensor &image2,
                                          int iterations, const torch::Tensor &exclude1,
                                          const torch::Tensor &exclude2)
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        c10::InferenceMode inferenceMode;
        const auto optional = [](const torch::Tensor &t) { return t.defined() ? c10::IValue(t) : c10::IValue(); };
        return module_.forward({image1, image2, iterations, optional(exclude1), optional(exclude2)}).toTensor();
    }
} // namespace raft
