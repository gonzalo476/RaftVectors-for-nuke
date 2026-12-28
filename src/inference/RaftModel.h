#pragma once
// Owns one TorchScript RAFT model on the GPU.
//
// The .pt files are produced by tools/export_raft.py from the original
// princeton-vl checkpoints. Contract of the scripted forward():
//
//     flow = model(image1, image2, iters, exclude1 = None, exclude2 = None)
//       image1, image2 : [N, 3, H, W] RGB in [0, 1], top-down rows, any H/W
//       flow           : [N, 2, H, W] float32, pixels, image1 -> image2
//                        channel 0 = dx (right +), channel 1 = dy (down +)
//       exclude1/2     : [N, 1, H, W] bool, pixels of each image to ignore: nothing
//                        is matched from/to them and they get the motion around them
//
// Models are shared process-wide (see acquire()) because Nuke may create
// many Op instances for the same node, and each copy would cost VRAM.

#include <filesystem>
#include <memory>
#include <mutex>

#include <torch/script.h>

namespace raft
{
    enum class Precision
    {
        Float32,
        Float16
    };

    class RaftModel
    {
    public:
        /// Returns a loaded model, reusing an existing one for the same
        /// file + precision. Throws std::runtime_error on failure.
        static std::shared_ptr<RaftModel> acquire(const std::filesystem::path &path, Precision precision);

        /// Runs inference. Images must already be on device() with dtype().
        /// An undefined exclusion mask means that nothing is excluded.
        torch::Tensor estimateFlow(const torch::Tensor &image1, const torch::Tensor &image2, int iterations,
                                   const torch::Tensor &exclude1 = {}, const torch::Tensor &exclude2 = {});

        torch::Device device() const { return device_; }
        torch::ScalarType dtype() const { return dtype_; }

        RaftModel(const std::filesystem::path &path, Precision precision);

    private:
        torch::jit::Module module_;
        torch::Device device_{torch::kCUDA, 0};
        torch::ScalarType dtype_ = torch::kFloat32;
        std::mutex runMutex_; // one inference at a time on the GPU
    };
} // namespace raft
