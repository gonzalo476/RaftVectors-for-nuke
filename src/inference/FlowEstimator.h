#pragma once
// The full "frames in -> smart vectors out" pipeline, independent of Nuke.
//
// Smart vector convention (matches Nuke's SmartVector node, verified with a
// synthetic moving pattern). For a frame distance K, at frame t and pixel x:
//
//   n = -flow(t -> t-K)   motion that brought the pixel from t-K to t
//   p = -flow(t -> t+K)   minus the motion from t to t+K
//
// so the pixel was at x - n in frame t-K and will be at x - p in frame t+K.
// (u right +, v up +, in full-resolution pixels.)
//
// Pipeline for each requested distance K:
//
//   current, frame t-K, frame t+K (CPU, full res)
//        │  upload to GPU, linear -> sRGB, resize by processScale
//        ▼
//   RAFT(t -> t-K), RAFT(t -> t+K)     tiled when the pair does not fit in VRAM;
//        │                              ignores the pixels excluded by the matte
//        │  replace the vectors of excluded pixels with a fill from around them
//        │  resize to full res, multiply vectors by 1/processScale,
//        │  flip dy (Nuke +v is up), negate
//        ▼
//   [n_u, n_v, p_u, p_v] for each K   (CPU, full res)
//
// Matte (optional): pixels to keep out of the vectors, typically an object in
// front of the one being tracked, or everything except the object of interest.
// It acts twice:
//   1. Inside RAFT: excluded pixels are never matched, in either frame, and the
//      network does not see their content. Without this, RAFT follows the
//      excluded object and also spoils the vectors around it.
//   2. On the result: the vectors are discarded where the pixel is excluded at
//      t, or lands on an excluded pixel at t±K (it gets covered), and are
//      interpolated from the surrounding ones (see HoleFill). Nothing in the
//      frame pair shows the real motion there, so a smooth one is safest.
// Painting the object out of the image before RAFT was tested instead of 1 and
// is worse: RAFT tracks the moving hole.
//
// All tensors here are top-down (row 0 = top of the image); conversion to
// Nuke's bottom-up rows happens in nuke/ImageTensor.

#include <functional>
#include <map>
#include <memory>
#include <vector>

#include <torch/torch.h>

#include "inference/RaftModel.h"

namespace raft
{
    struct FlowSettings
    {
        float processScale = 0.5f; ///< resolution RAFT runs at (1 = full)
        int iterations = 12;       ///< GRU refinement steps
        bool inputIsLinear = true; ///< convert linear -> sRGB (RAFT was trained on sRGB)
        bool autoTileSize = true;  ///< pick tile size from free VRAM
        int maxTileSize = 1024;    ///< used when autoTileSize is false (processed px)
        int tileOverlap = 128;     ///< processed px shared by neighbour tiles
        int matteDilation = 0;     ///< full-res px the matte grows before it is used
    };

    /// RGB frames as [1, 3, H, W] float32 CPU tensors, all the same size.
    /// `neighbours` is keyed by frame offset (-K / +K); a missing key means the
    /// frame is outside the clip and its vectors are 0.
    struct FrameSet
    {
        torch::Tensor current;
        std::map<int, torch::Tensor> neighbours;

        /// Mattes as [1, 1, H, W] float32 CPU, > 0 = exclude. Undefined / missing = none.
        torch::Tensor currentMatte;
        std::map<int, torch::Tensor> neighbourMattes;
    };

    using AbortCheck = std::function<bool()>;

    class FlowEstimator
    {
    public:
        FlowEstimator(std::shared_ptr<RaftModel> model, FlowSettings settings);

        /// Returns [4 * distances.size(), H, W] float32 CPU: for each distance
        /// K (in order) n_u, n_v, p_u, p_v. Undefined tensor if aborted.
        torch::Tensor computeSmartVectors(const FrameSet &frames, const std::vector<int> &distances,
                                          const AbortCheck &aborted);

    private:
        /// One image of a pair, at processing resolution on the GPU.
        struct ProcessedFrame
        {
            torch::Tensor image;    ///< [1, 3, h, w], model dtype
            torch::Tensor excluded; ///< [1, 1, h, w] bool; undefined = nothing excluded
        };

        torch::Tensor vectorsTowards(const ProcessedFrame &current, const FrameSet &frames, int offset,
                                     const AbortCheck &aborted);
        ProcessedFrame prepareFrame(const torch::Tensor &rgb, const torch::Tensor &matte) const;
        torch::Tensor prepareImage(const torch::Tensor &rgb) const;
        torch::Tensor prepareMatte(const torch::Tensor &matte, int width, int height) const;
        static torch::Tensor discardExcluded(const torch::Tensor &flow, const torch::Tensor &excludedNow,
                                             const torch::Tensor &excludedThen);
        torch::Tensor estimatePair(const ProcessedFrame &from, const ProcessedFrame &to,
                                   const AbortCheck &aborted);
        torch::Tensor estimateTiled(const ProcessedFrame &from, const ProcessedFrame &to,
                                    int tileSize, const AbortCheck &aborted);
        int chooseTileSize(int width, int height) const;
        torch::Tensor toNukeFlow(const torch::Tensor &flow) const;

        std::shared_ptr<RaftModel> model_;
        FlowSettings settings_;
        int fullWidth_ = 0;
        int fullHeight_ = 0;
    };
} // namespace raft
