#include "inference/HoleFill.h"

#include <algorithm>

namespace F = torch::nn::functional;

namespace raft
{
    namespace
    {
        constexpr int kCoarsestSide = 4;       // stop halving at this size
        constexpr int kCoarsestIterations = 64; // solves the coarsest level completely
        constexpr int kIterations = 16;        // per level; coarser levels did the long-range work

        // Jacobi iterations: every hole pixel becomes the mean of its 4 neighbours.
        // Replicated borders let the fill reach the edges of the frame.
        torch::Tensor relax(const torch::Tensor &values, const torch::Tensor &hole, torch::Tensor x, int iterations)
        {
            const int64_t h = x.size(2), w = x.size(3);
            for (int i = 0; i < iterations; ++i)
            {
                const torch::Tensor p = F::pad(x, F::PadFuncOptions({1, 1, 1, 1}).mode(torch::kReplicate));
                const torch::Tensor rows = p.slice(3, 1, w + 1);
                const torch::Tensor cols = p.slice(2, 1, h + 1);
                const torch::Tensor mean = (rows.slice(2, 0, h) + rows.slice(2, 2, h + 2) +
                                            cols.slice(3, 0, w) + cols.slice(3, 2, w + 2)) * 0.25;
                x = torch::where(hole, mean, values);
            }
            return x;
        }

        torch::Tensor halve(const torch::Tensor &x)
        {
            return F::avg_pool2d(x, F::AvgPool2dFuncOptions(2).stride(2).ceil_mode(true).count_include_pad(false));
        }

        torch::Tensor fillLevel(const torch::Tensor &values, const torch::Tensor &hole)
        {
            const torch::Tensor weight = hole.logical_not().to(values.dtype());
            const torch::Tensor known = values * weight;

            if (std::min(values.size(2), values.size(3)) <= kCoarsestSide)
            {
                const torch::Tensor mean = known.sum({2, 3}, true) / weight.sum({2, 3}, true).clamp_min(1.0);
                return relax(values, hole, torch::where(hole, mean, values), kCoarsestIterations);
            }

            // Average of the known pixels at half resolution, filled recursively.
            const torch::Tensor coarseWeight = halve(weight);
            const torch::Tensor coarse = fillLevel(halve(known) / coarseWeight.clamp_min(1e-6), coarseWeight <= 0.0);

            const torch::Tensor guess = F::interpolate(coarse, F::InterpolateFuncOptions()
                                                                   .size(std::vector<int64_t>{values.size(2), values.size(3)})
                                                                   .mode(torch::kBilinear)
                                                                   .align_corners(false));
            return relax(values, hole, torch::where(hole, guess, values), kIterations);
        }
    } // namespace

    torch::Tensor fillHoles(const torch::Tensor &values, const torch::Tensor &hole)
    {
        return hole.any().item<bool>() ? fillLevel(values, hole) : values;
    }
} // namespace raft
