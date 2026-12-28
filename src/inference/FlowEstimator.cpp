#include "inference/FlowEstimator.h"

#include "core/Log.h"
#include "core/TorchCompat.h"
#include "gpu/CudaDevice.h"
#include "inference/HoleFill.h"
#include "inference/MemoryBudget.h"
#include "inference/TileGrid.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace F = torch::nn::functional;

namespace raft
{
    namespace
    {
        // Matte values above this are excluded: low enough to catch soft and
        // motion-blurred edges, high enough to ignore matte noise.
        constexpr double kMatteThreshold = 0.1;

        torch::Tensor linearToSrgb(const torch::Tensor &x)
        {
            const torch::Tensor c = x.clamp(0.0, 1.0);
            return torch::where(c <= 0.0031308, c * 12.92, 1.055 * c.pow(1.0 / 2.4) - 0.055);
        }

        torch::Tensor resize(const torch::Tensor &x, int width, int height, bool antialias)
        {
            return F::interpolate(x, F::InterpolateFuncOptions()
                                         .size(std::vector<int64_t>{height, width})
                                         .mode(torch::kBilinear)
                                         .align_corners(false)
                                         .antialias(antialias));
        }
    } // namespace

    FlowEstimator::FlowEstimator(std::shared_ptr<RaftModel> model, FlowSettings settings)
        : model_(std::move(model)), settings_(settings)
    {
    }

    torch::Tensor FlowEstimator::computeSmartVectors(const FrameSet &frames, const std::vector<int> &distances,
                                                     const AbortCheck &aborted)
    {
        fullHeight_ = int(frames.current.size(2));
        fullWidth_ = int(frames.current.size(3));
        const ProcessedFrame current = prepareFrame(frames.current, frames.currentMatte);

        std::vector<torch::Tensor> layers;
        for (int k : distances)
        {
            const torch::Tensor n = vectorsTowards(current, frames, -k, aborted);
            const torch::Tensor p = vectorsTowards(current, frames, +k, aborted);
            if (!n.defined() || !p.defined())
                return {};
            layers.push_back(n);
            layers.push_back(p);
        }
        return torch::cat(layers, 0).contiguous();
    }

    // Smart vector towards the frame at `offset`: -flow(t -> t+offset) as
    // [2, H, W] CPU in Nuke orientation; zeros if that frame is outside the clip.
    torch::Tensor FlowEstimator::vectorsTowards(const ProcessedFrame &current, const FrameSet &frames, int offset,
                                                const AbortCheck &aborted)
    {
        const auto it = frames.neighbours.find(offset);
        if (it == frames.neighbours.end())
            return torch::zeros({2, fullHeight_, fullWidth_});

        const auto matte = frames.neighbourMattes.find(offset);
        const ProcessedFrame neighbour =
            prepareFrame(it->second, matte == frames.neighbourMattes.end() ? torch::Tensor() : matte->second);

        const torch::Tensor flow = estimatePair(current, neighbour, aborted);
        if (!flow.defined())
            return {};
        return -toNukeFlow(discardExcluded(flow, current.excluded, neighbour.excluded));
    }

    FlowEstimator::ProcessedFrame FlowEstimator::prepareFrame(const torch::Tensor &rgb, const torch::Tensor &matte) const
    {
        const torch::Tensor image = prepareImage(rgb);
        return {image, prepareMatte(matte, int(image.size(3)), int(image.size(2)))};
    }

    // CPU full-res RGB -> GPU, sRGB, processing resolution, model dtype.
    torch::Tensor FlowEstimator::prepareImage(const torch::Tensor &rgb) const
    {
        torch::Tensor x = rgb.to(model_->device());
        x = settings_.inputIsLinear ? linearToSrgb(x) : x.clamp(0.0, 1.0);

        if (settings_.processScale < 0.999f)
        {
            const int w = std::max(memory::kMinTileSize / 2, int(std::lround(x.size(3) * settings_.processScale)));
            const int h = std::max(memory::kMinTileSize / 2, int(std::lround(x.size(2) * settings_.processScale)));
            x = resize(x, w, h, /*antialias=*/true);
        }
        return x.to(model_->dtype()).contiguous();
    }

    // Full-res matte -> [1, 1, height, width] bool GPU at processing resolution,
    // true = excluded. Undefined if the matte is missing or empty.
    torch::Tensor FlowEstimator::prepareMatte(const torch::Tensor &matte, int width, int height) const
    {
        if (!matte.defined())
            return {};
        torch::Tensor x = (matte.to(model_->device()) > kMatteThreshold).to(torch::kFloat32);
        if (!x.any().item<bool>())
            return {};

        if (const int64_t r = std::max(settings_.matteDilation, 0); r > 0)
        {
            using Pool = F::MaxPool2dFuncOptions;
            x = F::max_pool2d(x, Pool({1, 2 * r + 1}).stride(1).padding({0, r}));
            x = F::max_pool2d(x, Pool({2 * r + 1, 1}).stride(1).padding({r, 0}));
        }
        // By majority, so that neither side of the matte's edge grows.
        x = F::adaptive_avg_pool2d(x, F::AdaptiveAvgPool2dFuncOptions({height, width}));
        return x > 0.5;
    }

    // Replaces the vectors that cannot be trusted because of the matte with an
    // interpolation of the ones around them. `flow` goes from the frame of
    // `excludedNow` to the frame of `excludedThen` (either may be undefined).
    torch::Tensor FlowEstimator::discardExcluded(const torch::Tensor &flow, const torch::Tensor &excludedNow,
                                                 const torch::Tensor &excludedThen)
    {
        const torch::Tensor filled = excludedNow.defined() ? fillHoles(flow, excludedNow) : flow;
        if (!excludedThen.defined())
            return filled;

        // Pixels that land on an excluded pixel: visible now, covered in the other frame.
        const int64_t h = flow.size(2), w = flow.size(3);
        const auto options = torch::TensorOptions().device(flow.device()).dtype(flow.dtype());
        const torch::Tensor x = torch::arange(w, options).view({1, 1, w}) + filled.select(1, 0);
        const torch::Tensor y = torch::arange(h, options).view({1, h, 1}) + filled.select(1, 1);
        const torch::Tensor grid = torch::stack({(2.0 * x + 1.0) / double(w) - 1.0,
                                                 (2.0 * y + 1.0) / double(h) - 1.0}, -1);
        torch::Tensor hole = F::grid_sample(excludedThen.to(flow.dtype()), grid,
                                            F::GridSampleFuncOptions()
                                                .mode(torch::kBilinear)
                                                .padding_mode(torch::kZeros)
                                                .align_corners(false)) > 0.0;
        if (excludedNow.defined())
            hole = hole.logical_or(excludedNow);
        return fillHoles(flow, hole);
    }

    // Flow from `from` to `to`, at processing resolution: [1, 2, h, w] float32 GPU.
    // If the GPU runs out of memory the tile size is halved and the pair retried.
    torch::Tensor FlowEstimator::estimatePair(const ProcessedFrame &from, const ProcessedFrame &to,
                                              const AbortCheck &aborted)
    {
        const int width = int(from.image.size(3));
        const int height = int(from.image.size(2));
        int tileSize = chooseTileSize(width, height);

        while (true)
        {
            try
            {
                return estimateTiled(from, to, tileSize, aborted);
            }
            catch (const compat::OutOfMemoryError &)
            {
                gpu::releaseCachedMemory();
                const int smaller = std::max(memory::kMinTileSize, tileSize / 2);
                if (smaller == tileSize)
                    throw;
                log::info("out of GPU memory with tiles of ", tileSize, " px, retrying with ", smaller, " px");
                tileSize = smaller;
            }
        }
    }

    torch::Tensor FlowEstimator::estimateTiled(const ProcessedFrame &from, const ProcessedFrame &to,
                                               int tileSize, const AbortCheck &aborted)
    {
        const int width = int(from.image.size(3));
        const int height = int(from.image.size(2));
        const TileGrid grid(width, height, tileSize, settings_.tileOverlap);

        if (grid.tiles().size() == 1)
            return model_->estimateFlow(from.image, to.image, settings_.iterations, from.excluded, to.excluded);

        log::info("processing ", width, "x", height, " in ", grid.columns(), "x", grid.rows(),
                  " tiles of up to ", tileSize, " px");

        const auto options = torch::TensorOptions().device(model_->device()).dtype(torch::kFloat32);
        torch::Tensor flowSum = torch::zeros({1, 2, height, width}, options);
        torch::Tensor weightSum = torch::zeros({1, 1, height, width}, options);

        for (const Tile &tile : grid.tiles())
        {
            if (aborted())
                return {};

            auto crop = [&](const torch::Tensor &t) {
                return !t.defined() ? t : t.slice(2, tile.y0, tile.y1).slice(3, tile.x0, tile.x1).contiguous();
            };
            const torch::Tensor excluded = crop(from.excluded);
            if (excluded.defined() && excluded.all().item<bool>())
                continue; // every vector of this tile is replaced later by discardExcluded()

            const torch::Tensor flow = model_->estimateFlow(crop(from.image), crop(to.image), settings_.iterations,
                                                            excluded, crop(to.excluded));
            const torch::Tensor weight = grid.blendWeights(tile, options);

            flowSum.slice(2, tile.y0, tile.y1).slice(3, tile.x0, tile.x1).add_(flow * weight);
            weightSum.slice(2, tile.y0, tile.y1).slice(3, tile.x0, tile.x1).add_(weight);
        }
        return flowSum / weightSum.clamp_min(1e-6);
    }

    int FlowEstimator::chooseTileSize(int width, int height) const
    {
        const Precision precision = model_->dtype() == torch::kHalf ? Precision::Float16 : Precision::Float32;
        const int wholeImage = std::max(width, height);

        if (!settings_.autoTileSize)
            return std::clamp(settings_.maxTileSize, memory::kMinTileSize, wholeImage);

        const std::size_t budget = memory::currentBudgetBytes();
        if (budget == 0 || memory::estimatePeakBytes(width, height, precision) <= budget)
            return wholeImage; // best quality: RAFT sees the whole frame
        return std::min(memory::largestTileFitting(budget, precision), wholeImage);
    }

    // Processing-res flow (dx right+, dy down+) -> full-res flow in Nuke
    // orientation (u right+, v up+), on CPU. Returns [2, H, W].
    torch::Tensor FlowEstimator::toNukeFlow(const torch::Tensor &flow) const
    {
        const double scaleX = double(fullWidth_) / double(flow.size(3));
        const double scaleY = double(fullHeight_) / double(flow.size(2));

        torch::Tensor full = flow;
        if (flow.size(2) != fullHeight_ || flow.size(3) != fullWidth_)
            full = resize(flow, fullWidth_, fullHeight_, /*antialias=*/false);

        const torch::Tensor u = full.select(1, 0) * scaleX;
        const torch::Tensor v = full.select(1, 1) * -scaleY;
        return torch::cat({u, v}, 0).to(torch::kCPU, torch::kFloat32);
    }
} // namespace raft
