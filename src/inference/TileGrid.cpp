#include "inference/TileGrid.h"

#include <algorithm>
#include <cmath>

namespace raft
{
    TileGrid::TileGrid(int width, int height, int maxTileSize, int overlap)
        : xSpans_(splitAxis(width, maxTileSize, overlap)),
          ySpans_(splitAxis(height, maxTileSize, overlap))
    {
        for (const Span &y : ySpans_)
            for (const Span &x : xSpans_)
                tiles_.push_back({x.begin, y.begin, x.end, y.end});
    }

    std::vector<TileGrid::Span> TileGrid::splitAxis(int length, int maxSize, int overlap)
    {
        if (length <= maxSize)
            return {{0, length}};

        overlap = std::clamp(overlap, 0, maxSize / 2);

        // Fewest tiles of size <= maxSize that cover `length` with `overlap`.
        const int count = int(std::ceil(double(length - overlap) / double(maxSize - overlap)));
        // Equal-sized tiles, spread evenly (real overlap may end up larger).
        const int size = std::min(maxSize, int(std::ceil(double(length + (count - 1) * overlap) / count)));
        const double stride = double(length - size) / double(count - 1);

        std::vector<Span> spans;
        for (int i = 0; i < count; ++i)
        {
            const int begin = int(std::lround(i * stride));
            spans.push_back({begin, begin + size});
        }
        spans.back() = {length - size, length};
        return spans;
    }

    torch::Tensor TileGrid::axisRamp(const std::vector<Span> &spans, int index,
                                     const torch::TensorOptions &options)
    {
        const Span s = spans[index];
        const int size = s.end - s.begin;
        // Pixel centres 0.5, 1.5, ... measured from each edge.
        torch::Tensor pos = torch::arange(size, options) + 0.5;
        torch::Tensor ramp = torch::ones({size}, options);

        if (index > 0) // shared with previous tile
        {
            const int shared = spans[index - 1].end - s.begin;
            ramp = torch::minimum(ramp, pos / std::max(shared, 1));
        }
        if (index + 1 < int(spans.size())) // shared with next tile
        {
            const int shared = s.end - spans[index + 1].begin;
            ramp = torch::minimum(ramp, (size - pos) / std::max(shared, 1));
        }
        return ramp;
    }

    torch::Tensor TileGrid::blendWeights(const Tile &tile, const torch::TensorOptions &options) const
    {
        auto findIndex = [](const std::vector<Span> &spans, int begin) {
            for (int i = 0; i < int(spans.size()); ++i)
                if (spans[i].begin == begin)
                    return i;
            return 0;
        };
        const torch::Tensor wx = axisRamp(xSpans_, findIndex(xSpans_, tile.x0), options);
        const torch::Tensor wy = axisRamp(ySpans_, findIndex(ySpans_, tile.y0), options);
        return (wy.unsqueeze(1) * wx.unsqueeze(0)).view({1, 1, tile.height(), tile.width()});
    }
} // namespace raft
