#pragma once
// Splits an image into overlapping tiles and builds the feathering weights
// used to blend the per-tile flows back together.
//
//   ┌──────────┬─┬──────────┬─┬──────────┐
//   │  tile 0  │░│  tile 1  │░│  tile 2  │   ░ = overlap, flows are
//   └──────────┴─┴──────────┴─┴──────────┘       cross-faded linearly
//
// Coordinates are in tensor space (row 0 = top), end-exclusive.

#include <vector>

#include <torch/torch.h>

namespace raft
{
    struct Tile
    {
        int x0, y0, x1, y1;
        int width() const { return x1 - x0; }
        int height() const { return y1 - y0; }
    };

    class TileGrid
    {
    public:
        /// Tiles no bigger than maxTileSize x maxTileSize, neighbours sharing
        /// at least `overlap` pixels. A single tile if the image fits.
        TileGrid(int width, int height, int maxTileSize, int overlap);

        const std::vector<Tile> &tiles() const { return tiles_; }
        int columns() const { return int(xSpans_.size()); }
        int rows() const { return int(ySpans_.size()); }

        /// [1, 1, h, w] weights for `tile`: 1 in its interior, linear ramps
        /// where it overlaps a neighbour.
        torch::Tensor blendWeights(const Tile &tile, const torch::TensorOptions &options) const;

    private:
        struct Span
        {
            int begin, end;
        };
        static std::vector<Span> splitAxis(int length, int maxSize, int overlap);
        static torch::Tensor axisRamp(const std::vector<Span> &spans, int index,
                                      const torch::TensorOptions &options);

        std::vector<Span> xSpans_, ySpans_;
        std::vector<Tile> tiles_;
    };
} // namespace raft
