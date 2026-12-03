#include "nuke/ImageTensor.h"

using namespace DD::Image;

namespace raft::nuke
{
    torch::Tensor fetchRgb(Iop &op, const Box &box)
    {
        ImagePlane plane(box, /*packed=*/false, Mask_RGB, 3);
        op.fetchPlane(plane);

        const int w = box.w();
        const int h = box.h();
        torch::Tensor rgb = torch::empty({1, 3, h, w}, torch::kFloat32);
        float *dst = rgb.data_ptr<float>();

        for (int c = 0; c < 3; ++c)
        {
            for (int row = 0; row < h; ++row)
            {
                const int nukeY = box.t() - 1 - row; // top-down -> bottom-up
                const float *src = &plane.at(box.x(), nukeY, c);
                float *out = dst + (std::int64_t(c) * h + row) * w;
                for (int x = 0; x < w; ++x)
                    out[x] = src[x * plane.colStride()];
            }
        }
        return rgb;
    }

    void fillZero(ImagePlane &plane)
    {
        plane.makeWritable();
        const Box &b = plane.bounds();
        for (int z = 0; z < plane.nComps(); ++z)
            for (int y = b.y(); y < b.t(); ++y)
                for (int x = b.x(); x < b.r(); ++x)
                    plane.writableAt(x, y, z) = 0.0f;
    }

    void writeVectorLayer(const VectorFrame &vectors, int layer, const Channel channels[4], ImagePlane &plane)
    {
        if (layer < 0 || !vectors.data.defined())
        {
            fillZero(plane);
            return;
        }

        const Box &bounds = plane.bounds();
        const int dataH = int(vectors.data.size(1));
        const int dataW = int(vectors.data.size(2));
        const float *data = vectors.data.data_ptr<float>();

        plane.makeWritable();

        for (int i = 0; i < 4; ++i)
        {
            const int z = plane.chanNo(channels[i]);
            if (z < 0)
                continue;
            const float *src = data + (std::int64_t(layer) * 4 + i) * dataH * dataW;

            for (int y = bounds.y(); y < bounds.t(); ++y)
            {
                const int row = dataH - 1 - (y - vectors.y); // bottom-up -> top-down
                for (int x = bounds.x(); x < bounds.r(); ++x)
                {
                    const int col = x - vectors.x;
                    const bool inside = row >= 0 && row < dataH && col >= 0 && col < dataW;
                    plane.writableAt(x, y, z) = inside ? src[std::int64_t(row) * dataW + col] : 0.0f;
                }
            }
        }
    }
} // namespace raft::nuke
