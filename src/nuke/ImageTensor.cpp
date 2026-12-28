#include "nuke/ImageTensor.h"

using namespace DD::Image;

namespace raft::nuke
{
    namespace
    {
        // Renders `box` of `op` as [1, channels.size(), H, W] float32 CPU, top-down.
        torch::Tensor fetchChannels(Iop &op, const Box &box, const ChannelSet &channels)
        {
            const int count = int(channels.size());
            ImagePlane plane(box, /*packed=*/false, channels, count);
            op.fetchPlane(plane);

            const int w = box.w();
            const int h = box.h();
            torch::Tensor image = torch::empty({1, count, h, w}, torch::kFloat32);
            float *dst = image.data_ptr<float>();

            for (int c = 0; c < count; ++c)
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
            return image;
        }
    } // namespace

    torch::Tensor fetchRgb(Iop &op, const Box &box)
    {
        return fetchChannels(op, box, Mask_RGB);
    }

    ChannelSet matteChannels(MatteChannel channel)
    {
        return channel == MatteChannel::Alpha ? Mask_Alpha : Mask_RGB;
    }

    torch::Tensor fetchMatte(Iop &op, const Box &box, MatteChannel channel, bool invert)
    {
        ChannelSet present = matteChannels(channel);
        present &= op.info().channels();

        torch::Tensor matte = torch::zeros({1, 1, box.h(), box.w()}, torch::kFloat32);
        if (!present.empty())
        {
            const torch::Tensor image = fetchChannels(op, box, present);
            int64_t c = 0;
            foreach (z, present)
            {
                const double weight = z == Chan_Red     ? 0.2126
                                      : z == Chan_Green ? 0.7152
                                      : z == Chan_Blue  ? 0.0722
                                                        : 1.0; // alpha
                matte += image.slice(1, c, c + 1) * weight;
                ++c;
            }
        }
        return invert ? 1.0 - matte : matte;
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
