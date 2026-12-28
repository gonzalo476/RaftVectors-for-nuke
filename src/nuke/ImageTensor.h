#pragma once
// Conversions between Nuke image planes and torch tensors.
//
// Nuke stores rows bottom-up (y grows upwards); neural networks and the rest
// of this plugin work top-down. These functions are the only place where the
// vertical flip happens.

#include <DDImage/ImagePlane.h>
#include <DDImage/Iop.h>

#include <torch/torch.h>

#include "core/FlowCache.h"

namespace raft::nuke
{
    /// Renders `box` of `op` (rgb) and returns it as [1, 3, H, W] float32 CPU, top-down.
    torch::Tensor fetchRgb(DD::Image::Iop &op, const DD::Image::Box &box);

    enum class MatteChannel
    {
        Alpha,
        Luminance ///< Rec. 709 luminance of rgb
    };

    /// Channels that fetchMatte() reads (to request them beforehand).
    DD::Image::ChannelSet matteChannels(MatteChannel channel);

    /// Renders `box` of `op` as a [1, 1, H, W] float32 CPU matte, top-down.
    /// Channels that `op` does not have read as 0. `invert` returns 1 - matte.
    torch::Tensor fetchMatte(DD::Image::Iop &op, const DD::Image::Box &box, MatteChannel channel, bool invert);

    /// Writes one smart-vector layer into `plane`. `layer` indexes
    /// vectors.data in groups of 4 channels (n_u, n_v, p_u, p_v) mapped to
    /// `channels`; -1 (layer not computed at this frame) writes zeros.
    /// Pixels outside the vector data are set to 0.
    void writeVectorLayer(const VectorFrame &vectors, int layer, const DD::Image::Channel channels[4],
                          DD::Image::ImagePlane &plane);

    /// Fills every channel of `plane` with 0.
    void fillZero(DD::Image::ImagePlane &plane);
} // namespace raft::nuke
