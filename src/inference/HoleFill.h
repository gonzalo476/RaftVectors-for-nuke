#pragma once
// Smooth fill of missing regions in a [1, C, H, W] image (used on flow fields).

#include <torch/torch.h>

namespace raft
{
    /// Replaces the pixels where `hole` ([1, 1, H, W] bool) is true with a smooth
    /// interpolation of the pixels around them; the other pixels are untouched.
    ///
    /// It solves Laplace's equation coarse-to-fine. Translation, rotation and
    /// scale (affine motion) are solutions of that equation, so an object that
    /// moves rigidly behind the hole gets its own motion back, not an average.
    /// Returns zeros if there is nothing to fill from.
    torch::Tensor fillHoles(const torch::Tensor &values, const torch::Tensor &hole);
} // namespace raft
