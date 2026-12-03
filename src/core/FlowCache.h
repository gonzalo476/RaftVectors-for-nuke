#pragma once
// Process-wide cache of computed smart vectors.
//
// Why: a PlanarIop renders one *layer* per call. The viewer asks for rgba,
// VectorDistort asks for smartvector_f01_v01, then f02, f04..., a Write asks
// for all of them... and Nuke may create several Op instances for the same
// node (one per frame). Without a shared cache RAFT would run several times
// for the same frame.
//
// The key is the Op hash, which already encodes every knob value and the
// hashes of all input frames.

#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <torch/torch.h>

namespace raft
{
    /// Smart vectors of one frame, in Nuke orientation (row 0 = bottom).
    /// Only the frame distances active at this frame are stored; the other
    /// smartvector_fXX layers are 0 at this frame (same as Nuke's SmartVector).
    struct VectorFrame
    {
        int x = 0, y = 0;            ///< bottom-left of the data in Nuke pixel coords
        std::vector<int> distances;  ///< frame distance of each stored layer
        torch::Tensor data;          ///< [4 * distances, H, W] float32 CPU: n_u, n_v, p_u, p_v

        /// Index of the layer for distance k in `data` (in units of 4 channels), or -1.
        int layerIndex(int k) const
        {
            for (int i = 0; i < int(distances.size()); ++i)
                if (distances[i] == k)
                    return i;
            return -1;
        }
    };

    class FlowCache
    {
    public:
        static FlowCache &instance();

        std::optional<VectorFrame> find(std::uint64_t key);
        void insert(std::uint64_t key, VectorFrame frame);
        void clear();

    private:
        FlowCache() = default;

        static constexpr std::size_t kCapacity = 4;
        std::list<std::pair<std::uint64_t, VectorFrame>> entries_; // front = most recent
        std::mutex mutex_;
    };
} // namespace raft
