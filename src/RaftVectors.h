#pragma once
// RaftVectors — Nuke node that generates smart vectors with RAFT on the GPU.
//
// Responsibilities of this class (and nothing else):
//   * the node UI (knobs),
//   * wiring the inputs at several frames (t, t±1, t±2, t±4 ... t±64) through
//     split_input(),
//   * deciding which frame distances exist at this frame, asking
//     FlowEstimator for them and copying them into Nuke planes.
//
// Output: ONLY the layers smartvector_fKK_v01.{n_u,n_v,p_u,p_v} (no rgba)
// for K = 1, 2, 4 ... up to "max frame distance", exactly like Nuke's
// SmartVector node, so VectorDistort can jump K frames at a time (less drift
// over long frame ranges). Layer fKK only holds data on frames where
// (frame - first frame) is a multiple of K; elsewhere it is 0.

#include <DDImage/Knobs.h>
#include <DDImage/PlanarIop.h>

#include <optional>
#include <vector>

#include "core/FlowCache.h"
#include "inference/FlowEstimator.h"

class RaftVectors : public DD::Image::PlanarIop
{
public:
    explicit RaftVectors(Node *node);

    // ── Node description ─────────────────────────────────────────────────
    const char *Class() const override { return kClassName; }
    const char *node_help() const override;
    static const DD::Image::Iop::Description description;
    static constexpr const char *kClassName = "RaftVectors";

    // ── UI ───────────────────────────────────────────────────────────────
    void knobs(DD::Image::Knob_Callback f) override;
    int knob_changed(DD::Image::Knob *k) override;

    // ── Inputs: 0 = source, 1 = matte (optional). Both are split into frames
    //    t, t-1, t+1, t-2, t+2 ... ─────────────────────────────────────────
    int minimum_inputs() const override { return 2; }
    int maximum_inputs() const override { return 2; }
    int optional_input() const override { return kMatteInput; }
    const char *input_label(int n, char *buffer) const override;
    DD::Image::Op *default_input(int n) const override;
    int split_input(int /*n*/) const override { return kFrameSlots; }
    const DD::Image::OutputContext &inputContext(int n, int slot,
                                                 DD::Image::OutputContext &ctx) const override;
    const DD::Image::OutputContext *inputUIContext(int n, DD::Image::OutputContext &ctx) const override;

    // ── Rendering ────────────────────────────────────────────────────────
    void _validate(bool forReal) override;
    void getRequests(const DD::Image::Box &box, const DD::Image::ChannelSet &channels, int count,
                     DD::Image::RequestOutput &reqData) const override;
    void renderStripe(DD::Image::ImagePlane &plane) override;
    bool useStripes() const override { return false; }
    bool renderFullPlanes() const override { return true; }

    // Frame distances 1, 2, 4 ... 64  ->  layers f01, f02, f04 ... f64.
    static constexpr int kDistanceCount = 7;
    static constexpr int distance(int index) { return 1 << index; }

private:
    static constexpr int kSourceInput = 0;
    static constexpr int kMatteInput = 1;

    // Split-input slots: 0 = t, then (t - K, t + K) for every distance K.
    static constexpr int kFrameSlots = 1 + 2 * kDistanceCount;
    static int slotOffset(int slot);
    static int slotFor(int offset);

    DD::Image::Iop *currentFrame() const { return input(kSourceInput, 0); }
    DD::Image::Iop *frameAt(int offset) const { return input(kSourceInput, slotFor(offset)); }

    // Op that provides the matte at frame t + offset: the source, the matte
    // input, or null when "Matte" is None (or the input is not connected).
    DD::Image::Iop *matteAt(int offset) const;

    // What has to be computed at the frame being rendered.
    struct FramePlan
    {
        std::vector<int> distances; ///< K active at this frame (aligned to the first frame)
        std::vector<int> offsets;   ///< neighbour frames that exist inside the clip
    };
    FramePlan planForThisFrame() const;
    DD::Image::ChannelSet outputVectorChannels() const;

    std::optional<raft::VectorFrame> vectorsForThisFrame();
    raft::VectorFrame computeVectors();
    raft::FlowSettings flowSettings() const;
    std::string modelFile() const;

    // ── Knob storage ─────────────────────────────────────────────────────
    int variant_ = 0;          // index into kVariants
    int inputColorspace_ = 0;  // 0 = linear, 1 = sRGB
    float processScale_ = 0.5f;
    int iterations_ = 12;
    bool halfPrecision_ = true;
    int matteMode_ = 0;        // index into kMatteModes; 0 = None
    int matteDilation_ = 0;    // full-res pixels
    int maxDistanceIndex_ = 0; // 1 frame (f01 only): fastest; raise for long VectorDistort warps
    bool autoTileSize_ = true;
    int maxTileSize_ = 1024;
    int tileOverlap_ = 128;
    bool releaseVram_ = true;
};
