#include "RaftVectors.h"

#include "core/Log.h"
#include "core/PluginPaths.h"
#include "core/TorchCompat.h"
#include "core/Version.h"
#include "gpu/CudaDevice.h"
#include "inference/RaftModel.h"
#include "nuke/ImageTensor.h"

#include <DDImage/Channel.h>

#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>

using namespace DD::Image;

namespace
{
    // ── Model variants: <plugin dir>/models/RAFT_<name>.pt ───────────────────
    const char *const kVariants[] = {"things", "sintel", "kitti", "chairs", nullptr};
    const char *const kColorspaces[] = {"linear", "sRGB", nullptr};
    const char *const kMaxDistances[] = {"1 frame", "2 frames", "4 frames", "8 frames",
                                         "16 frames", "32 frames", "64 frames", nullptr};

    // ── "Matte" menu: same options, in the same order, as Nuke's SmartVector ──
    struct MatteMode
    {
        int input; // -1 = no matte
        raft::nuke::MatteChannel channel;
        bool invert;
    };
    using raft::nuke::MatteChannel;
    const char *const kMatteModeNames[] = {"None", "Source Alpha", "Source Inverted Alpha",
                                           "Matte Luminance", "Matte Inverted Luminance",
                                           "Matte Alpha", "Matte Inverted Alpha", nullptr};
    constexpr MatteMode kMatteModes[] = {{-1, MatteChannel::Alpha, false},
                                         {0, MatteChannel::Alpha, false},
                                         {0, MatteChannel::Alpha, true},
                                         {1, MatteChannel::Luminance, false},
                                         {1, MatteChannel::Luminance, true},
                                         {1, MatteChannel::Alpha, false},
                                         {1, MatteChannel::Alpha, true}};

    // ── smartvector_fKK_v01 layers ───────────────────────────────────────────
    struct SmartVectorLayer
    {
        int distance = 1;
        Channel channels[4]; // n_u, n_v, p_u, p_v (same order as VectorFrame::data)
        ChannelSet set;
    };

    const SmartVectorLayer &smartVectorLayer(int index)
    {
        static const auto layers = []
        {
            std::vector<SmartVectorLayer> all(RaftVectors::kDistanceCount);
            const char *suffixes[4] = {"n_u", "n_v", "p_u", "p_v"};
            for (int i = 0; i < RaftVectors::kDistanceCount; ++i)
            {
                all[i].distance = RaftVectors::distance(i);
                for (int c = 0; c < 4; ++c)
                {
                    char name[64];
                    std::snprintf(name, sizeof(name), "smartvector_f%02d_v01.%s", all[i].distance, suffixes[c]);
                    all[i].channels[c] = getChannel(name);
                    all[i].set += all[i].channels[c];
                }
            }
            return all;
        }();
        return layers[index];
    }

    // ── Texts shown at the top of the panel ──────────────────────────────────
    const std::string &gpuNameText()
    {
        static const std::string text = raft::gpu::deviceInfo().name;
        return text;
    }

    const std::string &gpuDetailsText()
    {
        static const std::string text = []
        {
            const auto &d = raft::gpu::deviceInfo();
            if (!d.found)
                return std::string("CUDA GPU required");
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%.0f GB    Compute capability: %s    Driver CUDA: %s%s",
                          d.totalGiB, d.computeCapability().c_str(), d.driverCudaText().c_str(),
                          d.hasFastFp16() ? "" : "    (fp16 off: GPU too old)");
            return std::string(buf);
        }();
        return text;
    }

    const char *const kCreateWriteScript =
        "n = nuke.thisNode()\n"
        "w = nuke.nodes.Write(inputs=[n], channels='all', file_type='exr')\n"
        "w['compression'].setValue('Zip (1 scanline)')\n"
        "w.setXYpos(n.xpos(), n.ypos() + 80)\n";

    int positiveModulo(int a, int b) { return ((a % b) + b) % b; }
} // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Construction / description
// ─────────────────────────────────────────────────────────────────────────────
RaftVectors::RaftVectors(Node *node) : PlanarIop(node)
{
    smartVectorLayer(0); // register channels early
}

static Iop *buildRaftVectors(Node *node) { return new RaftVectors(node); }
const Iop::Description RaftVectors::description(RaftVectors::kClassName, "Filter/RaftVectors",
                                                buildRaftVectors);

const char *RaftVectors::node_help() const
{
    static const std::string help =
        std::string("RaftVectors ") + raft::kVersion + "\n\n" +
        "Generates smart vectors (smartvector_fKK_v01) with the RAFT optical flow network "
        "(Teed & Deng, ECCV 2020) on a CUDA GPU, compatible with VectorDistort.\n\n"
        "Same convention as Nuke's SmartVector: n = motion from the previous frame, "
        "p = (minus) motion to the next frame. Layers f02, f04 ... let VectorDistort jump "
        "several frames at once (set its 'frame distance'), which reduces drift.\n\n"
        "Matte: excludes areas, such as an object passing in front of the one you need. RAFT "
        "ignores them and they get a smooth continuation of the motion around them.\n\n"
        "Memory: RAFT's correlation volume grows with the square of the pixel count. "
        "'process scale' and automatic tiling keep it inside the free VRAM so the GPU never "
        "spills into system RAM (which looks like a frozen render).\n\n"
        "For best performance pre-render the vectors to EXR.\n\n"
        "RAFT: Copyright (c) 2020, princeton-vl, BSD 3-Clause License.";
    return help.c_str();
}

// ─────────────────────────────────────────────────────────────────────────────
// Knobs
// ─────────────────────────────────────────────────────────────────────────────
void RaftVectors::knobs(Knob_Callback f)
{
    Tab_knob(f, "RaftVectors");

    Text_knob(f, "Local GPU:", gpuNameText().c_str());
    Text_knob(f, "GPU memory:", gpuDetailsText().c_str());
    Divider(f);

    Enumeration_knob(f, &variant_, kVariants, "variant", "Model");
    Tooltip(f, "RAFT checkpoint.\n"
               "sintel: fine-tuned on Sintel (characters, cloth, motion blur) - try first for people\n"
               "things: general purpose\n"
               "kitti: fine-tuned on driving footage\n"
               "chairs: synthetic pre-training only");
    Enumeration_knob(f, &inputColorspace_, kColorspaces, "input_colorspace", "Colorspace");
    Tooltip(f, "RAFT was trained on sRGB images. Linear input is converted to sRGB before inference.");

    Float_knob(f, &processScale_, IRange(0.1, 1.0), "process_scale", "Process Scale");
    SetFlags(f, Knob::FORCE_RANGE);
    Tooltip(f, "Resolution RAFT runs at. 0.5 = half resolution: 4x less pixels and ~16x less "
               "correlation memory. Vectors are scaled back to the input resolution.");
    Int_knob(f, &iterations_, IRange(1, 32), "Iterations");
    SetFlags(f, Knob::FORCE_RANGE);
    Tooltip(f, "Refinement steps. 12 is RAFT's default; fewer is faster, more rarely helps.");
    Bool_knob(f, &halfPrecision_, "half_precision", "half precision (fp16)");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Runs the network and the correlation volume in fp16: half the VRAM and faster.\n"
               "Ignored (fp32 is used) on GPUs older than Turing / RTX 20xx, where fp16 is slow.");

    Enumeration_knob(f, &maxDistanceIndex_, kMaxDistances, "max_frame_distance", "Frame Distance");
    Tooltip(f, "Also computes layers f02, f04 ... up to this distance (like SmartVector's "
               "'frame distance'). Set VectorDistort's 'frame distance' to the same value to "
               "warp over long ranges with fewer steps and less drift. Default 1 frame = only "
               "f01 (fastest). Each extra level adds work only on the frames it is aligned "
               "to (about +50% render time for 4).");

    Enumeration_knob(f, &matteMode_, kMatteModeNames, "matte_channel", "Matte");
    Tooltip(f, "Areas to keep out of the vectors, for example an object that passes in front of "
               "the one you are tracking. White = excluded; the 'Inverted' options exclude black, "
               "so a matte of the object you want keeps only that object.\n"
               "Excluded areas get the motion of what surrounds them, as if the object was not "
               "there.\n"
               "Source: alpha of the Source input. Matte: the Matte input, which must be animated "
               "like the plate.");
    Int_knob(f, &matteDilation_, IRange(0, 100), "matte_dilation", "Matte Dilation");
    Tooltip(f, "Grows the excluded area by this many pixels. Usually not needed: RAFT ignores the "
               "excluded pixels, so the vectors next to them are clean. Raise it if the matte does "
               "not cover the whole object, its motion blur or its shadow.");

    BeginClosedGroup(f, "gpu_memory", "GPU memory");
    {
        Bool_knob(f, &autoTileSize_, "auto_tile_size", "auto tile size");
        Tooltip(f, "Pick the largest tile that fits in the free VRAM (80% of it). "
                   "If the whole frame fits, no tiling is done.");
        Int_knob(f, &maxTileSize_, IRange(128, 4096), "max_tile_size", "max tile size");
        SetFlags(f, Knob::STARTLINE);
        Tooltip(f, "Largest tile side, in processed pixels (after process scale).");
        Int_knob(f, &tileOverlap_, IRange(0, 512), "tile_overlap", "overlap");
        Tooltip(f, "Pixels shared by neighbouring tiles, cross-faded to hide seams. Should be "
                   "larger than the biggest motion.");
        Bool_knob(f, &releaseVram_, "release_vram", "release VRAM after each frame");
        SetFlags(f, Knob::STARTLINE | Knob::NO_RERENDER);
        Tooltip(f, "Return the memory RAFT used to the driver after every frame, so the "
                   "viewer and other GPU nodes have it available.");
    }
    EndGroup(f);

    Divider(f);
    PyScript_knob(f, kCreateWriteScript, "create_write", "Export Write");
    SetFlags(f, Knob::STARTLINE);
}

int RaftVectors::knob_changed(Knob *k)
{
    if (k == &Knob::showPanel || k->is("auto_tile_size") || k->is("matte_channel"))
    {
        knob("max_tile_size")->enable(!autoTileSize_);
        knob("matte_dilation")->enable(matteMode_ != 0);
        return 1;
    }
    return PlanarIop::knob_changed(k);
}

// ─────────────────────────────────────────────────────────────────────────────
// Inputs: source and matte, each at several frames
// ─────────────────────────────────────────────────────────────────────────────
int RaftVectors::slotOffset(int slot)
{
    if (slot == 0)
        return 0;
    const int k = distance((slot - 1) / 2);
    return (slot - 1) % 2 == 0 ? -k : +k;
}

int RaftVectors::slotFor(int offset)
{
    for (int slot = 0; slot < kFrameSlots; ++slot)
        if (slotOffset(slot) == offset)
            return slot;
    return 0;
}

const char *RaftVectors::input_label(int n, char * /*buffer*/) const
{
    return n == kMatteInput ? "Matte" : "Source";
}

// No default op for the matte, so that a disconnected input is a null one.
Op *RaftVectors::default_input(int n) const
{
    return n == kMatteInput ? nullptr : PlanarIop::default_input(n);
}

Iop *RaftVectors::matteAt(int offset) const
{
    const int n = kMatteModes[matteMode_].input;
    return n < 0 ? nullptr : input(n, slotFor(offset));
}

const OutputContext &RaftVectors::inputContext(int /*n*/, int slot, OutputContext &ctx) const
{
    ctx = outputContext();
    ctx.setFrame(outputContext().frame() + slotOffset(slot));
    return ctx;
}

const OutputContext *RaftVectors::inputUIContext(int /*n*/, OutputContext & /*ctx*/) const
{
    return &outputContext(); // the user sees the current frame
}

// Which layers exist at this frame and which neighbour frames they need.
// Same rule as Nuke's SmartVector: layer fK has data on frames where
// (frame - first frame) is a multiple of K; n needs t-K, p needs t+K.
RaftVectors::FramePlan RaftVectors::planForThisFrame() const
{
    FramePlan plan;
    const Iop *current = currentFrame();
    if (!current)
        return plan;

    const int frame = int(std::floor(outputContext().frame()));
    const int first = current->first_frame();
    const int last = current->last_frame();

    for (int i = 0; i <= maxDistanceIndex_; ++i)
    {
        const int k = distance(i);
        if (positiveModulo(frame - first, k) != 0)
            continue;
        plan.distances.push_back(k);
        if (frame - k >= first)
            plan.offsets.push_back(-k);
        if (frame + k <= last)
            plan.offsets.push_back(+k);
    }
    return plan;
}

ChannelSet RaftVectors::outputVectorChannels() const
{
    ChannelSet channels;
    for (int i = 0; i <= maxDistanceIndex_; ++i)
        channels += smartVectorLayer(i).set;
    return channels;
}

// ─────────────────────────────────────────────────────────────────────────────
// Validate / requests
// ─────────────────────────────────────────────────────────────────────────────
void RaftVectors::_validate(bool forReal)
{
    copy_info(); // format, bbox and frame range of the current frame

    for (int slot = 0; slot < kFrameSlots; ++slot)
    {
        if (Iop *in = input(kSourceInput, slot))
            in->validate(forReal);
        if (Iop *in = matteAt(slotOffset(slot)))
            in->validate(forReal);
    }

    // The output stream carries ONLY the smart vectors: rgba and every other
    // input channel are removed (they read as black downstream). The plate
    // goes to VectorDistort through its own 'src' input.
    const ChannelSet vectors = outputVectorChannels();
    info_.channels(vectors);
    set_out_channels(vectors);

    if (forReal)
    {
        if (matteMode_ != 0 && !matteAt(0))
            error("Matte is set to '%s' but the Matte input is not connected.", kMatteModeNames[matteMode_]);

        std::string why;
        if (!raft::gpu::ensureTorchCuda(why))
            error("RaftVectors needs a CUDA GPU: %s", why.c_str());
    }
}

void RaftVectors::getRequests(const Box & /*box*/, const ChannelSet &channels, int count,
                              RequestOutput &reqData) const
{
    if (channels & outputVectorChannels())
    {
        // Optical flow needs whole frames: t and every neighbour this frame uses.
        const Box fullFrame = currentFrame()->info();
        const ChannelSet matteChannels = raft::nuke::matteChannels(kMatteModes[matteMode_].channel);
        std::vector<int> offsets = planForThisFrame().offsets;
        offsets.push_back(0);
        for (int offset : offsets)
        {
            Iop *source = frameAt(offset);
            Iop *matte = matteAt(offset);
            ChannelSet sourceChannels = Mask_RGB;
            if (matte && matte == source)
                sourceChannels += matteChannels;
            else if (matte)
                reqData.request(matte, fullFrame, matteChannels, count);
            if (source)
                reqData.request(source, fullFrame, sourceChannels, count);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Render
// ─────────────────────────────────────────────────────────────────────────────
void RaftVectors::renderStripe(ImagePlane &plane)
{
    // A plane is exactly one layer: find which smartvector_fKK it is.
    int layer = -1;
    for (int i = 0; i <= maxDistanceIndex_ && layer < 0; ++i)
        if (plane.channels() & smartVectorLayer(i).set)
            layer = i;
    if (layer < 0)
    {
        raft::nuke::fillZero(plane);
        return;
    }

    std::optional<raft::VectorFrame> vectors;
    try
    {
        vectors = vectorsForThisFrame();
    }
    catch (const raft::compat::OutOfMemoryError &e)
    {
        raft::gpu::releaseCachedMemory();
        error("Out of GPU memory. Lower 'process scale' or 'max tile size'. (%s)", e.what_without_backtrace());
    }
    catch (const c10::Error &e)
    {
        const std::string what = e.what_without_backtrace();
        if (what.find("no kernel image") != std::string::npos)
            error("This GPU (%s) is not supported by Nuke's LibTorch build.",
                  raft::gpu::deviceInfo().computeCapability().c_str());
        else
            error("LibTorch error: %s", what.c_str());
    }
    catch (const std::exception &e)
    {
        error("%s", e.what());
    }

    if (!vectors) // aborted or failed: output black vectors
    {
        raft::nuke::fillZero(plane);
        return;
    }
    const SmartVectorLayer &l = smartVectorLayer(layer);
    raft::nuke::writeVectorLayer(*vectors, vectors->layerIndex(l.distance), l.channels, plane);
}

// Vectors for the current frame: from the cache, or computed once (other
// threads asking for the same frame wait and then hit the cache).
std::optional<raft::VectorFrame> RaftVectors::vectorsForThisFrame()
{
    auto &cache = raft::FlowCache::instance();
    const auto key = hash().value();

    if (auto hit = cache.find(key))
        return hit;

    static std::mutex computeMutex;
    std::lock_guard<std::mutex> lock(computeMutex);
    if (auto hit = cache.find(key))
        return hit;

    raft::VectorFrame vectors = computeVectors();
    if (!vectors.data.defined())
        return std::nullopt; // aborted, do not cache
    cache.insert(key, vectors);
    return vectors;
}

raft::VectorFrame RaftVectors::computeVectors()
{
    Iop *current = currentFrame();
    const Box box = current->info();
    const FramePlan plan = planForThisFrame();

    raft::VectorFrame result;
    result.x = box.x();
    result.y = box.y();
    result.distances = plan.distances;
    if (box.w() <= 0 || box.h() <= 0)
        return result;

    raft::FrameSet frames;
    const MatteMode &matteMode = kMatteModes[matteMode_];
    const auto fetchMatte = [&](int offset)
    {
        Iop *in = matteAt(offset);
        return in ? raft::nuke::fetchMatte(*in, box, matteMode.channel, matteMode.invert) : torch::Tensor();
    };

    frames.current = raft::nuke::fetchRgb(*current, box);
    frames.currentMatte = fetchMatte(0);
    for (int offset : plan.offsets)
        if (Iop *in = frameAt(offset))
        {
            frames.neighbours[offset] = raft::nuke::fetchRgb(*in, box);
            frames.neighbourMattes[offset] = fetchMatte(offset);
        }
    if (aborted())
        return result;

    const bool fp16 = halfPrecision_ && raft::gpu::deviceInfo().hasFastFp16();
    const auto precision = fp16 ? raft::Precision::Float16 : raft::Precision::Float32;
    auto model = raft::RaftModel::acquire(raft::paths::modelPath(modelFile()), precision);

    raft::FlowEstimator estimator(model, flowSettings());
    result.data = estimator.computeSmartVectors(frames, plan.distances, [this]
                                                { return aborted(); });

    if (releaseVram_)
        raft::gpu::releaseCachedMemory();
    return result;
}

raft::FlowSettings RaftVectors::flowSettings() const
{
    raft::FlowSettings s;
    s.processScale = processScale_;
    s.iterations = iterations_;
    s.inputIsLinear = inputColorspace_ == 0;
    s.autoTileSize = autoTileSize_;
    s.maxTileSize = maxTileSize_;
    s.tileOverlap = tileOverlap_;
    s.matteDilation = matteDilation_;
    return s;
}

std::string RaftVectors::modelFile() const
{
    return std::string("RAFT_") + kVariants[variant_] + ".pt";
}
