# Architecture

The code is split so that each file has one job. The Nuke node contains no AI logic, and the
inference code knows nothing about Nuke.

## Source layout

```
src/
├── RaftVectors.h/.cpp        The Nuke node: knobs, input at several frames via split_input,
│                             which layers exist on this frame, copy vectors into the ImagePlane.
├── nuke/ImageTensor          ImagePlane ⇄ torch::Tensor (the only place with the vertical flip)
├── inference/
│   ├── FlowEstimator         Pipeline: upload → linear→sRGB → downscale → RAFT (tiled)
│   │                         → upscale + rescale values → Nuke convention (+v up)
│   ├── HoleFill              Smooth fill of the vectors excluded by the matte
│   ├── RaftModel             Loads the TorchScript model in fp16/fp32; shared process-wide
│   ├── TileGrid              Overlapping tile grid + cross-fade weights
│   └── MemoryBudget          RAFT VRAM model → automatic tile size
├── gpu/CudaDevice            GPU name/VRAM/compute capability/driver version, free VRAM,
│                             releasing LibTorch's cache (CUDA loaded dynamically)
└── core/
    ├── FlowCache             Small LRU cache keyed by the Op hash
    ├── PluginPaths           Location of the DLL and models/ (wide, Unicode-safe paths)
    ├── Version.h             Plugin version and the Nuke version it was built for
    ├── TorchCompat.h         The few LibTorch API differences between Nuke versions
    └── Log.h                 Debug logging, compiled out of release builds
cmake/
├── FindNuke.cmake            Locates the Nuke NDK (DDImage)
└── FindNukeTorch.cmake       LibTorch headers/import libs from the pip wheel (see building.md)
nuke/menu.py                  Adds Nodes ▸ Filter ▸ RaftVectors
packaging/                    installer/RaftVectors.iss (setup.exe), zip install scripts, readmes
tools/                        Per-version build, model export, VRAM benchmark, ABI check, release script
nuke_versions.json            Supported Nuke versions: LibTorch, CUDA, MSVC toolset, installer AppId
```

## Data flow of one frame

```
Input ──split_input──► t, t±1, t±2, t±4 … t±64   (only the neighbours this frame needs are read)
                         │
              RaftVectors::computeVectors()
                         │  fetchRgb() for t and each neighbour → [1,3,H,W] float, top-down
                         ▼
              FlowEstimator::computeSmartVectors()   (GPU), for each active distance K:
                ├─ n = −RAFT(t → t−K)
                ├─ p = −RAFT(t → t+K)
                └─ matte: drop the excluded vectors and fill them (HoleFill)
                         │  [4·L, H, W] on the CPU, Nuke convention
                         ▼
              FlowCache (key = Op hash) ──► renderStripe() ──► smartvector_fKK_v01 planes
```

## Design decisions

**PlanarIop with full planes.** Optical flow needs whole frames, so the node renders full
planes (`renderFullPlanes() == true`, no stripes). Nuke calls `renderStripe` once per layer
(at most 4 channels per plane). All layers of a frame come from one computation stored in
`FlowCache`, so the first layer computes and the others are cache hits. A static mutex with a
double-checked lookup makes threads asking for the same frame wait instead of computing twice.

**Two inputs, many frames.** `split_input` returns, for the source and for the optional matte, `1 + 2 · 7` slots: `t`, then `(t − K, t + K)`
for `K = 1, 2, 4 … 64`. `inputContext` shifts the frame per slot. `planForThisFrame()` decides
which distances are active on this frame (aligned to the first frame) and which neighbours
exist inside the clip. `getRequests` only requests those.

**The matte acts inside RAFT and on the vectors, not on the image.** Painting the object out
before RAFT (flat grey, or a smooth fill) was tested and gives worse vectors, because RAFT tracks
the moving hole. Instead, the exported model zeroes the matching features of excluded cells, so
nothing correlates with them, and interpolates the context features under them from the visible
ones. Afterwards `discardExcluded` replaces the vectors of excluded and covered pixels with
`fillHoles`, which solves Laplace's equation coarse-to-fine and so continues affine motion
through the gap. Tiles that are completely excluded skip RAFT.

**Vectors only.** `_validate` sets the output channels to the vector layers alone, so rgba and
every other input channel read as black downstream. The plate reaches VectorDistort through its
own `src` input.

**Shared models.** Nuke creates many Op instances per node (one per output context), so
`RaftModel::acquire` keeps one loaded model per (file, precision) for the whole process,
instead of one per Op (which would multiply the VRAM). Inference is serialised with a mutex.

**No CUDA toolkit dependency.** `CudaDevice` loads `nvcuda.dll` (driver API) and
the CUDA runtime of that Nuke (`cudart64_12.dll` in 17.x, `cudart64_110.dll` in 14.0 to 16.1) dynamically for device info and free memory. LibTorch's CUDA
backend is made available with `LoadLibrary("torch_cuda.dll")`. The plugin only links against
`c10`, `c10_cuda`, `torch_cpu` and `DDImage`.

**Unicode-safe paths.** The plugin directory comes from `GetModuleFileNameW`, and the model is
opened with a wide-path `std::ifstream` and passed to `torch::jit::load` as a stream. Note that
Nuke itself (14.0 and 17.1 at least) cannot load plugins from non-ASCII paths (see [installation.md](installation.md)).

**Silent release builds.** `raft::log::info` compiles to nothing unless `RAFT_VERBOSE_LOG` is
defined. `tools/make_release.ps1` refuses to package a DLL that contains log strings.

**Error reporting.** OOM, LibTorch and other exceptions are turned into Nuke node errors
(`error(...)`) with an actionable message, and the plane is filled with zeros.

## The TorchScript model

`tools/export_raft.py` wraps the **original** RAFT modules and weights (feature encoder,
context encoder, update block) in a scriptable `RaftForNuke` module. Only the glue code is
reimplemented. Contract:

```
flow = model(image1, image2, iters, exclude1 = None, exclude2 = None)
  image1, image2 : [N, 3, H, W] RGB in [0, 1], top-down rows, any H/W (padded to /8 internally)
  exclude1/2     : optional [N, 1, H, W] masks of the pixels to ignore in each image (matte)
  flow           : [N, 2, H, W] float32 pixels, image1 → image2, dx right+, dy down+
```

Differences from the original that do not change results: the correlation pyramid is built in
the feature dtype, `1/sqrt(d)` is applied before the matmul, and convex upsampling runs only
after the last iteration. The maximum difference from the original PyTorch RAFT is 0.00018 px
(`--verify`).
