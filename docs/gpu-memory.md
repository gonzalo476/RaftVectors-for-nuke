# GPU memory

## Why RAFT freezes on a 12 GB GPU

RAFT builds an **all-pairs correlation volume** at 1/8 of the input resolution, with
`(H/8 · W/8)²` values, plus a 4-level pooling pyramid (+1/3). Its size grows with the **square**
of the pixel count:

| Frame pair | fp16 (RaftVectors) | fp32 |
|---|---|---|
| 1024×1024 | 0.8 GB | 1.5 GB |
| 1920×1080 | 2.9 GB | 5.6 GB |
| 3840×2160 | ~42 GB | ~84 GB |

*(measured on an RTX 3060 12 GB with `tools/benchmark_vram.py`)*

When a CUDA allocation does not fit, the Windows driver (with the default "CUDA sysmem
fallback policy") moves memory to system RAM over PCIe instead of failing. Everything keeps
running, thousands of times slower, and the render looks frozen.

## What RaftVectors does about it

1. **process scale.** RAFT runs on a downscaled copy (antialiased bilinear, minimum 64 px).
   The resulting flow is resized back to the input format and its values are multiplied by the
   scale ratio. At 0.5 there are 4× fewer pixels and ~16× less correlation memory.
2. **fp16 end to end.** The exported model builds the correlation pyramid in the dtype of the
   features, so the biggest allocation halves in fp16. `1/sqrt(d)` is applied before the matrix
   product to avoid a second copy of the volume. Convex upsampling only runs after the last
   iteration.
3. **VRAM budget and automatic tiling.** Before each frame pair the node computes a budget and
   picks a tile size (below). If the whole processed frame fits, it is not tiled.
4. **OOM retry.** If CUDA still reports out-of-memory, the cache is released and the pair is
   retried with tiles of half the size, down to 128 px.
5. **Release VRAM after each frame** (optional, on by default). Cached blocks are returned to the
   driver, so the viewer and other GPU nodes have them.

## The memory model

Peak memory for one RAFT pass on a `W × H` tile (`src/inference/MemoryBudget.cpp`):

```
cells        = ceil(W/8) · ceil(H/8)
corrPyramid  = cells² · bytesPerValue · 4/3            (2 bytes fp16, 4 bytes fp32)
perPixel     = W · H · (180 B fp16 | 220 B fp32)        encoders, GRU state, upsampling
peak         = (corrPyramid + perPixel) · 1.15          allocator fragmentation margin
```

The per-pixel constants were calibrated with `tools/benchmark_vram.py` on an RTX 3060.

The **budget** is 80 % of the memory this process can get right now:

```
budget = 0.80 · (cudaMemGetInfo free  +  LibTorch cached-but-unused bytes)
```

The free memory comes from the driver, so it already accounts for the Nuke viewer, other
applications and other GPU nodes. The remaining 20 % is headroom for Nuke itself.

**Tile size**: the largest square side (128 … 8192 px, steps of 64) whose estimated peak fits the
budget. Tiles overlap by *overlap* pixels (default 128), and the shared regions are cross-faded
with linear ramps. All tiles have the same size, so LibTorch reuses its allocations.

## Other GPUs

Nothing is hard-coded for 12 GB. The budget is measured on whatever GPU runs the node, and
the tile size follows:

| GPU (free VRAM, estimated) | 1080p at scale 1 | UHD at scale 1 |
|---|---|---|
| 24 GB | whole frame | tiles |
| 12 GB | whole frame | ~3×2 tiles |
| 8 GB | whole frame or 2 tiles | more, smaller tiles |
| 4–6 GB | tiles | many small tiles (use scale 0.5) |

Less VRAM means more tiles: slower, and slightly less accurate for very large motion near
seams, but it does not freeze. GPUs older than Turing (GTX 10xx and earlier) automatically use fp32,
because their fp16 throughput is very low. The model then uses the fp32 constants.

## Measured performance (RTX 3060 12 GB, Nuke 17.1v2)

`n` + `p` of `f01` for one frame:

| Plate | process scale | Tiles | s/frame | Peak VRAM (whole GPU) |
|---|---|---|---|---|
| 1024×436 | 1.0 (fp16) | 1 | 0.34 | — |
| 3840×2160 | 0.5 (fp16) | 1 | 1.84 | — |
| 3840×2160 | 1.0 (fp16) | 3×2 auto | 5.18 | 5.5 GB (incl. 1.4 GB used by the system) |
