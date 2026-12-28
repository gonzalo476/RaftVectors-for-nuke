# Smart vector convention

RaftVectors writes the same layers, with the same meaning, as Nuke's own **SmartVector** node,
so VectorDistort, VectorCornerPin and VectorToMotion treat its output exactly like
SmartVector's. The convention below was verified against SmartVector with a synthetic plate
of known motion: an accelerating checkerboard, so constant-velocity shortcuts cannot hide an
off-by-one-frame error.

## Channels

For every frame distance `K` the node writes a layer `smartvector_fKK_v01` with four channels:

| Channel | Meaning at frame `t` |
|---|---|
| `n_u`, `n_v` | Motion **from `t − K` to `t`**: the pixel at `x` was at `x − n` on frame `t − K` |
| `p_u`, `p_v` | **Minus** the motion from `t` to `t + K`: the pixel at `x` will be at `x − p` on frame `t + K` |

- Units are pixels of the **full-resolution** input, whatever *process scale* is used.
- `u` is positive to the right and `v` is positive **up** (Nuke's y axis).
- On the first frame of the clip `n = 0`; on the last frame `p = 0`.

In terms of RAFT, which returns the flow `F(a → b)` in pixels with y pointing down:

```
n(t) = −F(t → t−K)        p(t) = −F(t → t+K)
u    =  dx · (input width  / processed width)
v    = −dy · (input height / processed height)
```

## Frame distances (`f01`, `f02`, `f04` … `f64`)

*max frame distance* chooses the largest `K`. Layers `f01, f02, f04 … fK` are all produced.
As in SmartVector, layer `fKK` only holds data on frames where `(frame − first frame)` is a
multiple of `K`; on other frames it is 0.

This lets VectorDistort jump `K` frames at a time. Set its *frame distance* to the same value:
warping from frame 1 to 33 then takes two 16-frame steps and one 1-frame step instead of 32
single steps, which accumulates much less drift.

Cost: each extra level only adds work on the frames it is aligned to. Going from 1 to 4 frames
adds about +50 % render time. The default is 1 frame (only `f01`), the fastest option.

The node reads the input at `t`, `t ± 1`, `t ± 2`, `t ± 4` … `t ± 64` through Nuke's
`split_input`, but on each frame it only fetches the neighbours that frame actually needs.

## Excluding objects with a matte

When an object passes in front of the one you need, RAFT tracks that object. The *Matte* knob
keeps it out of the vectors. It has the same options as SmartVector: the alpha of the source, or
the luminance or alpha of the *Matte* input.

- **White is excluded.** The *Inverted* options exclude black, so a matte of the object you
  want keeps only that object.
- The matte must follow the object on every frame, like the plate does. It is read at `t` and at `t ± K`.
- Values above 0.1 count as excluded, so soft and motion-blurred edges are included.

The matte acts twice:

1. **Inside RAFT.** Excluded pixels are never matched, in either frame, and the network does not
   see their content. It works from the visible pixels only, with the original weights.
2. **On the result.** Vectors are discarded where the pixel is under the matte at `t`, and where
   it lands under the matte at `t ± K` (visible now, covered on the other frame). The gap is
   filled with a smooth interpolation of the vectors around it. Translation, rotation and scale
   are continued through the gap.

What is behind the object is not visible on that frame, so its motion is an estimate. It is good
behind thin objects and for rigid motion. Behind a large object, cloth or skin that deforms on its
own comes out smoother than it really is.

RAFT works in cells of 8 × 8 processed pixels. An object isolated with an *Inverted* option must be
at least about 20 processed pixels thick (40 input pixels at scale 0.5). If it is thinner, raise
*process scale*: a 22 px bar moving 24 px per frame fails at 0.5 and is within 1 px at 0.75.

*matte dilation* is usually not needed. Raise it if the matte does not cover the whole object, its
motion blur or its shadow.

Mean error in pixels against a known motion, with a textured object that crosses the plate the
opposite way. The plate is 640×368, scale 1, and it rotates, scales, moves and deforms by up to
3 px per frame. 1.1.0 only did step 2, with a dilation of 8 processed pixels:

| Matte | Area | No matte | 1.1.0 | Now, `things` | Now, `sintel` |
|---|---|---|---|---|---|
| Thin cross, 1 frame | under the matte | 19.9 / 19.2 | 2.41 / 2.73 | 1.20 | 0.79 |
| | 16 px around it | 3.05 / 3.16 | 1.90 / 2.17 | 0.92 | 0.62 |
| Ellipse, 1 frame | under the matte | 25.1 / 25.1 | 3.28 / 3.20 | 3.13 | 2.98 |
| | 16 px around it | 2.28 / 1.78 | 1.01 / 0.88 | 0.98 | 0.79 |
| Inverted, keep only the cross, 1 frame | on the cross | 6.23 / 7.06 | 2.31 / 1.61 | 0.14 | 0.25 |
| Inverted, keep only the cross, 3 frames | on the cross | 60.1 / 49.6 | 45.3 / 24.8 | 0.22 | 0.45 |

(*No matte* and *1.1.0* are `things` / `sintel`.)

If the object covers the border between two different motions, for example an arm and the
background, the fill blends both. Limit the matte to what is needed.

## Comparison with the Cattery RAFT gizmo

The Cattery RAFT setup maps `n = F(t → t+1)` and `p = F(t → t−1)`. With constant velocity that
looks almost right, but it is **one frame late**. VectorDistort then accumulates an error that
grows with every frame of the warp; this was the drift observed on a 13-frame patch. RaftVectors
uses the SmartVector convention above, so the patch sticks like it does with SmartVector.

## Drift measurements

Reference frame 16 warped with VectorDistort up to frame 25 on the RAFT demo frames. Values
are the mean absolute error against the real frame (lower is better):

| Frame | No warp | SmartVector fd1 | SmartVector fd4 | RAFT `things` fd1 | RAFT `sintel` fd4 |
|---|---|---|---|---|---|
| 17 | 0.047 | 0.015 | 0.017 | 0.014 | 0.016 |
| 20 | 0.085 | 0.029 | 0.025 | 0.025 | 0.023 |
| 22 | 0.104 | 0.039 | 0.041 | 0.036 | 0.034 |
| 25 | 0.139 | 0.057 | 0.049 | 0.059 | 0.058 |

`fd` = frame distance used both when generating and in VectorDistort.

## Accuracy of the exported model

RaftVectors in Nuke compared with the original PyTorch RAFT, on demo frame 1024×436:

| Mode | Mean error | p95 |
|---|---|---|
| fp32, scale 1 | 0.0003 px | 0.0008 px |
| fp16, scale 1 | 0.007 px | 0.019 px |
| fp32, forced 512 px tiles | 0.074 px | 0.198 px |
| fp16, scale 0.5 | 0.22 px | 0.73 px |

## Choosing a model

| Model | Trained on | Use for |
|---|---|---|
| `sintel` | FlyingChairs → FlyingThings → Sintel (+KITTI, HD1K) | People, cloth, motion blur. Try it first for characters |
| `things` | FlyingChairs → FlyingThings | General purpose (default) |
| `kitti` | … → KITTI | Driving / car-mounted footage |
| `chairs` | FlyingChairs only | Reference only |
