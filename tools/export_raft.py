"""
export_raft.py
==============
Converts an original RAFT checkpoint (princeton-vl/RAFT, *.pth) into a
TorchScript file (*.pt) that the RaftVectors Nuke node loads with
`torch::jit::load`.

Why a wrapper instead of scripting the original `RAFT` class?
-------------------------------------------------------------
The original `core/raft.py` is not TorchScript-friendly (argparse `args`,
list/tuple inputs to the encoders, a Python `CorrBlock` class, autocast
context managers, scipy imports in utils). `RaftForNuke` below reuses the
*original* sub-modules and weights (feature encoder, context encoder, update
block) and re-implements only the glue code in a scriptable way:

  * Inputs are RGB in [0, 1] (the node handles colorspace), NCHW.
  * Images are padded to a multiple of 8 internally and un-padded on output,
    so the node can send any resolution.
  * The correlation pyramid is built in the dtype of the features, so running
    the model in fp16 halves the size of the all-pairs correlation volume
    (the biggest VRAM consumer in RAFT).
  * Convex upsampling is applied only after the last iteration (the original
    upsamples every iteration for the training loss; inference only needs
    the last one).
  * Optional exclusion masks (exclude1 / exclude2) keep an object out of the
    flow. Nothing is matched from or to an excluded cell (its features are
    zeroed, so its correlation is 0), and the context features under it are
    interpolated from the visible ones, so the network does not see the object
    and extends the motion around it. The weights are the original ones.
    Without masks the result is exactly the original RAFT.

The output is the flow from image1 to image2 in pixels, shape [N, 2, H, W],
channel 0 = dx (right positive), channel 1 = dy (down positive), float32.

Usage
-----
    python export_raft.py --checkpoint raft-things.pth --output RAFT_things.pt
    python export_raft.py --checkpoint raft-things.pth --output RAFT_things.pt --verify

`--verify` runs the original RAFT implementation on the demo frames shipped
with the repository and checks that the exported model gives the same flow.
"""

from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "RAFT"

# RAFT (large) hyper-parameters, fixed by the published checkpoints.
HIDDEN_DIM = 128
CONTEXT_DIM = 128
CORR_LEVELS = 4
CORR_RADIUS = 4

# Fraction of an 8x8 cell that must be visible for RAFT to use it. Measured
# trade-off: higher values lose thin objects that are isolated with a matte
# (at 1.0, anything under ~20 px); lower ones let in an object whose matte is
# a few pixels too small.
MIN_VISIBLE = 0.7


# ─────────────────────────────────────────────────────────────────────────────
# Scriptable pieces
# ─────────────────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """Tensor-only version of RAFT's BasicEncoder (shares its layers/weights)."""

    def __init__(self, basic_encoder: nn.Module):
        super().__init__()
        self.conv1 = basic_encoder.conv1
        self.norm1 = basic_encoder.norm1
        self.relu1 = basic_encoder.relu1
        self.layer1 = basic_encoder.layer1
        self.layer2 = basic_encoder.layer2
        self.layer3 = basic_encoder.layer3
        self.conv2 = basic_encoder.conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.norm1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.conv2(x)


class UpdateBlock(nn.Module):
    """Typed version of RAFT's BasicUpdateBlock (shares its layers/weights)."""

    def __init__(self, basic_update_block: nn.Module):
        super().__init__()
        self.encoder = basic_update_block.encoder
        self.gru = basic_update_block.gru
        self.flow_head = basic_update_block.flow_head
        self.mask = basic_update_block.mask

    def forward(self, net: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor,
                flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        motion_features = self.encoder(flow, corr)
        net = self.gru(net, torch.cat([inp, motion_features], dim=1))
        delta_flow = self.flow_head(net)
        mask = 0.25 * self.mask(net)
        return net, mask, delta_flow


def build_corr_pyramid(fmap1: torch.Tensor, fmap2: torch.Tensor,
                       num_levels: int) -> List[torch.Tensor]:
    """All-pairs correlation volume + avg-pooled pyramid (CorrBlock.__init__).

    The 1/sqrt(d) normalisation is applied to fmap1 *before* the matmul so the
    (HW x HW) volume is allocated only once (dividing afterwards would
    briefly hold two copies of it, doubling peak VRAM).
    """
    b, d, h, w = fmap1.shape
    f1 = fmap1.reshape(b, d, h * w) / math.sqrt(d)
    f2 = fmap2.reshape(b, d, h * w)
    corr = torch.matmul(f1.transpose(1, 2), f2)
    corr = corr.reshape(b * h * w, 1, h, w)

    pyramid = [corr]
    for _ in range(num_levels - 1):
        corr = F.avg_pool2d(corr, 2, stride=2)
        pyramid.append(corr)
    return pyramid


def lookup_corr(pyramid: List[torch.Tensor], coords: torch.Tensor,
                radius: int) -> torch.Tensor:
    """Samples a (2r+1)^2 window around `coords` at every level (CorrBlock.__call__)."""
    coords = coords.permute(0, 2, 3, 1)
    b, h, w, _ = coords.shape

    r = radius
    offsets = torch.linspace(-r, r, 2 * r + 1, device=coords.device, dtype=coords.dtype)
    # Same (dy, dx) ordering as the original code: the trained weights depend on it.
    delta = torch.stack(torch.meshgrid(offsets, offsets, indexing="ij"), dim=-1)
    delta = delta.view(1, 2 * r + 1, 2 * r + 1, 2)

    out: List[torch.Tensor] = []
    for i, corr in enumerate(pyramid):
        centroid = coords.reshape(b * h * w, 1, 1, 2) / (2 ** i)
        sample_xy = centroid + delta

        lvl_h, lvl_w = corr.shape[-2], corr.shape[-1]
        gx, gy = sample_xy.split([1, 1], dim=-1)
        gx = 2 * gx / max(lvl_w - 1, 1) - 1
        gy = 2 * gy / max(lvl_h - 1, 1) - 1
        grid = torch.cat([gx, gy], dim=-1).to(corr.dtype)

        sampled = F.grid_sample(corr, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=True)
        out.append(sampled.view(b, h, w, -1))

    return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()


def coords_grid(n: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(h, device=device),
                            torch.arange(w, device=device), indexing="ij")
    return torch.stack([xs, ys], dim=0).float()[None].repeat(n, 1, 1, 1)


def halve(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(x, 2, stride=2, ceil_mode=True, count_include_pad=False)


def relax(values: torch.Tensor, hole: torch.Tensor, x: torch.Tensor, iterations: int) -> torch.Tensor:
    """Jacobi iterations: every hole pixel becomes the mean of its 4 neighbours."""
    h, w = x.shape[-2], x.shape[-1]
    for _ in range(iterations):
        p = F.pad(x, [1, 1, 1, 1], mode="replicate")
        mean = 0.25 * (p[:, :, 0:h, 1:w + 1] + p[:, :, 2:h + 2, 1:w + 1]
                       + p[:, :, 1:h + 1, 0:w] + p[:, :, 1:h + 1, 2:w + 2])
        x = torch.where(hole, mean, values)
    return x


def fill_holes(values: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """Smooth interpolation of `values` under `hole` [N, 1, H, W] bool, coarse to
    fine. Same algorithm as src/inference/HoleFill.cpp (which fills the flow)."""
    levels: List[torch.Tensor] = [values]
    holes: List[torch.Tensor] = [hole]
    while min(levels[-1].shape[-2], levels[-1].shape[-1]) > 4:
        weight = torch.logical_not(holes[-1]).to(values.dtype)
        coarse_weight = halve(weight)
        levels.append(halve(levels[-1] * weight) / coarse_weight.clamp_min(1e-6))
        holes.append(coarse_weight <= 0.0)

    weight = torch.logical_not(holes[-1]).to(values.dtype)
    mean = (levels[-1] * weight).sum(dim=[2, 3], keepdim=True) / weight.sum(dim=[2, 3], keepdim=True).clamp_min(1.0)
    x = relax(levels[-1], holes[-1], torch.where(holes[-1], mean, levels[-1]), 64)
    for i in range(len(levels) - 2, -1, -1):
        size = [levels[i].shape[-2], levels[i].shape[-1]]
        guess = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = relax(levels[i], holes[i], torch.where(holes[i], guess, levels[i]), 16)
    return x


class RaftForNuke(nn.Module):
    """Scriptable RAFT inference wrapper. See module docstring for the contract."""

    def __init__(self, fnet: nn.Module, cnet: nn.Module, update_block: nn.Module):
        super().__init__()
        self.fnet = Encoder(fnet)
        self.cnet = Encoder(cnet)
        self.update_block = UpdateBlock(update_block)
        self.hidden_dim = HIDDEN_DIM
        self.context_dim = CONTEXT_DIM
        self.corr_levels = CORR_LEVELS
        self.corr_radius = CORR_RADIUS
        self.min_visible = MIN_VISIBLE

    def _pad_to_multiple_of_8(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        pad = [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]
        return F.pad(x, pad, mode="replicate"), pad

    def _excluded_cells(self, mask: torch.Tensor) -> torch.Tensor:
        """Pixel mask -> [N, 1, H/8, W/8] bool: cells with too few visible pixels."""
        padded, _ = self._pad_to_multiple_of_8((mask > 0.5).float())
        return F.avg_pool2d(padded, 8, stride=8) > 1.0 - self.min_visible

    def _upsample_flow(self, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Convex upsampling of a 1/8 resolution flow (RAFT.upsample_flow)."""
        n, _, h, w = flow.shape
        mask = torch.softmax(mask.view(n, 1, 9, 8, 8, h, w), dim=2)
        up = F.unfold(8 * flow, [3, 3], padding=1).view(n, 2, 9, 1, 1, h, w)
        up = torch.sum(mask * up, dim=2).permute(0, 1, 4, 2, 5, 3)
        return up.reshape(n, 2, 8 * h, 8 * w)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor,
                iters: int = 12, exclude1: Optional[torch.Tensor] = None,
                exclude2: Optional[torch.Tensor] = None) -> torch.Tensor:
        dtype = image1.dtype

        # [0, 1] -> [-1, 1]  (original code: 2 * (img / 255) - 1)
        image1 = 2 * image1.clamp(0.0, 1.0) - 1
        image2 = 2 * image2.clamp(0.0, 1.0) - 1

        image1, pad = self._pad_to_multiple_of_8(image1)
        image2, _ = self._pad_to_multiple_of_8(image2)
        n, _, h, w = image1.shape

        # Feature + context encoders
        fmaps = self.fnet(torch.cat([image1, image2], dim=0))
        fmap1, fmap2 = fmaps.split([n, n], dim=0)
        if exclude1 is not None:
            fmap1 = fmap1.masked_fill(self._excluded_cells(exclude1), 0.0)
        if exclude2 is not None:
            fmap2 = fmap2.masked_fill(self._excluded_cells(exclude2), 0.0)
        pyramid = build_corr_pyramid(fmap1, fmap2, self.corr_levels)
        del fmaps, fmap1, fmap2

        context = self.cnet(image1)
        if exclude1 is not None:
            context = fill_holes(context.float(), self._excluded_cells(exclude1)).to(dtype)
        net, inp = context.split([self.hidden_dim, self.context_dim], dim=1)
        net = torch.tanh(net)
        inp = torch.relu(inp)

        # Iterative refinement at 1/8 resolution (coords kept in fp32)
        coords0 = coords_grid(n, h // 8, w // 8, image1.device)
        coords1 = coords0.clone()
        up_mask = torch.zeros(0)
        for _ in range(iters):
            corr = lookup_corr(pyramid, coords1, self.corr_radius).to(dtype)
            flow = (coords1 - coords0).to(dtype)
            net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)
            coords1 = coords1 + delta_flow.float()

        flow_up = self._upsample_flow((coords1 - coords0).to(dtype), up_mask).float()

        # Remove padding
        return flow_up[..., pad[2]:h - pad[3], pad[0]:w - pad[1]]


# ─────────────────────────────────────────────────────────────────────────────
# Build / export / verify
# ─────────────────────────────────────────────────────────────────────────────
def import_original_raft():
    """Makes `third_party/RAFT/core` importable (it uses flat imports)."""
    core = REPO_ROOT / "core"
    if not core.is_dir():
        sys.exit(f"RAFT repository not found at {REPO_ROOT}")
    sys.path.insert(0, str(core))
    # utils.utils imports scipy only for training helpers we never call.
    if "scipy" not in sys.modules:
        try:
            import scipy  # noqa: F401
        except ImportError:
            scipy_stub = types.ModuleType("scipy")
            scipy_stub.interpolate = types.ModuleType("scipy.interpolate")
            sys.modules["scipy"] = scipy_stub
            sys.modules["scipy.interpolate"] = scipy_stub.interpolate


def load_original_raft(checkpoint: Path) -> nn.Module:
    import_original_raft()
    from raft import RAFT  # type: ignore

    args = argparse.Namespace(small=False, mixed_precision=False,
                              alternate_corr=False, dropout=0)
    model = RAFT(args)
    try:
        # Safe loading (tensors only), available since torch 1.13.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        # torch 1.12 (Nuke 14.0): no weights_only. The checkpoints are the
        # official princeton-vl files downloaded by download_checkpoints.ps1.
        state = torch.load(checkpoint, map_location="cpu")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.eval()


def export(checkpoint: Path, output: Path) -> torch.jit.ScriptModule:
    raft = load_original_raft(checkpoint)
    wrapper = RaftForNuke(raft.fnet, raft.cnet, raft.update_block).eval()

    scripted = torch.jit.script(wrapper)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))
    print(f"Saved TorchScript model: {output}")
    return scripted


def verify(checkpoint: Path, exported: Path) -> None:
    """Compares the exported model against the original implementation."""
    from PIL import Image  # only needed for verification
    import numpy as np

    frames = sorted((REPO_ROOT / "demo-frames").glob("*.png"))[:2]
    imgs = [torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1)
            .float()[None] for f in frames]
    # Odd crop to exercise padding.
    imgs = [im[..., :203, :317] for im in imgs]

    original = load_original_raft(checkpoint)
    scripted = torch.jit.load(str(exported))

    with torch.no_grad():
        from utils.utils import InputPadder  # type: ignore
        padder = InputPadder(imgs[0].shape, mode="sintel")
        a, b = padder.pad(imgs[0], imgs[1])
        _, ref = original(a, b, iters=12, test_mode=True)
        ref = padder.unpad(ref)
        out = scripted(imgs[0] / 255.0, imgs[1] / 255.0, 12)

    err = (out - ref).abs()
    print(f"Verify on {frames[0].name}/{frames[1].name} crop {tuple(out.shape)}: "
          f"max abs diff = {err.max():.5f} px, mean = {err.mean():.6f} px, "
          f"flow magnitude mean = {ref.norm(dim=1).mean():.3f} px")
    if err.max() > 1e-2:
        sys.exit("Verification FAILED: exported model differs from original RAFT")
    print("Verification OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    export(args.checkpoint, args.output)
    if args.verify:
        verify(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
