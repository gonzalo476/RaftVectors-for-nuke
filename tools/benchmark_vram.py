"""
benchmark_vram.py
=================
Measures peak VRAM and time of an exported RAFT TorchScript model for several
tile sizes, in fp32 and fp16. The numbers are used to calibrate the memory
estimate in src/inference/MemoryBudget.cpp (auto tile size).

Usage:
    python benchmark_vram.py ../models/RAFT_things.pt
"""
import sys
import time

import torch

SIZES = [(256, 256), (512, 512), (768, 768), (1024, 1024), (1280, 720),
         (1024, 1536), (1920, 1080)]


def run(model, h, w, half, iters=12):
    dtype = torch.half if half else torch.float
    a = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    b = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(a, b, iters)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() - base
    return peak, dt


def main():
    path = sys.argv[1]
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}  free {free/2**30:.2f} / {total/2**30:.2f} GiB")
    for half in (True, False):
        model = torch.jit.load(path, map_location="cuda").eval()
        if half:
            model = model.half()
        run(model, 256, 256, half)  # warm-up / JIT profiling
        run(model, 256, 256, half)
        print(f"\n--- {'fp16' if half else 'fp32'} ---")
        print(f"{'size':>11} {'pixels/8^2':>10} {'peak GiB':>9} {'corr GiB':>9} {'sec':>6}")
        for h, w in SIZES:
            n = (h // 8) * (w // 8)
            corr = n * n * (2 if half else 4) * 4 / 3 / 2**30
            try:
                peak, dt = run(model, h, w, half)
                print(f"{w:>5}x{h:<5} {n:>10} {peak/2**30:>9.2f} {corr:>9.2f} {dt:>6.2f}")
            except torch.OutOfMemoryError:
                print(f"{w:>5}x{h:<5} {n:>10}       OOM {corr:>9.2f}")
                torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
