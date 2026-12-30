"""Time H3 W8A16 and W4A16 projections on one selected GPU, excluding compilation and quantization."""

import argparse
import json
from itertools import pairwise
from statistics import median

import torch
from torch import nn

from ditjet.quant import PackedLinear


@torch.inference_mode()
def measure(layer, x, iterations):
    results = {}
    layer.kernel = "torch"
    baseline = layer(x)
    for kernel in ("torch", "fused", "gemm"):
        layer.kernel = kernel
        layer.counters.clear()
        for _ in range(4):
            output = layer(x)
        error = (output.float() - baseline.float()).abs()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations + 1)]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_bytes = torch.cuda.memory_allocated()
        events[0].record()
        for event in events[1:]:
            layer(x)
            event.record()
        events[-1].synchronize()
        results[kernel] = {
            "peak_extra_mib": (torch.cuda.max_memory_allocated() - start_bytes) / 2**20,
            "median_ms": median(a.elapsed_time(b) for a, b in pairwise(events)),
            "calls_including_warmup": layer.counters.copy(),
            "max_abs_error": error.max().item(),
            "mean_abs_error": error.mean().item(),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--mode", choices=("int8", "int4"), default="int8")
    args = parser.parse_args()
    if args.iterations < 1 or torch.cuda.device_count() != 1:
        parser.error("Select exactly one GPU and a positive iteration count")
    torch.manual_seed(42)
    runs = []
    for k, n, rows in (
        (5376, 7168, (32, 64, 1024, 4096)),
        (5376, 28672, (1024,)),
        (14336, 5376, (1024,)),
    ):
        layer = PackedLinear(
            nn.Linear(k, n, bias=False, dtype=torch.bfloat16), args.mode, "cuda"
        ).cuda()
        for m in rows:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            runs.append({"m": m, "k": k, "n": n, **measure(layer, x, args.iterations)})
    print(
        json.dumps(
            {
                "uuid": str(torch.cuda.get_device_properties(0).uuid),
                "iterations": args.iterations,
                "mode": args.mode,
                "runs": runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
