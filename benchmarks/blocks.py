"""Time H3 FFN and dense attention fusions on the same packed weights, without swaps."""

import argparse
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import torch
from diffusers.models.attention import FeedForward
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

from ditjet.attention import ChunkedAttention
from ditjet.config import MIB
from ditjet.models import ChunkedFF
from ditjet.quant import quantize


def measure(fn, repeats):
    for _ in range(3):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    events[0].record()
    for event in events[1:]:
        fn()
        event.record()
    events[-1].synchronize()
    return {
        "median_ms": median(a.elapsed_time(b) for a, b in pairwise(events)),
        "peak_extra_mib": (torch.cuda.max_memory_allocated() - start) / MIB,
    }


def compare(name, base, fast, repeats):
    before = measure(base, repeats)
    after = measure(fast, repeats)
    a, b = base().float(), fast().float()
    error = (a - b).abs()
    if not error.isfinite().all():
        raise RuntimeError("Non-finite fused block output")
    return {
        "block": name,
        "before": before,
        "after": after,
        "max_abs": error.max().item(),
        "mean_abs": error.mean().item(),
    }


@torch.inference_mode()
def benchmark(tokens, repeats):
    if torch.cuda.device_count() != 1 or min(tokens, repeats) < 1:
        raise ValueError("Select one GPU, positive token and repeat counts")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(6528 * MIB / props.total_memory)
    torch.manual_seed(42)
    x = torch.randn(1, tokens, 5376, dtype=torch.bfloat16, device="cuda")
    rows = []
    for mode in ("int4", "int8"):
        ff = (
            FeedForward(5376, inner_dim=14336, activation_fn="swiglu", bias=False).bfloat16().eval()
        )
        quantize(ff, mode, "cuda")
        ff.cuda()
        base, fast = ChunkedFF(ff), ChunkedFF(ff, fast_stats={})
        rows.append(compare("ffn_" + mode, lambda f=base: f(x), lambda f=fast: f(x), repeats))
        del base, fast, ff
    a = MiniMaxH3Attention(5376, 56, 128).bfloat16().eval()
    quantize(a, "int8", "cuda")
    a.cuda()
    angles = torch.randn(tokens, 48, device="cuda").repeat(1, 2)
    rope = angles.cos(), angles.sin()
    base, fast = ChunkedAttention(4096), ChunkedAttention(4096, fast_stats={})
    rows.append(compare("attention", lambda: base(a, x, rope), lambda: fast(a, x, rope), repeats))
    return {"gpu_uuid": str(props.uuid), "tokens": tokens, "repeats": repeats, "runs": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output file")
    data = benchmark(args.tokens, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
