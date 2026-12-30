"""Measure the H3 Q/K rotation with and without the subsequent dense attention."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
from torch.nn import functional as F

from ditjet.kernels import rope_pair


@torch.inference_mode()
def benchmark(tokens, iterations):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned GPU")
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(6528 * 2**20 / props.total_memory, 0)
    shape = (1, tokens, 56, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    phase = torch.randn(tokens, 48, device="cuda").repeat(1, 2)
    cos, sin = phase.cos(), phase.sin()

    def eager():
        return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)

    def fused():
        return rope_pair(q, k, cos, sin)

    def run(fn, attention):
        query, key = fn()
        if not attention:
            return query, key
        return (
            F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), v.transpose(1, 2)
            ),
        )

    result = {"gpu_uuid": str(props.uuid), "shape": shape, "iterations": iterations}
    for attention, name in [(False, "rotation"), (True, "rotation_and_sdpa")]:
        if not all(
            torch.equal(a, b)
            for a, b in zip(run(eager, attention), run(fused, attention), strict=True)
        ):
            raise AssertionError("Rotation changed the result")
        for _ in range(5):
            run(eager, attention)
            run(fused, attention)
        torch.cuda.synchronize()
        events = {eager: [], fused: []}
        for i in range(iterations):
            for fn in [eager, fused] if i % 2 == 0 else [fused, eager]:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                run(fn, attention)
                end.record()
                events[fn].append((start, end))
        torch.cuda.synchronize()
        result[name] = {
            fn.__name__ + "_ms": statistics.median(a.elapsed_time(b) for a, b in items)
            for fn, items in events.items()
        }
        result[name]["identical"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=6712)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens <= 0 or args.iterations < 1 or args.output.exists():
        parser.error("Use positive token and iteration counts and a fresh output")
    result = benchmark(args.tokens, args.iterations)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(result)
