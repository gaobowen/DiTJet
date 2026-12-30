"""Measure extra allocation and latency for one H3 attention layer on synthetic inputs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

from ditjet.attention import ChunkedAttention
from ditjet.config import MIB
from ditjet.quant import quantize


@torch.inference_mode()
def benchmark(tokens, chunks, repeats):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned GPU")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(6528 * MIB / props.total_memory)
    torch.manual_seed(42)
    with torch.device("cuda"):
        layer = MiniMaxH3Attention(5376, 56, 128).bfloat16().eval()
    quantize(layer, "int8", "cuda")
    layer.cuda()
    original = layer.processor
    rows = []
    for n in tokens:
        x = torch.randn(1, n, 5376, device="cuda", dtype=torch.bfloat16)
        angles = torch.randn(n, 48, device="cuda").repeat(1, 2)
        rope = angles.cos(), angles.sin()
        reference = None
        for size in [0, *chunks]:
            layer.set_processor(ChunkedAttention(size) if size else original)
            layer(x, rope)
            torch.cuda.synchronize()
            samples = []
            for _ in range(repeats):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                start.record()
                result = layer(x, rope)
                end.record()
                end.synchronize()
                samples.append((start.elapsed_time(end), torch.cuda.max_memory_allocated() - base))
                del result
            y = layer(x, rope)
            if reference is None:
                reference = y
            rows.append(
                {
                    "tokens": n,
                    "chunk": size,
                    "extra_peak_mib": max(b for _, b in samples) / MIB,
                    "median_ms": statistics.median(t for t, _ in samples),
                    "max_abs_vs_original": (y - reference).abs().max().item(),
                }
            )
            del y
        del reference, x, angles, rope
    return {"device": props.name, "gpu_uuid": str(props.uuid), "repeats": repeats, "runs": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, nargs="+", default=[8192, 16384])
    p.add_argument("--chunks", type=int, nargs="+", default=[4096, 2048])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(*args.tokens, *args.chunks, args.repeats) < 1:
        p.error("Expected positive token counts, chunks and repeats")
    if args.output.exists():
        raise FileExistsError(args.output)
    report = benchmark(args.tokens, args.chunks, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
