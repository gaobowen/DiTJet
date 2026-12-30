"""Run one fixed Ref2VA comparison in an isolated DiTJet process. No workflow code is loaded."""

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import torch
from e2e import PROMPT, check_media

from ditjet import Options, generate
from ditjet.config import FASTH3, VIDEO_DECODERS

PRESETS = {
    "ditjet": ("h3", "euler"),
    "r2v": ("h3", "res20"),
    "h3-r2v": ("h3-convrot", "res20"),
    "omniref": (FASTH3, "pdd8"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def run(args):
    device = torch.device("cuda", 0)
    recipe, out = args.recipe, args.output
    profile = out.with_suffix(".json")
    if out.suffix != ".mp4" or out.exists() or profile.exists():
        raise ValueError("Use a new MP4 output and profile")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned GPU")
    props = torch.cuda.get_device_properties(device)
    if args.allocator_mib:
        torch.cuda.set_per_process_memory_fraction(
            args.allocator_mib * 2**20 / props.total_memory, 0
        )
    denoiser, sampler = PRESETS[recipe]
    opts = Options(
        denoiser=denoiser,
        video_decoder=args.video_decoder,
        fused_rope=args.fused_rope,
        refine_steps=args.refine_steps,
        refine_sigma=args.refine_sigma,
        sampler=sampler,
        weights_dir=args.weights,
        seed=args.seed,
        vram_mib=args.vram_mib,
        reserve_mib=args.reserve_mib,
        reference_image_short_edge=512,
        int8_cache=args.int8_cache if denoiser == "h3" else None,
        full_verify=args.full_verify,
    )
    hardware = {
        "device": props.name,
        "uuid": str(props.uuid),
        "allocator_limit_mib": args.allocator_mib,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    inputs = [{"kind": "image", "sha256": digest(args.reference)}]
    print(recipe, hardware, inputs, flush=True)
    # The original comparison imports the model classes before timing.
    importlib.import_module("ditjet.models")
    start = time.perf_counter()
    report = generate(
        args.model_dir, args.prompt, out, references=[f"image={args.reference}"], options=opts
    )
    elapsed = time.perf_counter() - start
    stages = report["stages"]
    integrity_s = stages["verify"].get("denoiser", {}).get("seconds", 0.0)
    # Keep the two columns comparable with the original benchmark.
    report.update(
        elapsed_s=elapsed - integrity_s,
        extra_weights_sha256_s=integrity_s,
        with_extra_sha256_s=elapsed,
        recipe=recipe,
        hardware=hardware,
        prompt=args.prompt,
        input_sha256=inputs,
        media=check_media(out, opts),
    )
    count = report["steps"]
    assert len(report["sigmas"]) + opts.refine_steps == count + 1
    assert all(x["calls"] == count for x in stages["denoise.denoise"]["layers"])
    with profile.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(recipe, report["elapsed_s"], report["media"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=PRESETS, required=True)
    parser.add_argument("--video-decoder", choices=VIDEO_DECODERS, default="h3")
    parser.add_argument("--fused-rope", action="store_true")
    parser.add_argument("--refine-steps", type=int, default=Options.refine_steps)
    parser.add_argument("--refine-sigma", type=float, default=Options.refine_sigma)
    parser.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/h3-comparison"))
    parser.add_argument("--int8-cache", type=Path, default=Path(".ditjet/int8-cache"))
    parser.add_argument("--allocator-mib", type=int)
    parser.add_argument("--vram-mib", type=int, default=6528)
    parser.add_argument("--reserve-mib", type=int, default=1536)
    parser.add_argument("--full-verify", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
