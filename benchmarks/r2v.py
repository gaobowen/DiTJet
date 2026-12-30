"""Run one fixed Ref2VA comparison in an isolated DiTJet process. No workflow code is loaded."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from diffusers import MiniMaxH3Scheduler
from e2e import PROMPT, check_media

from ditjet import Options, engine
from ditjet.checkpoint import MANIFEST, verify
from ditjet.memory import stage
from ditjet.models import build_pipeline, load_module

ASSETS = {
    "h3": (
        "Comfy-Org/MiniMax-H3",
        "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
    ),
    "omni": (
        "FastVideo/FastH3-Omni-Comfy",
        "82eff2a6eee6c962846879f4bab52610a4df24d3",
        "diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors",
        "851b2dc9670ed864b7f1e951ac9da047d83b1c04ded9bfcc1a9e5bba0ee33f80",
    ),
}
PRESETS = {
    "ditjet": (49, None),
    # Sampling-only control using the same original H3 cache as "ditjet".
    "r2v": (20, None),
    "h3-r2v": (20, "h3"),
    "omniref": (8, "omni"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pdd_grid(shift):
    # 32 integration intervals on the student's [0, 0.999] base clock.
    u = torch.linspace(1.0, 0.0, 33, dtype=torch.float64)
    return 0.999 * shift * u / (1 + (shift - 1) * u)


class R2VSchedule(MiniMaxH3Scheduler):
    """H3 data-ward velocities, with RES multistep on the common video clock."""

    def set_timesteps(self, num_inference_steps, device=None, **kwargs):
        if self.recipe != "omniref":
            super().set_timesteps(num_inference_steps, device)
            self.previous = None
            self.index = 0
            self.video = torch.linspace(1, 0, num_inference_steps, dtype=torch.float64)
            self.video = (12 * self.video / (1 + 11 * self.video)).tolist()
        else:
            super().set_timesteps(device=device, sigmas=pdd_grid(self.shift)[::4])

    def step(self, model_output, timestep, sample, **kwargs):
        if self.recipe == "omniref":
            return super().step(model_output, timestep, sample, **kwargs)
        i = self.index
        current, after = self.video[i : i + 2]
        clean = sample + self.sigmas[i] * model_output
        update = sample + (self.sigmas[i] - self.sigmas[i + 1]) * model_output
        if after and self.previous is not None:
            h = math.log(current / after)
            prev_h = math.log(self.video[i - 1] / current)
            # The packed AV representation scales the clean audio by 12 / 3.
            ratio = 12 / self.shift
            factor = ratio / (ratio * (1 - after) + after)
            update = update + factor * ((h + math.expm1(-h)) / prev_h) * (clean - self.previous)
        self.previous = clean
        self.index += 1
        return (update,)


def schedule(recipe, shift):
    scheduler = R2VSchedule(shift=shift, shift_provided_sigmas=False)
    scheduler.recipe = recipe
    return scheduler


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
    count, asset = PRESETS[recipe]
    integrity_s = 0.0
    if asset:
        _, _, filename, expected = ASSETS[asset]
        path = args.weights / filename
        preflight = time.perf_counter()
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Unexpected weights for {asset}")
        integrity_s = time.perf_counter() - preflight
    root = args.model_dir.resolve()
    if out.resolve().is_relative_to(root) or args.int8_cache.resolve().is_relative_to(root):
        raise ValueError("Keep output and cache outside the model tree")
    # ConvRot exports supply prepacked INT8 weights. Bypass H3 runtime quantization.
    opts = Options(
        steps=count + 1,
        seed=args.seed,
        vram_mib=args.vram_mib,
        reserve_mib=args.reserve_mib,
        reference_image_short_edge=512,
        quantization="bf16" if asset else "int8",
        int8_cache=None if asset else args.int8_cache,
    )
    stages = {}
    report = {
        "workflow": "ref2va",
        "recipe": recipe,
        "extra_weights_sha256_s": integrity_s,
        "revision": MANIFEST["revision"],
        "options": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(opts).items()},
        "weight_format": "INT8 ConvRot" if asset else "INT8 per output channel",
        "assets": {asset: ASSETS[asset]} if asset else {},
        "prompt": PROMPT,
        "input_sha256": [{"kind": "image", "sha256": digest(args.reference)}],
        "hardware": {
            "device": props.name,
            "uuid": str(props.uuid),
            "allocator_limit_mib": args.allocator_mib,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
        "stages": stages,
        "steps": count,
    }
    print(recipe, report["hardware"], report["input_sha256"], flush=True)
    start = time.perf_counter()
    state = engine._state(PROMPT, opts, references=[f"image={args.reference}"])
    with stage("verify", stages, device) as stats:
        stats.update(verify(root, "ref2va", reuse=True))
    pipe = build_pipeline(root, "ref2va", device)
    if recipe != "ditjet":
        pipe.scheduler = schedule(recipe, 12.0)
        pipe.audio_scheduler = schedule(recipe, 3.0)

    def load(name):
        if name == "transformer_ref" and asset:
            from h3_convrot import load_convrot

            return load_convrot(root, path, state, report, pdd_grid if asset == "omni" else None)
        return load_module(root / name)

    engine._run(pipe, state, "ref2va", load, opts, stages)
    with stage("export", stages, device):
        engine._export(state, out)
    report["elapsed_s"] = time.perf_counter() - start
    report["with_extra_sha256_s"] = report["elapsed_s"] + integrity_s
    report["media"] = check_media(out, opts)
    report["sigmas"] = pipe.scheduler.sigmas.tolist()
    assert len(report["sigmas"]) == count + 1
    assert all(x["calls"] == count for x in stages["denoise.denoise"]["layers"])
    with profile.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(recipe, report["elapsed_s"], report["media"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=PRESETS, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/h3-comparison"))
    parser.add_argument("--int8-cache", type=Path, default=Path(".ditjet/int8-cache"))
    parser.add_argument("--allocator-mib", type=int)
    parser.add_argument("--vram-mib", type=int, default=6528)
    parser.add_argument("--reserve-mib", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
