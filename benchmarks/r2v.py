"""Run one fixed Ref2VA comparison in an isolated DiTJet process. No workflow code is loaded."""

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import torch
from e2e import PROMPT, check_media
from reference_cases import CASES, images

from ditjet import Options, generate
from ditjet.config import DIT_MODES, FASTH3, INT8_KERNELS, TEXT_MODES, VIDEO_DECODERS, VRAM_PROFILES

PRESETS = {
    "ditjet": ("h3", "euler"),
    "r2v": ("h3", "res20"),
    "h3-r2v": ("h3-convrot", "res20"),
    "omniref": (FASTH3, "pdd8"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_history_traffic(info, unit):
    """Reconcile both DMA directions independently, including discarded predictions."""
    for direction, calls, prefix in (
        ("d2h", "saved_layers", "prefix_captures"),
        ("h2d", "partial_calls", "prefix_replays"),
    ):
        actual = info[f"{direction}_bytes"]
        omitted = info.get(f"omitted_{direction}_bytes", 0)
        assert actual >= 0 and omitted >= 0
        assert actual + omitted == unit * (info[calls] - info[prefix])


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
        quantization=args.quantization,
        int4_edge_blocks=args.int4_edge_blocks,
        joint_kv=args.joint_kv,
        feature_threshold=args.feature_threshold,
        motion_guard=args.motion_guard,
        token_recompute=args.token_recompute,
        token_history=args.token_history,
        compact_weights=args.compact_weights,
        detail_guard=args.detail_guard,
        transition_guard=args.transition_guard,
        face_guard=args.face_guard,
        fast_ffn=args.fast_ffn,
        fast_attention=args.fast_attention,
        int8_kernel=args.int8_kernel,
        video_decoder=args.video_decoder,
        fused_rope=args.fused_rope,
        refine_steps=args.refine_steps,
        refine_sigma=args.refine_sigma,
        sampler=sampler,
        weights_dir=args.weights,
        seed=args.seed,
        vram_mib=args.vram_mib,
        vram_profile=args.vram_profile,
        reserve_mib=args.reserve_mib,
        reference_image_short_edge=512,
        int8_cache=args.int8_cache if denoiser == "h3" else None,
        full_verify=args.full_verify,
        text_quantization=args.text_quantization,
        refmod_cache=args.refmod_cache,
        qkv_chunk=args.qkv_chunk,
        ref_kv_blocks=args.ref_kv_blocks,
        ref_kv_interval=args.ref_kv_interval,
    )
    hardware = {
        "device": props.name,
        "uuid": str(props.uuid),
        "allocator_limit_mib": VRAM_PROFILES.get(args.vram_profile, args.allocator_mib),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    inputs = [{"kind": "image", "sha256": digest(path)} for path in args.reference]
    print(recipe, hardware, inputs, flush=True)
    # The original comparison imports the model classes before timing.
    importlib.import_module("ditjet.models")
    start = time.perf_counter()
    report = generate(
        args.model_dir,
        args.prompt,
        out,
        references=[f"image={path}" for path in args.reference],
        options=opts,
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
    denoise = stages["denoise.denoise"]
    reuse = denoise.get("features")
    spans = reuse.get("groups", [reuse]) if reuse else []
    for layer in denoise["layers"]:
        skipped = sum(s["hits"] for s in spans if s["first"] <= layer["layer"] < s["stop"])
        assert layer["calls"] == count - skipped
    if opts.motion_guard:
        assert reuse["skipped_calls"] == sum(count - s["calls"] for s in denoise["layers"])
    if opts.token_recompute:
        info = reuse["tokens"]
        assert info["saved_query_rows"] == sum(
            (g["stop"] - g["first"]) * (info["rows"] - decision["query_rows"])
            for g in reuse["groups"]
            for decision in g["decisions"].values()
            if "query_rows" in decision
        )
        if info.get("codec") == "int8":
            assert info["partial_calls"] <= info["saved_layers"]
            unit = info["bytes"] // max(g["stop"] - g["first"] for g in reuse["groups"])
            if info["storage"] in ("pinned", "hybrid"):
                check_history_traffic(info, unit)
    with profile.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(recipe, report["elapsed_s"], report["media"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=PRESETS, required=True)
    parser.add_argument(
        "--text-quantization", choices=TEXT_MODES, default=Options.text_quantization
    )
    parser.add_argument("--quantization", choices=DIT_MODES, default=Options.quantization)
    parser.add_argument("--int4-edge-blocks", type=int, default=Options.int4_edge_blocks)
    parser.add_argument("--joint-kv", action="store_true")
    parser.add_argument("--compact-weights", action="store_true")
    parser.add_argument("--detail-guard", action="store_true")
    parser.add_argument("--transition-guard", action="store_true")
    parser.add_argument("--face-guard", type=Path, metavar="YUNET")
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.0,
        help="RES 20 middle residual reuse threshold, 0 disables",
    )
    parser.add_argument(
        "--motion-guard", action="store_true", help="Gate reuse per layer group using video motion"
    )
    parser.add_argument(
        "--token-history",
        choices=("int8", "bf16"),
        help="Selective history policy. Default int8 uses one predicted group, bf16 saves all groups",
    )
    parser.add_argument(
        "--token-recompute", action="store_true", help="Recompute only active local video rows"
    )
    parser.add_argument(
        "--fast-ffn", action="store_true", help="Fuse H3 SwiGLU and write FFN chunks directly"
    )
    parser.add_argument(
        "--fast-attention", action="store_true", help="Fuse H3 Q/K normalization and RoPE"
    )
    parser.add_argument("--int8-kernel", choices=INT8_KERNELS, default="auto")
    parser.add_argument("--refmod-cache", type=Path)
    parser.add_argument("--qkv-chunk", type=int, default=0)
    parser.add_argument("--ref-kv-blocks", type=int, default=0)
    parser.add_argument("--ref-kv-interval", type=int, default=2)
    parser.add_argument("--video-decoder", choices=VIDEO_DECODERS, default="h3")
    parser.add_argument("--fused-rope", action="store_true")
    parser.add_argument("--refine-steps", type=int, default=Options.refine_steps)
    parser.add_argument("--refine-sigma", type=float, default=Options.refine_sigma)
    parser.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", choices=CASES, help="Use a fixed image set, prompt and seed")
    source.add_argument(
        "--reference",
        type=Path,
        action="append",
        help="Repeat in the same order as the picture labels in the prompt",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/h3-comparison"))
    parser.add_argument("--int8-cache", type=Path, default=Path(".ditjet/int8-cache"))
    parser.add_argument("--allocator-mib", type=int)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument("--vram-mib", type=int)
    memory.add_argument("--vram-profile", choices=VRAM_PROFILES)
    parser.add_argument("--reserve-mib", type=int, default=1536)
    parser.add_argument("--full-verify", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    if args.vram_profile:
        if args.allocator_mib is not None:
            parser.error("The VRAM profile already configures the allocator")
    elif args.vram_mib is None:
        args.vram_mib = 6528
    if args.case:
        if args.prompt is not None or args.seed is not None:
            parser.error("Use --reference for a custom prompt or seed")
        case = CASES[args.case]
        args.reference = images(args.case)
        args.prompt = case["prompt"]
        args.seed = case["seed"]
    else:
        args.prompt = PROMPT if args.prompt is None else args.prompt
        args.seed = 42 if args.seed is None else args.seed
    return args


if __name__ == "__main__":
    run(parse_args())
