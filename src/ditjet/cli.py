import argparse
import json
import sys
from pathlib import Path

from .checkpoint import EXPORTS, MANIFEST, download, extra_weights, required_files, verify
from .config import (
    DENOISERS,
    DIT_MODES,
    INT8_KERNELS,
    MIB,
    SAMPLERS,
    TEXT_MODES,
    VIDEO_DECODERS,
    VRAM_PROFILES,
    Options,
)
from .engine import generate, prequantize


def doctor():
    import torch

    from .memory import available_bytes

    data = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "available": torch.cuda.is_available(),
    }
    if data["available"]:
        free, total = available_bytes()
        data.update(
            gpu=torch.cuda.get_device_name(),
            free_mib=free // MIB,
            total_mib=total // MIB,
            bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        )
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ditjet")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect PyTorch and current GPU memory")
    for command in ("download", "verify", "generate", "prequantize"):
        p = commands.add_parser(command)
        p.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
        if command != "prequantize":
            p.add_argument("--denoiser", choices=DENOISERS, default=Options.denoiser)
            p.add_argument("--video-decoder", choices=VIDEO_DECODERS, default=Options.video_decoder)
            p.add_argument(
                "--weights-dir",
                type=Path,
                default=Options.weights_dir,
                help="Local root for pinned ConvRot exports",
            )
        if command != "generate":
            p.add_argument("--workflow", choices=("t2va", "fl2va", "ref2va", "all"))
        if command == "download":
            p.add_argument("--dry-run", action="store_true")
        if command == "prequantize":
            p.add_argument("--int8-cache", type=Path, required=True)
            p.add_argument("--quantization", choices=("int8", "mixed-int4"), default="int8")
        if command in ("generate", "prequantize"):
            p.add_argument(
                "--compact-weights",
                action="store_true",
                help="Pack W8 codes and W4 scales for BF16 expansion",
            )
            p.add_argument(
                "--int4-edge-blocks",
                type=int,
                default=Options.int4_edge_blocks,
                help="Keep N blocks at each end entirely INT8 in mixed-int4 mode",
            )
    p = commands.choices["generate"]
    p.add_argument(
        "--face-guard",
        type=Path,
        metavar="YUNET",
        help="Local YuNet ONNX for tracking a reference face after a cut (requires --transition-guard)",
    )
    p.add_argument(
        "--transition-guard",
        action="store_true",
        help="Detect shot changes in RES 20 estimates and refresh post-cut video tokens",
    )
    p.add_argument(
        "--detail-guard",
        action="store_true",
        help="Protect small high-motion interactions in RES 20",
    )
    p.add_argument(
        "--joint-kv", action="store_true", help="Plan reference KV and resident weights together"
    )
    p.add_argument(
        "--sampler",
        choices=SAMPLERS,
        default=Options.sampler,
        help="Omit --steps for res20 (20 passes) and FastH3 pdd8 (8 passes)",
    )
    p.add_argument("--prompt", required=True)
    p.add_argument(
        "--fused-rope", action="store_true", help="Fuse dense Q/K rotary embeddings with Triton"
    )
    p.add_argument(
        "--refine-steps",
        type=int,
        default=Options.refine_steps,
        help="Extra same-size video Euler passes on H3",
    )
    p.add_argument(
        "--refine-sigma",
        type=float,
        default=Options.refine_sigma,
        help="Starting noise fraction for refinement",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--image", type=Path)
    p.add_argument("--last-image", type=Path)
    p.add_argument("--reference", action="append", default=[], metavar="TYPE=FILE")
    p.add_argument(
        "--reference-image-short-edge", type=int, help="Resize Ref2VA images (H3 default 2048)"
    )
    p.add_argument("--profile", type=Path, help="Write stage and layer timings to JSON")
    memory = p.add_mutually_exclusive_group()
    memory.add_argument("--vram-mib", type=int, help="Manual planning budget (default 7168 MiB)")
    memory.add_argument(
        "--vram-profile",
        choices=VRAM_PROFILES,
        help="Device target and adaptive H3 RES 20 memory planning",
    )
    for name in ("width", "height", "frames", "steps", "seed", "reserve_mib", "tile"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Options, name))
    p.add_argument(
        "--quantization", choices=DIT_MODES, default=Options.quantization, help="DiT layers"
    )
    p.add_argument(
        "--text-quantization",
        choices=TEXT_MODES,
        default=Options.text_quantization,
        help="Qwen layers",
    )
    p.add_argument("--scratch", type=Path, help="File-back quantized layers here to reduce RAM use")
    p.add_argument(
        "--int8-cache", type=Path, help="Persistent INT8, mixed DiT and INT4 text blocks"
    )
    p.add_argument("--refmod-cache", type=Path, help="Private directory for encoded Ref2VA media")
    p.add_argument(
        "--qkv-chunk",
        type=int,
        default=0,
        help="Q/K/V row ceiling (0 lets RES 20 profiles choose, otherwise disables chunking)",
    )
    p.add_argument(
        "--ref-kv-blocks",
        type=int,
        default=0,
        help="Reuse reference KV in the first N H3 blocks (approximate)",
    )
    p.add_argument(
        "--ref-kv-interval", type=int, default=2, help="Refresh reference KV every N steps"
    )
    p.add_argument(
        "--feature-threshold",
        type=float,
        default=0.0,
        help="RES 20 middle residual reuse threshold, 0 disables",
    )
    p.add_argument(
        "--motion-guard",
        action="store_true",
        help="Tighten RES 20 reuse per layer group using local video motion and feature drift",
    )
    p.add_argument(
        "--token-history",
        choices=("int8", "bf16"),
        help="Selective history policy. Default int8 uses one predicted group, bf16 saves all groups",
    )
    p.add_argument(
        "--token-recompute",
        action="store_true",
        help="Recompute active tokens on local motion vetoes (requires --motion-guard)",
    )
    p.add_argument(
        "--fast-ffn", action="store_true", help="Fuse H3 SwiGLU and write FFN chunks directly"
    )
    p.add_argument(
        "--fast-attention", action="store_true", help="Fuse H3 Q/K normalization and RoPE"
    )
    p.add_argument("--int8-kernel", choices=INT8_KERNELS, default=Options.int8_kernel)
    p.add_argument("--no-prefetch", dest="prefetch", action="store_false")
    p.add_argument("--no-adaln-cache", dest="adaln_cache", action="store_false")
    p.add_argument("--full-verify", action="store_true", help="Rehash even unchanged weight shards")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if "workflow" in args and args["workflow"] is None:
        args["workflow"] = "ref2va" if args.get("denoiser") in EXPORTS else "t2va"
    try:
        if command == "doctor":
            print(json.dumps(doctor(), indent=2))
        elif command == "prequantize":
            print(
                json.dumps(
                    prequantize(
                        args["model_dir"],
                        args["int8_cache"],
                        args["workflow"],
                        quantization=args["quantization"],
                        int4_edge_blocks=args["int4_edge_blocks"],
                        compact_weights=args["compact_weights"],
                    ),
                    indent=2,
                )
            )
        elif command == "generate":
            profile = args.pop("profile")
            if profile and (
                profile.exists()
                or profile.resolve() == args["output"].resolve()
                or profile.resolve().is_relative_to(args["model_dir"].resolve())
                or (
                    extra_weights(args["denoiser"], args["video_decoder"])
                    and profile.resolve().is_relative_to(args["weights_dir"].resolve())
                )
            ):
                raise ValueError("Choose a new profile file outside the model directory")
            inputs = {
                key: args.pop(key)
                for key in ("prompt", "output", "image", "last_image", "model_dir")
            }
            refs = args.pop("reference")
            report = generate(**inputs, references=refs, options=Options(**args))
            if profile:
                profile.parent.mkdir(parents=True, exist_ok=True)
                profile.write_text(json.dumps(report, indent=2) + "\n")
            print(inputs["output"])
        else:
            files = required_files(args["workflow"], args["denoiser"])
            size = sum(x["size"] for x in files.values())
            print(f"{MANIFEST['repo']}@{MANIFEST['revision']}  {size / 2**30:.2f} GiB")
            for extra in extra_weights(args["denoiser"], args["video_decoder"]).values():
                print(f"{extra['repo']}@{extra['revision']}  {extra['size'] / 2**30:.2f} GiB")
            if not args.pop("dry_run", False):
                (download if command == "download" else verify)(args.pop("model_dir"), **args)
                print("Verified.")
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ditjet: {exc}", file=sys.stderr)
        return 1
    return 0
