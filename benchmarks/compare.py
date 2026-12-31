"""Compare matching video benchmark profiles, including pre-cache builds."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def settings(
    report,
    *,
    p0=False,
    mixed=False,
    features=False,
    guard=False,
    tokens=False,
    history=False,
    transport=False,
    adaptive=False,
    transition=False,
    face=False,
):
    inputs = report.get("input_sha256", [])
    if report["workflow"] != "t2va" and not inputs:
        raise ValueError("Missing conditioning media hashes")
    options = dict(report["options"])
    options.setdefault("token_recompute", False)
    options.setdefault("token_history", "bf16" if options["token_recompute"] else None)
    for key in ("compact_weights", "detail_guard"):
        options.setdefault(key, False)
    options.setdefault("vram_profile", None)
    options.setdefault("transition_guard", False)
    options.setdefault("face_guard", None)
    if face and (transition or not options["transition_guard"]):
        raise ValueError("Compare face protection independently with transition protection on")
    if transition or face:
        if any((p0, mixed, features, guard, tokens, history, transport, adaptive)):
            raise ValueError("Compare transition protection independently")
        if not (
            options.get("sampler") == "res20"
            and options.get("denoiser") == "h3"
            and options["token_recompute"]
            and options.get("motion_guard")
        ):
            raise ValueError("Expected H3 RES 20 with selective recomputation")
        options.pop("face_guard" if face else "transition_guard")
        stage = report["stages"]["denoise.denoise"]
        options["effective_kv"] = stage["plan"]["kv_blocks"]
        options["effective_qkv"] = stage["qkv_chunk"]
        options["effective_ffn"] = stage.get("adaptive", {}).get("ffn_chunk", 1024)
    if adaptive:
        if any((p0, mixed, features, guard, tokens, history, transport)):
            raise ValueError("Compare adaptive planning independently")
        if options.get("denoiser") != "h3" or options.get("sampler") != "res20":
            raise ValueError("Expected adaptive H3 RES 20")
        options.pop("vram_profile")
        options.pop("qkv_chunk", None)
        options["effective_kv"] = (
            report["stages"]["denoise.denoise"].get("plan", {}).get("kv_blocks")
        )
    if transport:
        if (
            any((p0, mixed, features, guard, tokens, history))
            or options["token_history"] != "int8"
            or not options["token_recompute"]
            or not options.get("motion_guard")
        ):
            raise ValueError("Compare transport independently at fixed INT8 token history")
        options.pop("compact_weights")
        options.pop("detail_guard")
    if history:
        if (
            p0
            or mixed
            or features
            or guard
            or tokens
            or not (options["token_recompute"] and options.get("motion_guard"))
        ):
            raise ValueError("Compare history independently with token recomputation enabled")
        options.pop("token_history")
    if tokens:
        options.pop("token_history")
        if p0 or mixed or features or guard or not options.get("motion_guard"):
            raise ValueError("Compare token recomputation independently with motion guard enabled")
        options.pop("token_recompute")
    if guard and (p0 or mixed or features):
        raise ValueError("Compare motion protection independently of other optimizations")
    if guard or features:
        options.pop("motion_guard", None)
    else:
        options.setdefault("motion_guard", False)
    for key in ("full_verify", "int8_cache", "int8_kernel", "weights_dir"):
        options.pop(key, None)
    # Older profiles predate the optional reference-image setting.
    options.setdefault("reference_image_short_edge", None)
    # The original short-clip harness recorded sampling only in the recipe
    # and used BF16 as a sentinel to bypass re-quantizing ConvRot projections.
    recipe = report.get("recipe", "ditjet")
    options.setdefault("denoiser", "h3")
    options.setdefault("video_decoder", "h3")
    options.setdefault("refine_steps", 0)
    options.setdefault("refine_sigma", 0.2)
    options.pop("refmod_cache", None)
    options.setdefault("qkv_chunk", 0)
    options.setdefault("ref_kv_blocks", 0)
    options.setdefault("ref_kv_interval", 2)
    options.setdefault("joint_kv", False)
    options.setdefault("int4_edge_blocks", 4)
    for key, default in (
        ("feature_threshold", 0.0),
        ("fast_ffn", False),
        ("fast_attention", False),
    ):
        if features:
            options.pop(key, None)
        else:
            options.setdefault(key, default)
    if mixed:
        if options.get("quantization") not in ("int8", "mixed-int4") or options["denoiser"] != "h3":
            raise ValueError("Mixed comparison expects original H3 INT8 or mixed-int4")
        for key in ("joint_kv", "int4_edge_blocks", "quantization"):
            options.pop(key)
    if p0:
        for key in ("qkv_chunk", "ref_kv_blocks", "ref_kv_interval", "text_quantization"):
            options.pop(key, None)
    options.pop("fused_rope", None)
    motion = guard or tokens or history or transport
    if motion and not options.get("feature_threshold"):
        raise ValueError("Motion comparison requires enabled feature reuse")
    if motion or adaptive or transition:
        for key in ("int8_kernel", "fused_rope"):
            options[key] = report["options"].get(key)
    options.setdefault("sampler", "res20" if recipe == "r2v" else "euler")
    export = report.get("denoiser_weights")
    if report.get("assets"):
        name = {"omniref": "omni", "h3-r2v": "h3"}[recipe]
        export = dict(
            zip(("repo", "revision", "filename", "sha256"), report["assets"][name], strict=True)
        )
        options.update(
            denoiser="fasth3-omniref-r2v" if name == "omni" else "h3-convrot",
            sampler="pdd8" if name == "omni" else "res20",
            quantization="int8",
        )
    return {k: report[k] for k in ("revision", "prompt", "hardware", "workflow")} | {
        "options": options,
        "export": {k: export[k] for k in ("repo", "revision", "filename", "sha256")}
        if export
        else None,
        "input_sha256": inputs,
        "video_decoder_weights": report.get("video_decoder_weights"),
    }


def joint_traffic(denoise):
    """Account only for profiled main-stack weights and token history.

    Count packed resident uploads once. BF16 expansion is device-local.
    Copy events overlap computation, so their sum is not elapsed time.
    """
    if "resident_weight_bytes" not in denoise or "swap_h2d_bytes" not in denoise:
        return None
    tokens = denoise.get("features", {}).get("tokens", {})
    initial = denoise["resident_weight_bytes"]
    repeat = denoise["swap_h2d_bytes"]
    reads = tokens.get("h2d_bytes", 0)
    writes = tokens.get("d2h_bytes", 0)
    return {
        "initial_weight_bytes": initial,
        "repeated_weight_bytes": repeat,
        "history_h2d_bytes": reads,
        "history_d2h_bytes": writes,
        "total_bytes": initial + repeat + reads + writes,
    }


def summarize(path, report):
    stages = report["stages"]
    denoise = stages["denoise.denoise"]
    text = stages.get("text_encoder", {})
    encoder = stages.get("vae_encoder", {})
    opts = report["options"]
    verify = stages["verify"]
    total = report.get("with_extra_sha256_s", report["elapsed_s"])
    verify_s = verify["seconds"]
    if "denoiser" not in verify:
        verify_s += report.get("extra_weights_sha256_s", 0.0)
    # Older builds streamed the refiner as the first two denoising blocks.
    layers = denoise.get("refiner", {}).get("layers", []) + denoise["layers"]
    with path.with_suffix(".mp4").open("rb") as video:
        digest = hashlib.file_digest(video, "sha256").hexdigest()
    result = {
        "file": path.name,
        "mp4_sha256": digest,
        "cache_hits": verify.get("cache_hits", 0),
        "int8_cache": denoise.get("int8_cache"),
        "quantization": opts.get("quantization"),
        "int4_edge_blocks": opts.get("int4_edge_blocks"),
        "joint_kv": opts.get("joint_kv", False),
        "plan": denoise["plan"],
        "features": denoise.get("features"),
        "token_recompute": opts.get("token_recompute", False),
        "token_history": opts.get("token_history", "bf16" if opts.get("token_recompute") else None),
        "cross_group_prefetches": denoise.get("cross_group_prefetches", 0),
        "compact_weights": opts.get("compact_weights", False),
        "detail_guard": opts.get("detail_guard", False),
        "transition_guard": opts.get("transition_guard", False),
        "face_guard": opts.get("face_guard"),
        "transport": denoise.get("compact_weights"),
        "motion_guard": opts.get("motion_guard", False),
        "fast_ffn": denoise.get("fast_ffn"),
        "fast_attention": denoise.get("fast_attention"),
        "block_calls": sum(s.get("calls", 0) for s in denoise["layers"]),
        "joint_traffic": joint_traffic(denoise),
        "denoiser_swap_gib": denoise.get("swap_h2d_bytes", 0) / 2**30,
        "resident_weight_bytes": denoise.get("resident_weight_bytes"),
        "int4_ffn_blocks": denoise.get("int4_ffn_blocks"),
        "mixed_cache": denoise.get("mixed-int4_cache"),
        "mixed_calls": denoise.get("mixed-int4_calls"),
        "int8_calls": denoise.get("int8_calls")
        or report.get("omniref", report.get("h3_r2v", {})).get("int8_calls"),
        "prepare_s": denoise.get("prepare_seconds"),
        "int8_kernel": report["options"].get("int8_kernel", "torch"),
        "attention": denoise.get("attention", "dense"),
        "qkv_chunk": denoise.get("qkv_chunk", opts.get("qkv_chunk", 0)),
        "vram_profile": opts.get("vram_profile"),
        "adaptive": denoise.get("adaptive"),
        "ref_kv_blocks": opts.get("ref_kv_blocks", 0),
        "ref_kv_interval": opts.get("ref_kv_interval", 2),
        "reference_kv": denoise.get("reference_kv"),
        "refmod": encoder.get("refmod"),
        "vae_encoder_s": encoder.get("seconds"),
        "text_quantization": opts.get("text_quantization", "bf16"),
        "text_int4_cache": text.get("int4_cache"),
        "text_encoder_s": text.get("seconds"),
        "text_swap_h2d_gib": text.get("swap_h2d_bytes", 0) / 2**30,
        "verify_s": verify_s,
        "denoise_s": denoise["seconds"],
        "swap_h2d_gib": sum(layer["h2d_bytes"] for layer in layers) / 2**30,
        "swap_h2d_s": sum(layer["h2d_ms"] for layer in layers) / 1000,
        "swapped_layers": denoise["plan"]["swapped"],
        "peak_allocated_mib": max(s["peak_allocated_mib"] for s in stages.values()),
        "peak_reserved_mib": max(
            (s["peak_reserved_mib"] for s in stages.values() if "peak_reserved_mib" in s),
            default=None,
        ),
        "excluding_verify_s": total - verify_s,
        "total_s": total,
    }
    # Optional external samples recorded with nvidia-smi --query-gpu=timestamp,
    # index,memory.used,utilization.gpu,power.draw --format=csv,nounits.
    samples = path.with_suffix(".gpu.csv")
    if samples.is_file():
        with samples.open() as stream:
            rows = csv.reader(stream)
            next(rows)
            result["device_sample_peak_mib"] = max(int(row[2]) for row in rows)
    return result


def compare(
    paths,
    *,
    p0=False,
    mixed=False,
    features=False,
    guard=False,
    tokens=False,
    history=False,
    transport=False,
    adaptive=False,
    transition=False,
    face=False,
):
    reports = [json.loads(p.read_text()) for p in paths]
    flags = {
        "p0": p0,
        "mixed": mixed,
        "features": features,
        "guard": guard,
        "tokens": tokens,
        "history": history,
        "transport": transport,
        "adaptive": adaptive,
        "transition": transition,
        "face": face,
    }
    if face and (
        reports[0]["options"].get("face_guard")
        or any(not r["options"].get("face_guard") for r in reports[1:])
    ):
        raise ValueError("Expected baseline then face-protected candidates")
    if transition and (
        reports[0]["options"].get("transition_guard")
        or any(not r["options"].get("transition_guard") for r in reports[1:])
    ):
        raise ValueError("Expected unprotected baseline then transition-protected candidates")
    common = settings(reports[0], **flags)
    if any(settings(r, **flags) != common for r in reports[1:]):
        raise ValueError("Model, hardware, prompt or inference settings differ")
    runs = [summarize(p, r) for p, r in zip(paths, reports)]
    for run in runs[1:]:
        run["reduction_percent"] = {
            key: 100 * (1 - run[key] / runs[0][key])
            for key in (
                "verify_s",
                "text_encoder_s",
                "text_swap_h2d_gib",
                "vae_encoder_s",
                "prepare_s",
                "denoise_s",
                "swap_h2d_gib",
                "swap_h2d_s",
                "excluding_verify_s",
                "total_s",
            )
            if runs[0][key] and run[key] is not None
        }
    return {
        **common,
        "identical_mp4": len({r["mp4_sha256"] for r in runs}) == 1,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument(
        "--p0",
        action="store_true",
        help="Allow differences in text precision, QKV chunks and reference KV settings",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Allow H3 mixed INT4 precision and joint KV planning differences",
    )
    parser.add_argument(
        "--features",
        action="store_true",
        help="Allow differences in feature reuse, fused FFN and fused attention",
    )
    parser.add_argument(
        "--motion-guard",
        action="store_true",
        help="Compare motion protection at fixed reuse threshold and kernel settings",
    )
    parser.add_argument(
        "--token-recompute",
        action="store_true",
        help="Compare selective and full group updates under the same motion guard",
    )
    parser.add_argument(
        "--token-history",
        action="store_true",
        help="Compare compact and full token history at fixed motion settings",
    )
    parser.add_argument(
        "--transport",
        action="store_true",
        help="Compare compact weight transfers and detail protection with matched INT8 history",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Compare automatic chunks and residency at the same VRAM limit",
    )
    parser.add_argument(
        "--transition-guard",
        action="store_true",
        help="Compare post-cut token recomputation at fixed motion and history settings",
    )
    parser.add_argument(
        "--face-guard",
        action="store_true",
        help="Compare motion-compensated face protection at fixed transition settings",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                [args.baseline, *args.candidates],
                p0=args.p0,
                mixed=args.mixed,
                features=args.features,
                guard=args.motion_guard,
                tokens=args.token_recompute,
                history=args.token_history,
                transport=args.transport,
                adaptive=args.adaptive,
                transition=args.transition_guard,
                face=args.face_guard,
            ),
            indent=2,
        )
    )
