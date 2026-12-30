"""Order-balanced, diagnostic video comparisons using H3's local Qwen3-VL weights.

This is a custom visual preference test. The judge sees only decoded frames
and the requested action, with no seed, filename or model label. One forward
pass scores the first answer token. No generated explanations are used.
"""

import argparse
import json
from pathlib import Path

import torch
from motion import decode, sha256
from torch.nn import functional as F

from ditjet import Options
from ditjet.checkpoint import MANIFEST, verify
from ditjet.memory import stream_blocks

RUBRICS = {
    "gait": (
        "Which video shows more physically plausible body and limb motion? "
        "Check for an anatomically consistent leg count, alternating strides, "
        "weight transfer, and feet planting without sliding or teleporting."
    ),
    "contact": (
        "Which video shows more physically plausible contact with the environment? "
        "Check whether footfalls visibly disturb the water at the right locations "
        "and times, including local splashes and ripples that follow contact."
    ),
}


def prepare(path):
    frames = decode(path)
    idx = torch.linspace(0, len(frames) - 1, 32).round().long()
    pixels = F.interpolate(
        frames[idx], (224, 384), mode="bilinear", align_corners=False, antialias=True
    )
    return pixels, {"fps": 24.0, "frames_indices": idx.tolist(), "total_num_frames": len(frames)}


def compare_orders(ab, ba):
    """Inputs are probabilities of the first presented clip (A), conditional on A/B."""
    if not (0 <= ab <= 1 and 0 <= ba <= 1):
        raise ValueError("Invalid preference")
    winner = "undecided"
    if ab > 0.5 > ba:
        winner = "left"
    if ab < 0.5 < ba:
        winner = "right"
    return {"left_when_first": ab, "left_when_second": 1 - ba, "winner": winner}


def check_controls(comparisons):
    """Flag rubrics where input ordering or a time shuffle can defeat the judge."""
    controls = [row for row in comparisons if row["control"]]
    status = {}
    for name in RUBRICS:
        passed = sum(row[name]["winner"] == "left" for row in controls)
        status[name] = {
            "original_preferred_both_orders": passed,
            "controls": len(controls),
            "all_passed": bool(controls) and passed == len(controls),
        }
    return status


def inputs(processor, a, b, action, criterion):
    text = (
        "<|im_start|>user\nVideo A <|video_pad|>\nVideo B <|video_pad|>\n"
        f"Action to evaluate: {action}\n{criterion}\n"
        "Ignore color, sharpness and composition. Answer with exactly one letter, A or B."
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    return processor(
        text=[text],
        videos=[a[0], b[0]],
        video_metadata=[a[1].copy(), b[1].copy()],
        do_sample_frames=False,
        do_resize=False,
        return_tensors="pt",
    )


@torch.inference_mode()
def run(args):
    from transformers import Qwen3VLProcessor

    from ditjet.models import load_module

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU for scoring")
    root = args.model_dir.resolve()
    verify(root, "ref2va", reuse=True)
    device = torch.device("cuda", 0)
    proc = Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True)
    labels = [proc.tokenizer.encode(t, add_special_tokens=False) for t in ("A", "B")]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Single-token answers required")
    choices = [ids[0] for ids in labels]
    model = load_module(root / "text_encoder")
    language = model.model.language_model
    model.model.visual.to(device)
    for part in (language.embed_tokens, language.norm, language.rotary_emb, model.lm_head):
        part.to(device)
    opts = Options(vram_mib=args.vram_mib, reserve_mib=args.reserve_mib)
    results = []
    report = {
        "judge": "H3 Qwen3-VL, BF16",
        "revision": MANIFEST["revision"],
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
        "frames_sampled": 32,
        "size": [384, 224],
        "action": args.action,
        "rubrics": RUBRICS,
        "comparisons": results,
    }

    def vote(a, b, rubric):
        batch = inputs(proc, a, b, args.action, rubric).to(device)
        logits = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        return logits[choices].softmax(0)[0].item(), logits.softmax(0)[choices].sum().item()

    def compare(a, b, record):
        for name, rubric in RUBRICS.items():
            ab, mass_ab = vote(a, b, rubric)
            ba, mass_ba = vote(b, a, rubric)
            result = compare_orders(ab, ba)
            result["answer_mass"] = [mass_ab, mass_ba]
            if min(mass_ab, mass_ba) < 0.5:
                result["winner"] = "undecided"
            record[name] = result
        results.append(record)
        print(json.dumps(record), flush=True)

    with stream_blocks(language.layers, device, opts, {}):
        for group in args.group:
            left = prepare(group[0])
            # A deterministic negative control preserves every sampled frame.
            order = torch.randperm(len(left[0]), generator=torch.Generator().manual_seed(0))
            source = {"left": group[0].name, "left_sha256": sha256(group[0])}
            compare(
                left,
                (left[0][order], left[1]),
                {**source, "right": "time-shuffled", "control": True},
            )
            for other in group[1:]:
                right = prepare(other)
                if left[1] != right[1]:
                    raise ValueError("Use clips with matching frame counts and rates")
                compare(
                    left,
                    right,
                    {
                        **source,
                        "right": other.name,
                        "right_sha256": sha256(other),
                        "control": False,
                    },
                )
    report["controls"] = check_controls(results)
    for name, status in report["controls"].items():
        if not status["all_passed"]:
            print(f"Warning: {name} failed a temporal control. Do not rank the clips by this vote.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
    parser.add_argument(
        "--group",
        nargs="+",
        action="append",
        type=Path,
        required=True,
        help="Anchor video, then one or more paired alternatives of the same scene",
    )
    parser.add_argument(
        "--action",
        default="A red fox walks through a shallow stream, making gentle splashes and ripples.",
    )
    parser.add_argument("--vram-mib", type=int, default=40000)
    parser.add_argument("--reserve-mib", type=int, default=8200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or any(len(group) < 2 for group in args.group):
        parser.error("Use a fresh output and at least two clips per group")
    result = run(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
