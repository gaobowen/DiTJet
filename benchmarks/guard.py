"""Measure decoded video drift from H3 without cross-step reuse, including contact regions."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch

# Fixed from the existing 512 x 288 baseline clips. Frame spans are one-based
# inclusive. Boxes are half-open XYXY in pixels. Never passed to generation.
FOCUS = {
    "person": ("hand_and_mug", (152, 74, 306, 286), (10, 115)),
    "market": ("rider_and_walkers", (172, 94, 340, 226), (1, 101)),
    "pair": ("shoulder_and_rider", (250, 70, 374, 188), (37, 108)),
    "fight": ("guard_and_contact", (122, 52, 390, 244), (1, 124)),
    "transition": ("post_cut_subject", (174, 24, 338, 224), (51, 124)),
}


def region(video, case, span=None):
    _, (x0, y0, x1, y1), default = FOCUS[case]
    start, end = span or default
    return video[start - 1 : end, :, y0:y1, x0:x1]


# Wrist/finger centers marked on the 7 GiB no-reuse control, every eight
# frames starting at frame 1. Interpolate the same 64 x 64 crop for all runs.
GRIP = (
    (203, 249),
    (203, 249),
    (205, 214),
    (208, 166),
    (214, 141),
    (215, 134),
    (217, 128),
    (217, 120),
    (217, 119),
    (216, 130),
    (214, 147),
    (208, 201),
    (205, 243),
    (204, 249),
    (204, 249),
    (204, 249),
)


def grip_boxes():
    boxes = []
    for frame in range(124):
        i, f = divmod(frame, 8)
        a, b = GRIP[i], GRIP[min(i + 1, len(GRIP) - 1)]
        x, y = (round((u * (8 - f) + v * f) / 8) for u, v in zip(a, b, strict=True))
        boxes.append((x - 32, y - 32, x + 32, y + 32))
    return boxes


def grip_crop(video):
    return torch.stack(
        [img[:, y0:y1, x0:x1] for img, (x0, y0, x1, y1) in zip(video, grip_boxes(), strict=True)]
    )


def measurements(video, reference, ssim, *, exclude=()):
    """Per-frame RGB similarity and error in signed consecutive frame differences."""
    if video.shape != reference.shape or len(video) < 2:
        raise ValueError("Expected matching video crops with at least two frames")
    scores = torch.cat(
        [
            ssim(a, b, data_range=1.0).reshape(-1)
            for a, b in zip(video.split(4), reference.split(4), strict=True)
        ]
    )
    residual = (video - reference) * 255
    motion_error = residual.diff(dim=0).abs().mean((1, 2, 3))
    if exclude:
        keep = torch.ones(len(motion_error), device=motion_error.device, dtype=torch.bool)
        keep[list(exclude)] = False
        motion_error = motion_error[keep]
    return {
        "ssim": scores.mean().item(),
        "ssim_p05": torch.quantile(scores, 0.05).item(),
        "mae_8bit": residual.abs().mean().item(),
        "temporal_mae_8bit": motion_error.mean().item(),
        "temporal_p95_8bit": torch.quantile(motion_error, 0.95).item(),
        "ssim_per_frame": scores.tolist(),
        "temporal_error_per_pair": motion_error.tolist(),
    }


def check_inputs(profiles, case, uuid):
    from reference_cases import check_profile

    tokens = profiles[2]["options"].get("token_recompute", False)
    history = profiles[1]["options"].get("token_recompute", False)
    transport = profiles[2]["options"].get("compact_weights", False) or profiles[2]["options"].get(
        "detail_guard", False
    )
    adaptive = profiles[2]["options"].get("vram_profile") is not None
    matched = adaptive and profiles[1]["options"].get("vram_profile") is not None
    protected = profiles[1]["options"].get("transition_guard", False)
    common = None
    for i, p in enumerate(profiles):
        check_profile(case, p)
        opts = dict(p["options"])
        guard = opts.pop("motion_guard", False)
        threshold = opts.pop("feature_threshold", 0)
        selective = opts.pop("token_recompute", False)
        codec = opts.pop("token_history", "bf16" if selective else None)
        compact = opts.pop("compact_weights", False)
        detail = opts.pop("detail_guard", False)
        transition = opts.pop("transition_guard", False)
        face = opts.pop("face_guard", None)
        if face is not None and not (i == 2 and transition and protected):
            raise ValueError("Compare face protection against a transition-protected baseline")
        if transition and not (i > 0 and history and selective):
            raise ValueError("Transition protection requires selective recomputation")
        if protected and i == 2 and not transition:
            raise ValueError("Cannot disable baseline transition protection in the candidate")
        profile = opts.pop("vram_profile", None)
        if matched:
            if (
                profile != profiles[2]["options"]["vram_profile"]
                or not history
                or not compact
                or detail != (i > 0)
            ):
                raise ValueError("Expected matching adaptive profiles and compact controls")
        elif adaptive:
            if (
                (profile is not None) != (i == 2)
                or not history
                or (compact, detail) != (i > 0, i > 0)
            ):
                raise ValueError(
                    "Expected a matched compact/detail baseline and adaptive candidate"
                )
            if i == 2:
                opts["qkv_chunk"] = profiles[1]["options"]["qkv_chunk"]
        elif (compact or detail) and (i != 2 or not history):
            raise ValueError("Expected transport/detail changes only on the selective candidate")
        expected = (None, "int8" if transport else "bf16", "int8")
        if history and (not tokens or codec != expected[i]):
            raise ValueError("Expected matching selective policies and a no-reuse reference")
        if (
            selective != (tokens and (i == 2 or (history and i == 1)))
            or guard != (i == 2 or (tokens and i == 1))
            or (threshold > 0) != (i > 0)
        ):
            raise ValueError("Expected full, fixed and guarded or full, guarded and selective")
        if i == 2 and threshold != profiles[1]["options"]["feature_threshold"]:
            raise ValueError("Reuse thresholds differ")
        if (opts["width"], opts["height"], opts["sampler"], opts["denoiser"]) != (
            512,
            288,
            "res20",
            "h3",
        ):
            raise ValueError("Expected the H3 RES 20 benchmark geometry")
        if p["hardware"]["uuid"] != uuid:
            raise ValueError("Unexpected GPU")
        kv = p["stages"]["denoise.denoise"].get("reference_kv", {})
        fingerprint = (p["revision"], p["hardware"], opts, kv.get("blocks"))
        if common is not None and fingerprint != common:
            raise ValueError("Unmatched model, hardware, KV depth or generation settings")
        common = fingerprint


def control_track(quality, reference, span, case="transition"):
    """Use the no-reuse clip's boxes for both versions, even when a face moves."""
    from reference_cases import TRANSITIONS

    if case not in TRANSITIONS or quality.get("case") != case:
        raise ValueError("Expected a transition quality report")
    for item, edit in zip(quality["runs"], quality["transition"]["runs"], strict=True):
        if (
            item["file"] != reference["file"]
            or edit["file"] != item["file"]
            or edit["sha256"] != reference["sha256"]
        ):
            continue
        boxes = item["face_boxes"]
        if len(boxes) != item["frames"] or not 1 <= span[0] <= span[1] <= len(boxes):
            raise ValueError("Invalid control track length")
        track = []
        for frame in range(span[0], span[1] + 1):
            box = boxes[frame - 1]
            if box is None:
                continue
            x0, y0, x1, y1 = box
            if not (
                all(type(v) is int for v in box) and 0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 288
            ):
                raise ValueError("Invalid control face box")
            track.append((frame, box))
        return track
    raise ValueError("No matching no-reuse clip in the quality report")


def face_crops(rgb, track):
    from torch.nn.functional import interpolate

    return torch.cat(
        [
            interpolate(
                rgb[i - 1 : i, :, y0:y1, x0:x1], size=(64, 64), mode="bilinear", align_corners=False
            )
            for i, (x0, y0, x1, y1) in track
        ]
    )


def center_drift(control, tracks):
    """Compare detected centers on the common visible frames, in decoded pixels."""

    def center(box):
        x, y, right, bottom = box
        return ((x + right) / 2, (y + bottom) / 2)

    reference = dict(control)
    others = [dict(track) for track in tracks]
    frames = sorted(set(reference).intersection(*others))
    runs = []
    for track in others:
        distances = [math.dist(center(track[f]), center(reference[f])) for f in frames]
        peak = max(distances, default=None)
        runs.append(
            {
                "frames": frames,
                "per_frame_px": distances,
                "mean_px": mean(distances) if distances else None,
                "maximum_px": peak,
                "peak_frame": frames[distances.index(peak)] if distances else None,
            }
        )
    return runs


@torch.inference_mode()
def evaluate(videos, case, control_quality=None):
    from motion import decode
    from pyiqa.archs.ssim_arch import ssim
    from reference_cases import TRANSITIONS

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose just the generation GPU")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    check_inputs([json.loads(p.with_suffix(".json").read_text()) for p in videos], case, uuid)

    def load(path):
        rgb = decode(path)
        if rgb.shape != (124, 3, 288, 512):
            raise ValueError("Unexpected clip dimensions or frame count")
        return rgb.to("cuda", dtype=torch.float32).div_(255)

    files = []
    for path in videos:
        with path.open("rb") as stream:
            files.append(
                {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
            )
    region_key = "transition" if case in TRANSITIONS else case
    label, box, span = FOCUS[region_key]
    ref = load(videos[0])
    excluded = set()
    if case in TRANSITIONS:
        from transition import require_cut

        excluded = {require_cut(decode(path)) - 1 for path in videos}
        # Use only the intersection of all second shots.
        span = (max(excluded) + 2, span[1])

    track = None
    if control_quality is not None:
        if case not in TRANSITIONS:
            raise ValueError("A control face track requires the transition case")
        track = control_track(control_quality, files[0], span, case)
        if len(track) >= 2:
            target = face_crops(ref, track)
            gaps = {i for i in range(len(track) - 1) if track[i + 1][0] != track[i][0] + 1}

    runs = []
    for path, info in zip(videos[1:], files[1:], strict=True):
        clip = load(path)
        runs.append(
            {
                **info,
                "whole": measurements(clip, ref, ssim, exclude=excluded),
                "focus": measurements(
                    region(clip, region_key, span), region(ref, region_key, span), ssim
                ),
            }
        )
        if track is not None:
            runs[-1]["tracked_face"] = (
                measurements(face_crops(clip, track), target, ssim, exclude=gaps)
                if len(track) >= 2 and len(gaps) < len(track) - 1
                else None
            )
        if case == "person":
            runs[-1]["grip"] = measurements(grip_crop(clip), grip_crop(ref), ssim)
    if track is not None:
        # A legacy control-only quality file still supplies the fixed SSIM crops.
        names = {item["file"] for item in control_quality["runs"]}
        if all(item["file"] in names for item in files[1:]):
            tracks = [control_track(control_quality, item, span, case) for item in files[1:]]
            for run, drift in zip(runs, center_drift(track, tracks), strict=True):
                run["face_drift"] = drift
    return {
        "post_face_track": track,
        "grip_xyxy": grip_boxes() if case == "person" else None,
        "reference": files[0],
        "gpu_uuid": uuid,
        "case": case,
        "region": label,
        "excluded_transition_start_frames": sorted(i + 1 for i in excluded),
        "xyxy": box,
        "frames": span,
        "runs": runs,
    }


if __name__ == "__main__":
    from reference_cases import CASES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("full", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--control-quality",
        type=Path,
        help="Use YuNet boxes from the no-reuse transition quality report",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    data = evaluate(
        [args.full, args.before, args.after],
        args.case,
        json.loads(args.control_quality.read_text()) if args.control_quality else None,
    )
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
