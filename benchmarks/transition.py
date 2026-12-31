"""Single hard cut diagnostics for the cafe-to-market H3 test at 24 fps."""

from statistics import mean

import torch

WINDOW = 12


def detect(rgb):
    """Locate a unique sustained edit. Frame numbers in the report start at one."""
    if rgb.ndim != 4 or rgb.dtype != torch.uint8 or len(rgb) < 2 * WINDOW:
        raise ValueError("Expected at least two half-seconds of uint8 frames")
    pixels = rgb.float()
    jumps = pixels.diff(dim=0).abs().mean((1, 2, 3))
    median = jumps.median().item()
    threshold = max(24.0, 4 * median)
    candidates = (jumps >= threshold).nonzero().flatten().tolist()
    info = {
        "threshold_8bit": threshold,
        "peak_8bit": jumps.max().item(),
        "candidates": [i + 2 for i in candidates],
        "first_post_frame": None,
    }
    if len(candidates) != 1:
        return info
    split = candidates[0] + 1
    if min(split, len(rgb) - split) < WINDOW:
        return info
    before = pixels[split - WINDOW : split].mean(0)
    after = pixels[split : split + WINDOW].mean(0)
    change = (after - before).abs().mean().item()
    info["sustained_8bit"] = change
    if change >= threshold * 0.75:
        info["first_post_frame"] = split + 1
    return info


def require_cut(rgb):
    frame = detect(rgb)["first_post_frame"]
    if frame is None:
        raise ValueError("Expected one sustained hard cut with two measurable shots")
    return frame - 1


def evaluate(run, info):
    """Score the original face and the second scene independently, including misses."""
    from regions import LANDMARKS, summary

    result = {"file": run["file"], **info, "post": None}
    if info["first_post_frame"] is None:
        return result
    cut = info["first_post_frame"] - 1
    total = run["frames"]
    traces = {k: v["per_frame"] for k, v in run["reference_scores"].items()}
    if any(len(v) != total for v in traces.values()) or min(cut, total - cut) < WINDOW:
        raise ValueError("Unaligned transition traces")

    def window(start, stop):
        row = {"frames": [start + 1, stop]}
        for name in ("face", "person", "market", *LANDMARKS):
            values = summary(traces[name][start:stop])
            del values["per_frame"]
            row[name] = values
        row["landmark_mean"] = mean(row[k]["mean"] for k in LANDMARKS)
        return row

    result.update(
        pre=window(0, cut),
        pre_last_half_second=window(cut - WINDOW, cut),
        post_first_half_second=window(cut, cut + WINDOW),
        post=window(cut, total),
    )
    pre, post = result["pre"], result["post"]
    a, b = pre["face"]["mean"], post["face"]["mean"]
    result["face_delta"] = b - a if a is not None and b is not None else None
    result["market_delta"] = post["market"]["mean"] - pre["market"]["mean"]
    return result


def compare(paths, runs):
    """Use shared visible frame numbers in the intersection of all second shots."""
    from motion import decode, sha256

    unique, rows = {}, []
    for path, run in zip(paths, runs, strict=True):
        key = sha256(path)
        if key not in unique:
            unique[key] = detect(decode(path))
        if path.name != run["file"]:
            raise ValueError("Transition file order differs from quality runs")
        rows.append(dict(evaluate(run, unique[key]), sha256=key))
    result = {"runs": rows, "common_post": None}
    if not all(r["post"] for r in rows):
        return result
    start = max(r["first_post_frame"] for r in rows) - 1
    traces = [r["reference_scores"]["face"]["per_frame"] for r in runs]
    indices = [
        i for i, values in enumerate(zip(*traces, strict=True)) if i >= start and None not in values
    ]
    result["common_post"] = {
        "frames": [i + 1 for i in indices],
        "face_means": [mean(v[i] for i in indices) if indices else None for v in traces],
    }
    return result
