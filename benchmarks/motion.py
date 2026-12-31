"""Estimate dense motion and temporal artifacts on decoded video with local RAFT weights."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn import functional as F

RAFT_FILE = "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
RAFT_SHA256 = "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_raft(path, device):
    from torchvision.models.optical_flow import raft_large

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RAFT_SHA256:
            raise ValueError("Unexpected RAFT Large weights")
        stream.seek(0)
        weights = torch.load(stream, weights_only=True, map_location="cpu")
    model = raft_large(weights=None)
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def target_grid(flow):
    """Sampling coordinates for following the same point into the next frame."""
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij"
    )
    u, v = flow.unbind(1)
    return torch.stack((2 * (x + u) / (w - 1) - 1, 2 * (y + v) / (h - 1) - 1), dim=-1)


def warp(tensor, grid):
    return F.grid_sample(tensor, grid, mode="bilinear", align_corners=True)


def visible(flow, reverse, grid):
    # Exclude occlusions and inconsistent correspondences with the usual
    # relative plus absolute forward/backward flow consistency threshold.
    back = warp(reverse, grid)
    error = (flow + back).square().sum(1)
    bound = 0.01 * (flow.square() + back.square()).sum(1) + 0.5
    return (grid.abs() <= 1).all(-1) & (error <= bound)


def masked(values, mask):
    return (values * mask).sum((-1, -2)) / mask.sum((-1, -2))


def measure(rgb, flow, reverse):
    """RGB in [0,1], flow in pixels. Each result contains one value per pair or triplet."""
    if len(rgb) != len(flow) + 1 or flow.shape != reverse.shape or len(flow) < 2:
        raise ValueError("Expected aligned forward and backward flow for at least three frames")
    grid = target_grid(flow)
    valid = visible(flow, reverse, grid)
    diff = rgb[:-1] - warp(rgb[1:], grid)
    speed = flow.norm(dim=1)
    # A tracking camera can dominate raw speed. Subtract the visible pixels'
    # component-wise median displacement, a translation-only approximation.
    global_flow = flow.masked_fill(~valid[:, None], float("nan")).flatten(2).nanmedian(-1).values
    residual = (flow - global_flow[:, :, None, None]).norm(dim=1)
    # Transport next-frame flow to the original pixels before differencing.
    next_flow = warp(flow[1:], grid[:-1])
    track = valid[:-1] & (warp(valid[1:, None].float(), grid[:-1])[:, 0] > 0.99)
    acceleration = (next_flow - flow[:-1]).norm(dim=1)
    if not (valid.flatten(1).any(1).all() and track.flatten(1).any(1).all()):
        raise ValueError("No consistent flow in a frame pair or triplet")
    return {
        "speed_px": masked(speed, valid),
        "global_shift_px": global_flow.norm(dim=1),
        "residual_speed_px": masked(residual, valid),
        "warp_mae_8bit": masked(diff.abs().mean(1), valid) * 255,
        "warp_mse": masked(diff.square().mean(1), valid),
        "visible_fraction": valid.float().mean((-1, -2)),
        "acceleration_px": masked(acceleration, track),
        "tracked_fraction": track.float().mean((-1, -2)),
    }


def decode(path):
    with av.open(str(path)) as clip:
        frames = list(clip.decode(video=0))
        times = [frame.time for frame in frames]
        if (
            len(frames) < 3
            or any(t is None for t in times)
            or not np.allclose(np.diff(times), 1 / 24, atol=0.001)
        ):
            raise ValueError("Expected at least three contiguous frames at 24 fps")
        rgb = np.stack([f.to_ndarray(format="rgb24") for f in frames])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2)


@torch.inference_mode()
def analyze(model, rgb, device, batch_size, *, cut=None):
    if min(rgb.shape[-2:]) < 128 or any(v % 8 for v in rgb.shape[-2:]):
        raise ValueError("RAFT requires dimensions >=128 and divisible by 8")
    rgb = rgb.to(device).float().div_(255)
    frames = rgb.mul(2).sub_(1)
    fw, bw = [], []
    for start in range(0, len(frames) - 1, batch_size):
        a = frames[:-1][start : start + batch_size]
        b = frames[1:][start : start + batch_size]
        pairs = model(torch.cat((a, b)), torch.cat((b, a)), num_flow_updates=12)[-1]
        f, r = pairs.chunk(2)
        fw.append(f)
        bw.append(r)
    fw, bw = torch.cat(fw), torch.cat(bw)
    if cut is None:
        metrics = measure(rgb, fw, bw)
    else:
        # Do not include a flow across an edit, or either acceleration
        # triplet spanning it. Weight the two shots by valid sample count.
        left = measure(rgb[:cut], fw[: cut - 1], bw[: cut - 1])
        right = measure(rgb[cut:], fw[cut:], bw[cut:])
        metrics = {name: torch.cat((left[name], right[name])) for name in left}
    result = {}
    for name, vals in metrics.items():
        if not torch.isfinite(vals).all():
            raise ValueError("Non-finite motion metric")
        result[name] = {
            "mean": vals.mean().item(),
            "p95": torch.quantile(vals, 0.95).item(),
            "max_start_frame": int(vals.argmax().item()),
            "values": vals.tolist(),
        }
        if cut is not None:
            starts = [*range(len(left[name])), *range(cut, cut + len(right[name]))]
            result[name]["start_frames"] = starts
            result[name]["max_start_frame"] = starts[result[name]["max_start_frame"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/quality") / RAFT_FILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument(
        "--single-cut",
        action="store_true",
        help="Require one hard cut and exclude motion samples across it",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or torch.cuda.device_count() != 1:
        parser.error("Use a positive batch size and one visible GPU")
    if args.output.exists():
        raise FileExistsError(args.output)
    model = load_raft(args.weights, "cuda")
    rows, unique, cuts = [], {}, {}
    for path in args.videos:
        key = sha256(path)
        if key not in unique:
            frames = decode(path)
            if args.single_cut:
                from transition import require_cut

                cuts[key] = require_cut(frames)
            unique[key] = analyze(model, frames, "cuda", args.batch_size, cut=cuts.get(key))
        rows.append({"file": path.name, "sha256": key})
        print(path.name, {k: round(v["mean"], 5) for k, v in unique[key].items()}, flush=True)
    report = {
        "files": rows,
        "by_sha256": unique,
        "model": RAFT_FILE,
        "model_sha256": RAFT_SHA256,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "fps": 24,
        "flow_updates": 12,
    }
    if cuts:
        report["first_post_frames"] = {key: cut + 1 for key, cut in cuts.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
