"""Motion-aware residual gates for packed H3 video rows.

Use the clean estimate already produced by the previous full RES pass. This
contains only the generated video, in frame-major, then row-major order.
"""

import math

import torch
from torch.nn import functional as F


def motion_map(clean, grid):
    """Return active target-row indices and dimensionless motion diagnostics."""
    frames, _height, _width = grid
    if clean is None or clean.ndim != 2 or clean.shape[0] != math.prod(grid) or frames < 3:
        raise ValueError("Expected a previous RES estimate matching the generated video grid")
    video = clean.float().view(*grid, -1)
    scale = video.abs().mean().clamp_min(1e-6)
    velocity = video.diff(dim=0)
    speed = velocity.abs().mean(-1)
    # Measure changes in the direction or magnitude of motion and differences
    # between neighbouring trajectories. Both can spike on a moving silhouette.
    accel = velocity.diff(dim=0).abs().mean(-1) * 0.5
    turn = torch.maximum(F.pad(accel, (0, 0, 0, 0, 0, 1)), F.pad(accel, (0, 0, 0, 0, 1, 0)))
    dx = velocity.diff(dim=2).abs().mean(-1)
    dy = velocity.diff(dim=1).abs().mean(-1)
    edge = (
        torch.maximum(
            torch.maximum(F.pad(dx, (1, 0)), F.pad(dx, (0, 1))),
            torch.maximum(F.pad(dy, (0, 0, 1, 0)), F.pad(dy, (0, 0, 0, 1))),
        )
        * 0.5
    )

    # Subtract the spatial background separately for each frame pair so
    # residual noise or a global pan cannot hide a small moving object.
    def contrast(field):
        floor = field.flatten(1).median(1).values[:, None, None]
        return (field - floor).clamp_min_(0) / scale

    local = contrast(speed)
    boundary = contrast(turn) + contrast(edge)
    saliency = local + boundary * 0.5
    # Score both endpoints of a moving pair. No duplicate rows when several
    # adjacent frames of the same object are selected.
    activity = torch.maximum(
        F.pad(saliency, (0, 0, 0, 0, 1, 0)), F.pad(saliency, (0, 0, 0, 0, 0, 1))
    )
    k = min(64, max(1, activity.numel() // 100))
    hot = activity.flatten().topk(k).indices
    wide = speed.mean() / scale
    peak = local.flatten().topk(k).values.mean()
    crossing = boundary.flatten().topk(k).values.mean()
    risk = 0.30 * (2 * wide).clamp_max(1) + 0.45 * peak.clamp_max(1) + 0.25 * crossing.clamp_max(1)
    values = torch.stack((wide, peak, crossing, risk, activity.amax())).tolist()
    if not all(math.isfinite(x) for x in values):
        raise RuntimeError("Non-finite motion estimate")
    info = dict(zip(("mean_motion", "local_motion", "boundary", "risk", "maximum"), values))
    t, y, x = (int(v) for v in torch.unravel_index(hot[0], grid))
    info["peak_cell"] = [t, y, x]
    info["active_rows"] = k
    return hot, info


def dynamic_threshold(base, depth, step, risk):
    """Protect early structure, late detail and high motion. Steps are one-based."""
    phase = 1.0 - 0.05 * abs(step - 10)
    return base * (1.0, 0.90, 0.70)[depth] * phase / (1.0 + 0.5 * risk)


def concentrated(motion):
    return motion["boundary"] >= 1 and motion["local_motion"] >= 1.9 * motion["mean_motion"]


class MotionGuard:
    """Share the motion map across gates, but measure drift at each depth."""

    def __init__(self, scheduler, grid, rows, stats):
        if scheduler is None or math.prod(grid) != rows.numel() or grid[0] < 3:
            raise ValueError("Motion guard needs RES 20 and the generated video patch grid")
        self.scheduler = scheduler
        self.grid = grid
        self.rows = rows
        self.motion = stats["motion"] = {}
        stats["grid"] = list(grid)
        self.active = None
        self.detail = False
        self.upstream = 0.0

    def sample(self, x):
        # All spatial and temporal positions, but only 1/64 of channels.
        return x[0, self.rows, ::64]

    def decide(self, depth, step, base, drift, current, previous, stats):
        key = str(step)
        if depth == 0:
            self.active, self.motion[key] = motion_map(self.scheduler.previous, self.grid)
            self.upstream = 0.0
        risk = self.motion[key]["risk"]
        limit = dynamic_threshold(base, depth, step, risk)
        # Fast movement relative to the rest of the scene and a strong
        # boundary together indicate a small interactive foreground object.
        # Protect its layout before responding to finer local fluctuations.
        protect = self.detail and depth == 0 and concentrated(self.motion[key])
        if protect:
            limit *= 0.9
        now = current[self.active].float()
        old = previous[self.active].float()
        relative = (now - old).abs().mean(-1) / old.abs().mean(-1).clamp_min(1e-6)
        # An active fingertip or rim can occupy only a few patch rows.
        local = relative.topk(max(1, relative.numel() // 8)).values.mean().item()
        if not math.isfinite(local):
            raise RuntimeError("Non-finite local feature drift")
        # Adding an old residual can make the next input look artificially
        # stable. Keep a floor from the largest change since the last fresh
        # group. Never propagate this floor across a recomputation or pass.
        floor = 0.8 * self.upstream
        if drift > limit:
            reason = "global"
        elif local > limit:
            reason = "local"
        elif floor > limit:
            reason = "upstream"
        else:
            reason = "reuse"
        self.upstream = max(self.upstream, local, drift) if reason == "reuse" else 0.0
        stats["decisions"][key] = {
            "limit": limit,
            "local_l1": local,
            "upstream_floor": floor,
            "reason": reason,
        }
        if protect:
            stats["decisions"][key]["protect_detail"] = True
        return reason == "reuse"
