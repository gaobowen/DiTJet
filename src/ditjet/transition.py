"""Request-local H3 shot-change protection on the generated latent grid."""

import math

import torch
from torch.nn import functional as F


def detect_cut(clean, grid):
    """Find a sustained edit in a clean RES estimate. Indices are zero-based.

    Five successive H3 latent frames span one complete VAE period. Compare
    windows one period wide and normalize each edge against its own phase.
    The spatial median suppresses changes confined to a small object.
    """
    frames, height, width = grid
    if clean is None or clean.ndim != 2 or clean.size(0) != frames * height * width:
        raise ValueError("Expected the generated H3 video grid")
    period = 5
    if frames < 3 * period:
        return {"index": None}
    video = clean.float().reshape(frames, height * width, -1)
    scale = video.abs().mean().clamp_min(1e-6)
    edges = video.diff(dim=0).abs().mean(-1).median(-1).values / scale
    pad = (-len(edges)) % period
    phases = F.pad(edges, (0, pad), value=float("nan")).view(-1, period)
    floor = phases.nanmedian(0).values.clamp_min(0.1)
    sharp = (phases / floor).flatten()[: len(edges)]
    # The two windows around boundary i contain [i-5,i) and [i,i+5).
    sums = F.pad(video.cumsum(dim=0), (0, 0, 0, 0, 1, 0))
    means = (sums[period:] - sums[:-period]) / period
    delta = (means[period:] - means[:-period]).abs().mean(-1).median(-1).values / scale
    valid = slice(period - 1, frames - period)
    edge, contrast = edges[valid], sharp[valid]
    index = (delta * contrast.clamp_max(3)).argmax()
    peak, spread, ratio, offset = torch.stack(
        (edge[index], delta[index], contrast[index], index)
    ).tolist()
    if not all(math.isfinite(v) for v in (peak, spread, ratio)):
        raise RuntimeError("Non-finite shot estimate")
    # A pulse has a large edge but little change between the window means.
    confirmed = peak >= 0.45 and spread >= max(0.65, 0.60 * peak) and ratio >= 1.6
    return {
        "index": int(offset) + period if confirmed else None,
        "edge": peak,
        "sustained": spread,
        "phase_ratio": ratio,
    }


class TransitionGuard:
    """Predict before recording the slab, confirm on the next clean estimate."""

    def __init__(self, grid, info):
        self.grid = grid
        self.steps = info["transition"] = {}
        self.cut = self.target = None

    def observe(self, clean, target, *, predict):
        sample = detect_cut(clean, self.grid)
        key = str(target)
        self.cut = None
        if predict:
            self.target = target
            self.steps[key] = {"prediction": sample}
            return
        if target != self.target:
            raise RuntimeError("Missing shot prediction for the current step")
        step = self.steps[key]
        step["confirmation"] = sample
        a, b = step["prediction"]["index"], sample["index"]
        if a is not None and b is not None and abs(a - b) <= 1:
            self.cut = min(a, b)
        step["cut"] = self.cut
        self.target = None

    @staticmethod
    def selective(target):
        # In RES 20, anchor the early structural passes and the start of
        # the detail tail. Only the central passes can replay across edits.
        return 8 <= target < 14

    def predicted(self, target):
        return self.target == target and self.steps[str(target)]["prediction"]["index"] is not None

    def select(self, current, previous, decision):
        """Refresh the edit itself and a spatially ranked subset in the new shot.

        The old shot serves as a bank of subject features. Remove the spatial
        mean per frame to downweight the new background. Aggregate across time
        to retain features even when they are briefly occluded or turned away.
        """
        cut = self.cut
        frames, h, w = self.grid
        area = h * w
        # Both sides of the edit and one following latent are always fresh.
        first, stop = cut - 1, cut + 2
        n = frames - stop
        capacity = (2 * frames * area // 3 - 3 * area) // n
        # Reserve about half the clip for a short new shot before
        # discarding patches. A long shot retains the per-frame quota.
        half_budget = (frames * area // 2 - 3 * area) // n
        count = min(area, max((3 * area + 3) // 4, half_budget), capacity)
        if count <= 0:
            decision["fallback"] = "short transition"
            return None
        decision.update(boundary_rows=3 * area, post_rows_per_frame=count)
        if count == area:
            return torch.arange(first * area, frames * area, device=current.device)
        features = current.float().view(frames, area, -1)
        centered = features - features.mean(dim=1, keepdim=True)
        prior = centered[:cut].mean(0).T.view(1, -1, h, w)
        prior = F.adaptive_avg_pool2d(prior, (min(h, 16), min(w, 16))).flatten(2)[0]
        post = F.normalize(centered[stop:], dim=-1)
        affinity = (post @ F.normalize(prior, dim=0)).amax(-1).clamp_min_(0)
        old = previous.float().view_as(features)[stop:]
        drift = (features[stop:] - old).abs().mean(-1) / old.abs().mean(-1).clamp_min(1e-6)
        # Add a spatial halo around high-affinity patches. Keep a per-frame
        # quota so a single burst of motion cannot starve the later frames.
        halo = F.max_pool2d(affinity.view(n, 1, h, w), 3, 1, 1).view(n, area)
        score = affinity + halo + drift
        selected = score.topk(count, dim=1).indices
        rows = selected + torch.arange(stop, frames, device=current.device)[:, None] * area
        seam = torch.arange(first * area, stop * area, device=current.device)
        result = torch.cat((seam, rows.flatten().sort().values))
        return result
