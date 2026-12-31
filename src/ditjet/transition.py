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

    def __init__(self, grid, info, condition=None):
        self.grid = grid
        # Sample only visual conditioning positions, even for mixed audio/video inputs.
        self.reference = None
        if condition is not None and condition.numel():
            self.reference = condition[:: (condition.numel() + 511) // 512]
        self.find_face = None
        self.face = None
        self.transport = None
        self.motion_cut = None
        self.steps = info["transition"] = {}
        self.cut = self.target = None
        self.reused_groups = 0

    def observe(self, clean, target, *, predict):
        self.transport = None
        sample = detect_cut(clean, self.grid)
        key = str(target)
        self.cut = None
        self.reused_groups = 0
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
        if self.motion_cut != self.cut:
            self.motion_cut = None
        step["cut"] = self.cut
        self.target = None

    @staticmethod
    def selective(target):
        # In RES 20, anchor the early structural passes and the start of
        # the detail tail. Only the central passes can replay across edits.
        return 8 <= target < 14

    def predicted(self, target):
        return self.target == target and self.steps[str(target)]["prediction"]["index"] is not None

    def stable(self, target):
        """Reuse only between two protected layout/detail passes on a settled edit."""
        if target != 10:
            return False
        prior = self.steps.get(str(target - 2))
        current = self.steps.get(str(target))
        if not prior or not current or prior.get("cut") is None:
            return False
        # The normal detector tolerates a one-frame shift and records
        # the earlier index. Require exact agreement for skipping work.
        return all(
            sample["index"] == prior["cut"]
            for step in (prior, current)
            for sample in (step["prediction"], step.get("confirmation", step["prediction"]))
        )

    def _face(self, target):
        if self.find_face is not None:
            self.face = self.find_face()
            self.find_face = None
            self.steps[str(target)]["face_probes"] = (
                0 if self.face is None else self.face.rows.numel()
            )
        return self.face is not None

    def confirmed_long_shot(self, cut):
        # The selective query cap cannot cover this entire second shot.
        # Duration alone is unreliable when the layout was unsettled at pass 6.
        return (
            cut is not None
            and 3 * (self.grid[0] - cut + 1) > 2 * self.grid[0]
            and self.steps.get("6", {}).get("cut") == cut
        )

    def skip_layout_history(self, target):
        """Skip recording only when the previous confirmed edit supports the prediction."""
        if target != 8:
            return False
        cut = self.steps[str(target)]["prediction"]["index"]
        if self.confirmed_long_shot(cut) and self._face(target):
            self.steps[str(target)]["skipped_layout_history"] = True
            return True
        return False

    def assess(self, target, risk):
        """Latch the risk for the same edit through its later detail update."""
        if self.cut is None or not self.selective(target):
            return
        long_shot = self.confirmed_long_shot(self.cut)
        if (long_shot or risk >= 0.9) and self._face(target):
            self.motion_cut = self.cut
            self.steps[str(target)]["face_trigger"] = "long shot" if long_shot else "high motion"

    def refresh_layout(self, target):
        return target == 8 and self.cut is not None and self.motion_cut == self.cut

    def allow_reuse(self, target, depth, distance, decision):
        # Called only on a motion-gate hit. Never reuse a downstream
        # residual after an earlier group had to refresh at this step.
        if depth != self.reused_groups or not self.stable(target):
            return False
        # Retain the normal local and upstream vetoes. A marginal change
        # at the layout group still needs an update.
        if depth == 0 and max(distance, decision["local_l1"]) > 0.9 * decision["limit"]:
            return False
        self.reused_groups += 1
        return True

    def _budget(self, cut):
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
        return first, stop, count

    def fresh_span(self, target):
        """Video rows certain to be overwritten if this prediction is confirmed."""
        cut = self.steps[str(target)]["prediction"]["index"]
        frames, h, w = self.grid
        first, stop, count = self._budget(cut)
        area = h * w
        return cut, first * area, (frames if count == area else stop) * area

    def select(self, current, previous, decision, packed=None):
        """Refresh the edit itself and a spatially ranked subset in the new shot.

        The old shot serves as a bank of subject features. Remove the spatial
        mean per frame to downweight the new background. Aggregate across time
        to retain features even when they are briefly occluded or turned away.
        """
        cut = self.cut
        frames, h, w = self.grid
        area = h * w
        first, stop, count = self._budget(cut)
        n = frames - stop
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
        if self.reference is not None:
            # Match visual conditioning features as well as the outgoing
            # shot. A static landmark can be present in the new shot only.
            ref = packed[0, self.reference, ::64].float()
            ref = F.normalize(ref - ref.mean(0), dim=-1)
            matches = (post @ ref.T).amax(-1).clamp_min_(0)
            score = score + matches + matches.mean(0)
            decision["reference_probes"] = len(ref)
            # Seed one winner per 2x2 tile before filling the remaining
            # budget globally. Use original packed positions for attention.
            if count >= ((h + 1) // 2) * ((w + 1) // 2):
                _, winners = F.max_pool2d(
                    score.view(n, 1, h, w), 2, 2, ceil_mode=True, return_indices=True
                )
                score.scatter_(1, winners.flatten(1), torch.inf)
                decision["coverage_tiles"] = winners[0].numel()
        protected = self.face is not None and self.motion_cut == cut
        if protected:
            from .compensation import face_track, match

            face = packed[0, self.face.rows, ::16].float() - packed[
                0, self.reference, ::16
            ].float().mean(0)
            patches = packed[0, -n * area :, ::16].float().view(n, area, -1)
            mask, track = face_track(patches, face, h, w, self.face.center)
            # Preserve a second candidate without the position prior. This
            # can cover a displaced subject or matching context in the shot.
            coarse = packed[0, self.face.rows, ::64].float() - packed[
                0, self.reference, ::64
            ].float().mean(0)
            context, peaks = face_track(features[stop:], coarse, h, w)
            score.masked_fill_(mask | context, torch.inf)
            decision["face_track"] = track.tolist()
            decision["context_peaks"] = peaks.tolist()
            # Do not drop face or spatial coverage rows on a very small grid.
            if torch.isinf(score).sum(1).max().item() > count:
                decision["fallback"] = "face coverage exceeds replay budget"
                return None
        selected = score.topk(count, dim=1).indices
        rows = selected + torch.arange(stop, frames, device=current.device)[:, None] * area
        if protected:
            self.transport = match(features[stop:], old, h, w, rows, stop * area, decision)
        seam = torch.arange(first * area, stop * area, device=current.device)
        result = torch.cat((seam, rows.flatten().sort().values))
        return result
