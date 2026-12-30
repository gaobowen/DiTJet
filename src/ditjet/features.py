"""Request-local, gated residual reuse for the middle of the H3 RES 20 stack."""

from contextlib import contextmanager

import torch
from torch import nn


def _probes(state):
    # Never let an unchanging prompt or a large reference dilute target drift.
    rows = []
    for kind in ("video", "audio"):
        indices = state.get(kind + "_indices")
        target = indices[state.get("num_condition_" + kind + "_rows", 0) :]
        if target.numel():
            rows.append(target[:: (target.numel() + 127) // 128])
    if not rows:
        raise ValueError("Feature reuse needs generated video or audio rows")
    return rows


def _eligible_steps(state, schedule):
    # Fresh on the first five passes and the final six. No consecutive hits,
    # no reuse during refinement or across a change of conditioning noise.
    candidates = list(range(5, 14, 2))
    conditioned = torch.cat(
        [
            state.get(kind + "_indices")[: state.get("num_condition_" + kind + "_rows", 0)]
            for kind in ("video", "audio")
        ]
    )
    if not conditioned.numel():
        return candidates
    clocks = torch.stack([t[ids[conditioned]] for t, ids in schedule])
    same = (clocks[1:] == clocks[:-1]).all(dim=1).tolist()
    return [i for i in candidates if same[i - 1]]


class ResidualRange(nn.Module):
    """Run a contiguous span or add its previous residual to the current input."""

    def __init__(self, layers, delta, probes, eligible, threshold, stats):
        super().__init__()
        self.layers = layers
        self.delta = delta
        self.probes = probes
        self.eligible = set(eligible)
        self.threshold = threshold
        self.stats = stats
        self.step = 0
        self.previous = None
        stats.update(hits=0, refreshes=0, hit_steps=[], relative_l1={}, bytes=delta.nbytes)

    def forward(self, x, *args, **kwargs):
        step = self.step
        self.step += 1
        if (
            x.shape != self.delta.shape
            or x.dtype != self.delta.dtype
            or x.device != self.delta.device
        ):
            raise ValueError("H3 packed features changed during denoising")
        save = step + 1 in self.eligible
        if save or step in self.eligible:
            probe = [x[0, rows, ::16].float() for rows in self.probes]
            if step in self.eligible and self.previous is not None:
                changes = [
                    (now - last).abs().mean() / last.abs().mean().clamp_min(1e-6)
                    for now, last in zip(probe, self.previous, strict=True)
                ]
                distance = torch.stack(changes).amax().item()
                self.previous = None
                if not 0 <= distance < float("inf"):
                    raise RuntimeError("Non-finite feature drift")
                self.stats["relative_l1"][str(step + 1)] = distance
                if distance <= self.threshold:
                    self.stats["hits"] += 1
                    self.stats["hit_steps"].append(step + 1)
                    return x + self.delta
            if save:
                self.previous = probe
                self.delta.copy_(x)
        for layer in self.layers:
            x = layer(x, *args, **kwargs)
        if save:
            torch.sub(x, self.delta, out=self.delta)
            self.stats["refreshes"] += 1
        return x


def prepare_reuse(model, state, opts, stats):
    """Allocate the persistent delta before the joint weight/KV budget is read."""
    if not opts.feature_threshold:
        return None
    layers = model.transformer_blocks
    lo, hi = max(8, opts.ref_kv_blocks), len(layers) - 4
    if lo >= hi:
        raise ValueError(
            "Feature reuse requires middle blocks after reference KV and before the tail"
        )
    schedule = state.get("row_timestep_plan")
    if len(schedule) != 20:
        raise ValueError("Feature reuse requires the H3 RES 20 clock")
    prompt = state.get("prompt_embeds")
    rows = state.get("token_tags").numel()
    width = layers[0].norm1.weight.numel()
    delta = prompt.new_empty((1, rows, width))
    info = stats["features"] = {"first": lo, "stop": hi, "threshold": opts.feature_threshold}
    module = ResidualRange(
        layers[lo:hi],
        delta,
        _probes(state),
        _eligible_steps(state, schedule),
        opts.feature_threshold,
        info,
    )
    return (lo, hi), module


@contextmanager
def reuse_blocks(model, reuse):
    # Leave stream hooks on the original layers. A hit never invokes a
    # skipped block, including its weight transfer and its timing hooks.
    if reuse is None:
        yield
        return
    (lo, hi), module = reuse
    original = model.transformer_blocks
    model.transformer_blocks = nn.ModuleList([*original[:lo], module, *original[hi:]])
    try:
        yield
    finally:
        model.transformer_blocks = original
