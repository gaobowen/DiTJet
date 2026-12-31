"""Request-local, gated residual reuse for the middle of the H3 RES 20 stack."""

import itertools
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

    def __init__(self, layers, delta, probes, eligible, threshold, stats, *, guard=None, depth=0):
        super().__init__()
        self.layers = layers
        self.delta = delta
        self.probes = probes
        self.eligible = set(eligible)
        self.threshold = threshold
        self.stats = stats
        self.step = 0
        self.previous = None
        self.guard = guard
        self.depth = depth
        self.video = None
        self.history = None
        self.offset = 0
        if guard is not None:
            stats["decisions"] = {}
        stats.update(hits=0, refreshes=0, hit_steps=[], relative_l1={}, bytes=delta.nbytes)

    def _transition_rows(self, transition, video, previous, decision, x, args, kwargs):
        """Return rows only for a protected reuse hit in the first group."""
        if self.depth != 0 or not transition.selective(self.step) or transition.stable(self.step):
            return None
        if transition.refresh_layout(self.step):
            decision["layout_refresh"] = True
            return None
        cache = self.history.cache if self.history is not None else None
        if self.history is None or (cache is not None and not cache.matches(self.depth, self.step)):
            decision["fallback"] = "missing transition history"
        elif kwargs or len(args) != 3:
            decision["fallback"] = "unsupported block arguments"
        else:
            active = transition.select(video, previous, decision, x)
            if active is not None:
                return active
        if cache is not None:
            cache.report["dense_fallbacks"] += 1
        return None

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
        cache = self.history.cache if self.history is not None else None
        capture = (
            save
            and self.history is not None
            and (cache is None or cache.matches(self.depth, step + 2))
        )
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
                hit = distance <= self.threshold
                if self.guard is not None:
                    video = self.guard.sample(x)
                    hit = self.guard.decide(
                        self.depth,
                        step + 1,
                        self.threshold,
                        distance,
                        video,
                        self.video,
                        self.stats,
                    )
                    previous, self.video = self.video, None
                    decision = self.stats["decisions"][str(step + 1)]
                    transition = getattr(self.guard, "transition", None)
                    if transition is not None and transition.cut is not None:
                        decision["cut"] = transition.cut
                        if self.depth == 0:
                            transition.assess(step + 1, self.guard.motion[str(step + 1)]["risk"])
                        # Do not weaken a motion veto. Propagate a freshly
                        # updated layout through the remaining layer groups.
                        if hit and not transition.allow_reuse(
                            step + 1, self.depth, distance, decision
                        ):
                            decision["reason"] = "transition"
                            self.guard.upstream = 0.0
                            hit = False
                            active = self._transition_rows(
                                transition, video, previous, decision, x, args, kwargs
                            )
                            if active is not None:
                                return self.history.recompute(
                                    self, x, args, active, decision, transport=transition.transport
                                )
                    elif self.history is not None and decision["reason"] in ("local", "upstream"):
                        from .tokens import active_rows

                        wide = cache is not None and cache.report["multi_reference"]
                        if kwargs or len(args) != 3:
                            decision["fallback"] = "unsupported block arguments"
                        elif decision.get("protect_detail"):
                            decision["fallback"] = "fine motion boundary"
                        elif wide and decision["reason"] == "local":
                            decision["fallback"] = "multi-reference local drift"
                        elif cache is not None and not cache.matches(self.depth, step + 1):
                            decision["fallback"] = "history not scheduled"
                        else:
                            active = active_rows(
                                self.guard.grid, self.guard.active, video, previous, wide=wide
                            )
                            if active.numel() * 3 <= video.size(0):
                                return self.history.recompute(self, x, args, active, decision)
                            decision["fallback"] = "broad motion"
                        if cache is not None:
                            cache.report["dense_fallbacks"] += 1
                if hit:
                    self.stats["hits"] += 1
                    self.stats["hit_steps"].append(step + 1)
                    return x + self.delta
            if save:
                self.previous = probe
                if self.guard is not None:
                    self.video = self.guard.sample(x)
                self.delta.copy_(x)
        for i, layer in enumerate(self.layers):
            if capture:
                with self.history.bind(layer, self.offset + i):
                    x = layer(x, *args, **kwargs)
            else:
                x = layer(x, *args, **kwargs)
        if save:
            torch.sub(x, self.delta, out=self.delta)
            self.stats["refreshes"] += 1
        return x


class GuardedRanges(nn.Module):
    """A downstream gate always measures the actual upstream output, even on a hit."""

    def __init__(self, ranges, info):
        super().__init__()
        self.ranges = nn.ModuleList(ranges)
        self.info = info
        info.update(hits=0, hit_steps=[], partial_steps=[], skipped_calls=0)

    def forward(self, x, *args, **kwargs):
        skipped = 0
        first = self.ranges[0]
        transition = getattr(first.guard, "transition", None)
        if transition is not None:
            if first.step + 1 in first.eligible:
                transition.observe(first.guard.scheduler.previous, first.step + 2, predict=True)
            elif first.step in first.eligible:
                transition.observe(first.guard.scheduler.previous, first.step + 1, predict=False)
                if first.history is not None and first.history.cache is not None:
                    first.history.cache.confirm(transition.cut)
        if first.step + 1 in first.eligible and first.history is not None:
            cache = first.history.cache
            if cache is not None:
                cache.plan(self.ranges, first.step + 2)
        for group in self.ranges:
            hits = group.stats["hits"]
            x = group(x, *args, **kwargs)
            if group.stats["hits"] != hits:
                skipped += len(group.layers)
        if skipped:
            self.info["skipped_calls"] += skipped
            if skipped == self.info["stop"] - self.info["first"]:
                self.info["hits"] += 1
                self.info["hit_steps"].append(self.ranges[0].step)
            else:
                self.info["partial_steps"].append(self.ranges[0].step)
        return x


def prepare_reuse(model, state, opts, stats, *, scheduler=None):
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
    probes = _probes(state)
    eligible = _eligible_steps(state, schedule)
    info = stats["features"] = {
        "first": lo,
        "stop": hi,
        "threshold": opts.feature_threshold,
        "input_bytes": rows * width * prompt.element_size(),
    }

    def make(start, end, report, **kwargs):
        return ResidualRange(
            layers[start:end],
            prompt.new_empty((1, rows, width)),
            probes,
            eligible,
            opts.feature_threshold,
            report,
            **kwargs,
        )

    if not opts.motion_guard:
        return (lo, hi), make(lo, hi, info)

    from .motion import MotionGuard

    _, ph, pw = model.config.patch_size
    grid = (
        state.get("num_latent_frames"),
        state.get("latent_height") // ph,
        state.get("latent_width") // pw,
    )
    video = state.get("video_indices")[state.get("num_condition_video_rows", 0) :]
    guard = MotionGuard(scheduler, grid, video, info)
    if opts.transition_guard:
        from .transition import TransitionGuard

        condition = state.get("video_indices")[: state.get("num_condition_video_rows", 0)]
        guard.transition = TransitionGuard(grid, info, condition)
        if opts.face_guard is not None and condition.numel():
            from .compensation import reference_face

            guard.transition.find_face = lambda: reference_face(
                state, (ph, pw), condition, opts.face_guard
            )
    # Multi-reference inputs retain their occlusion policy and halo.
    if (
        opts.detail_guard
        and len(state.get("normalized_references") or state.get("references") or ()) <= 1
    ):
        guard.detail = True
    # H3 normally has 38 eligible layers. Keep both edge groups symmetric.
    # A deep reference KV prefix can leave fewer than three layers.
    third = (hi - lo) // 3
    bounds = (lo, lo + third, hi - third, hi) if third else (lo, hi)
    info["groups"] = []
    ranges = []
    for depth, (start, end) in enumerate(itertools.pairwise(bounds)):
        report = {"first": start, "stop": end}
        ranges.append(make(start, end, report, guard=guard, depth=depth))
        info["groups"].append(report)
    info["bytes"] = sum(group.delta.nbytes for group in ranges)
    if opts.token_recompute:
        from .tokens import allocate_context

        history = allocate_context(layers, bounds, video, prompt, width, opts, info, state)
        for group in ranges:
            group.history = history
            if history is not None and history.cache is None:
                group.offset = group.stats["first"] - lo
        if opts.token_history == "int8":
            info["conditional_steps"] = [step + 1 for step in eligible]
    return bounds, GuardedRanges(ranges, info)


@contextmanager
def reuse_blocks(model, reuse):
    # Leave stream hooks on the original layers. A hit never invokes a
    # skipped block, including its weight transfer and its timing hooks.
    if reuse is None:
        yield
        return
    bounds, module = reuse
    lo, hi = bounds[0], bounds[-1]
    original = model.transformer_blocks
    model.transformer_blocks = nn.ModuleList([*original[:lo], module, *original[hi:]])
    try:
        yield
    finally:
        model.transformer_blocks = original
