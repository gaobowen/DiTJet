"""Block-scaled post-AdaLN video history. One contiguous copy per layer."""

import torch

GROUP = 128


def encoded_bytes(elements):
    if elements % GROUP:
        raise ValueError("Expected whole activation groups")
    return elements + 2 * (elements // GROUP)


def encode(video, packed):
    """Signed codes followed by the original BF16 maximum for each group."""
    n = video.numel()
    groups = video.view(-1, GROUP)
    codes = packed[:n].view(torch.int8).view_as(groups)
    peaks = packed[n:].view(torch.bfloat16)
    if video.is_cuda:
        from .kernels import pack_history

        pack_history(groups, codes, peaks)
    else:
        peaks.copy_(groups.abs().amax(1))
        scale = peaks.float().clamp_min(1e-30)[:, None]
        codes.copy_((groups.float() * (127 / scale)).round().clamp_(-127, 127))


def decode(packed, video):
    n = video.numel()
    groups = video.view(-1, GROUP)
    codes = packed[:n].view(torch.int8).view_as(groups)
    peaks = packed[n:].view(torch.bfloat16)
    if video.is_cuda:
        from .kernels import unpack_history

        unpack_history(codes, peaks, groups)
    else:
        groups.copy_(codes.float() * (peaks.float() / 127)[:, None])


def forecast(ranges, target, multi):
    """Reserve at most one group. A wrong guess costs a full update, never stale data."""
    from .motion import concentrated, dynamic_threshold, motion_map

    guard = ranges[0].guard
    transition = getattr(guard, "transition", None)
    if transition is not None and transition.predicted(target):
        if transition.skip_layout_history(target):
            return None
        # Correct post-cut rows before the first residual could be reused.
        return 0 if transition.selective(target) and not transition.stable(target) else None
    last = len(ranges) - 1
    # Preserve the layout when combining references. Only the final group
    # may use local replay, and never on the first structural decision.
    if not guard.motion:
        if multi:
            return None
        _, motion = motion_map(guard.scheduler.previous, guard.grid)
        if getattr(guard, "detail", False) and concentrated(motion):
            return None
        return 0 if motion["risk"] >= 0.65 else last

    key = next(reversed(guard.motion))
    if getattr(guard, "detail", False) and concentrated(guard.motion[key]):
        # No layer history is needed for a protected full refresh.
        return None
    risk = guard.motion[key]["risk"]
    best, choice = 0.9, None
    for depth, group in enumerate(ranges):
        if multi and depth != last:
            continue
        prev = group.stats["decisions"][key]
        limit = dynamic_threshold(group.threshold, depth, target, risk)
        # A full refresh earlier in the stack masks downstream demand.
        # Favour the tightest gate after it, otherwise project recent
        # local drift onto the upcoming sampling phase.
        if prev["reason"] == "global":
            score = 1.0 if depth == last else 0.0
        else:
            score = max(prev["local_l1"], prev["upstream_floor"]) / limit
        if prev["reason"] == "reuse" and score < 1.0:
            # A near miss on a stable group need not start another transfer.
            continue
        if score >= best:
            best, choice = score, depth
    return choice


class ActivationCache:
    """Reusable INT8 slab. The transfer stream owns a single compressed GPU slot."""

    def __init__(self, buffer, report):
        self.buffer = buffer
        self.report = report
        self.target = self.depth = None
        self.stop = 0
        self.stream = self.slot = None
        self.prefetched = None
        self.prefix = None
        self.cut = None
        self.segments = None
        self.payload = buffer.size(1)
        if not buffer.is_cuda and buffer.is_pinned():
            self.stream = torch.cuda.Stream()
            self.slot = torch.empty_like(buffer[0], device="cuda")
            self.slot.record_stream(self.stream)
        report.update(
            codec="int8",
            group_size=GROUP,
            saved_layers=0,
            planned_groups={},
            omitted_rows={},
            invalidated_steps=[],
            omitted_h2d_bytes=0,
            omitted_d2h_bytes=0,
            staging_bytes=self.slot.nbytes if self.slot is not None else 0,
            prefetched_layers=0,
            dense_fallbacks=0,
            prefix_bytes=0,
            prefix_layers=0,
            prefix_captures=0,
            prefix_replays=0,
        )

    def promote(self, spare):
        """Keep the first rows of every predicted group on device, before capture."""
        if self.stream is None or self.prefix is not None or self.report["saved_layers"]:
            return 0
        layers = min(len(self.buffer), spare // self.slot.nbytes)
        if layers <= 0:
            return 0
        try:
            self.prefix = torch.empty_like(self.buffer[:layers], device=self.slot.device)
        except torch.cuda.OutOfMemoryError:
            self.report["prefix_fallback"] = "allocation failed"
            return 0
        self.report.update(storage="hybrid", prefix_bytes=self.prefix.nbytes, prefix_layers=layers)
        return self.prefix.nbytes

    def plan(self, ranges, target):
        self.target = target
        self.depth = forecast(ranges, target, self.report["multi_reference"])
        self.report["planned_groups"][str(target)] = self.depth
        if self.depth is not None:
            self.stop = len(ranges[self.depth].layers)

        self.cut = self.segments = None
        self.payload = self.buffer.size(1)
        transition = getattr(ranges[0].guard, "transition", None)
        if self.depth == 0 and transition is not None and transition.predicted(target):
            self.cut, lo, hi = transition.fresh_span(target)
            rows = self.report["video_rows"]
            stride, remainder = divmod(self.payload, rows)
            if remainder or stride % (GROUP + 2) or not 0 <= lo < hi <= rows:
                raise ValueError("Invalid activation history layout")
            # Keep complete quantization groups on either side of the
            # seam. Both segments travel as one contiguous DMA payload.
            self.payload -= (hi - lo) * stride
            self.segments = [(slice(0, lo), slice(0, lo * stride))]
            if hi < rows:
                self.segments.append((slice(hi, rows), slice(lo * stride, self.payload)))
            self.report["omitted_rows"][str(target)] = hi - lo

    def confirm(self, cut):
        """A shifted or rejected cut cannot use a snapshot with a hole."""
        if self.cut is not None and self.cut != cut:
            self.depth = None
            self.report["invalidated_steps"].append(self.target)

    def _encode(self, video, packed):
        if self.segments is None:
            return encode(video, packed)
        for rows, data in self.segments:
            encode(video[rows], packed[data])

    def _decode(self, packed, video):
        if self.segments is None:
            return decode(packed, video)
        # TokenContext.restore immediately fills the omitted positions
        # with fresh inputs, before any K or V projection can access them.
        for rows, data in self.segments:
            decode(packed[data], video[rows])

    def matches(self, depth, target):
        return self.depth == depth and self.target == target

    def capture(self, index, video):
        dest = self.buffer[index]
        if self.prefix is not None and index < len(self.prefix):
            self._encode(video, self.prefix[index])
            self.report["prefix_captures"] += 1
        elif self.stream is None:
            self._encode(video, dest)
        else:
            current = torch.cuda.current_stream()
            current.wait_stream(self.stream)
            self._encode(video, self.slot)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                dest[: self.payload].copy_(self.slot[: self.payload], non_blocking=True)
            self.report["d2h_bytes"] += self.payload
            self.report["omitted_d2h_bytes"] += dest.nbytes - self.payload
        self.report["saved_layers"] += 1

    def _enqueue(self, index):
        with torch.cuda.stream(self.stream):
            self.slot[: self.payload].copy_(self.buffer[index, : self.payload], non_blocking=True)
        self.report["h2d_bytes"] += self.payload
        self.report["omitted_h2d_bytes"] += self.slot.nbytes - self.payload
        self.prefetched = index

    def restore(self, index, video):
        if self.prefix is not None and index < len(self.prefix):
            if index + 1 == len(self.prefix) and index + 1 < self.stop:
                self._enqueue(index + 1)
                self.report["prefetched_layers"] += 1
            self._decode(self.prefix[index], video)
            self.report["prefix_replays"] += 1
            return
        if self.stream is None:
            self._decode(self.buffer[index], video)
            return
        if self.prefetched is None:
            self._enqueue(index)
        if self.prefetched != index:
            raise RuntimeError("Out of order activation replay")
        current = torch.cuda.current_stream()
        current.wait_stream(self.stream)
        self._decode(self.slot, video)
        self.prefetched = None
        # Only fetch after the guard chose replay. Start the following copy
        # as soon as the decoder has consumed this slot, before K/V and FFN.
        if index + 1 < self.stop:
            self.stream.wait_stream(current)
            self._enqueue(index + 1)
            self.report["prefetched_layers"] += 1
