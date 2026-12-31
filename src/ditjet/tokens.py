"""Selective H3 group updates with full-length attention context."""

import itertools
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .config import MIB


def active_rows(grid, hot, current, previous, *, wide=False):
    """Select moving patches, a spatial and temporal halo, and isolated feature outliers."""
    video = current.size(0)
    mask = current.new_zeros(video, dtype=torch.float32)
    mask.index_fill_(0, hot, 1)
    window = (3, 5, 5) if wide else (3, 3, 3)
    halo = F.max_pool3d(
        mask.view(1, 1, *grid), window, stride=1, padding=tuple(v // 2 for v in window)
    ).flatten()
    # A small moving object may be outside the strongest motion peaks.
    old = previous.float()
    change = (current.float() - old).abs().mean(-1) / old.abs().mean(-1).clamp_min(1e-6)
    extra = change.topk(max(1, video // 100)).indices
    halo.index_fill_(0, extra, 1)
    return halo.nonzero().flatten()


class TokenContext:
    """Store the previous full pass's post-AdaLN video inputs, never the text or audio.

    Rows before the generated video (including references) are recomputed for
    their effect on subsequent attention. The history is separate from the
    reference KV cache and never owns a reference to a swapped parameter.
    """

    def __init__(self, buffer, prefix, report, *, compact=False):
        self.buffer = buffer
        self.prefix = prefix
        self.report = report
        self.transport = None
        self.cache = None
        if compact:
            from .history import ActivationCache

            self.cache = ActivationCache(buffer, report)
            return
        self.copy_stream = None
        self.staging = None
        if not buffer.is_cuda and buffer.is_pinned():
            # One fixed packed buffer is visible to the weight/KV planner.
            # Recording transient block activations on the transfer stream
            # instead fragments the low-VRAM allocator during FFN expansion.
            self.staging = torch.empty(
                (1, prefix + buffer.size(1), buffer.size(2)), device="cuda", dtype=buffer.dtype
            )
            self.copy_stream = torch.cuda.Stream()
            self.staging.record_stream(self.copy_stream)
        report["staging_bytes"] = self.staging.nbytes if self.staging is not None else 0

    def capture(self, index, states):
        video = states[0, self.prefix :]
        if self.cache is not None:
            self.cache.capture(index, video)
            return
        dest = self.buffer[index]
        if self.copy_stream is None:
            dest.copy_(video)
        else:
            stream = self.copy_stream
            current = torch.cuda.current_stream()
            current.wait_stream(stream)
            stage = self.staging[0, self.prefix :]
            stage.copy_(video)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                dest.copy_(stage, non_blocking=True)
            self.report["d2h_bytes"] += dest.nbytes

    def restore(self, index, states, selected):
        # Do not mutate the snapshot. Inactive rows supply K/V only, using
        # the layer's own input from the preceding full denoising pass.
        if self.cache is not None:
            full = states.new_empty((1, self.report["rows"], states.size(-1)))
            self.cache.restore(index, full[0, self.prefix :])
        else:
            src = self.buffer[index]
            if self.copy_stream is None:
                full = states.new_empty((1, self.prefix + src.size(0), src.size(1)))
            else:
                torch.cuda.current_stream().wait_stream(self.copy_stream)
                full = self.staging
                self.report["h2d_bytes"] += src.nbytes
            full[0, self.prefix :].copy_(src, non_blocking=True)
        # Align the saved frame before fresh queries overwrite any source pixels.
        if self.transport is not None:
            self.transport.apply(full[0, self.prefix :])
        full.index_copy_(1, selected, states)
        return full

    @contextmanager
    def bind(self, layer, index, selected=None, *, query_cap=None):
        proc = layer.attn.processor
        if proc.cache is not None or proc.context is not None:
            raise RuntimeError("Token replay must be outside the reference KV prefix")
        proc.context = self, index, selected, query_cap
        try:
            yield
        finally:
            proc.context = None

    def recompute(self, group, x, args, video, decision, *, transport=None):
        # The H3 model passes the full time embedding, per-row AdaLN IDs and
        # original rotary angles positionally. The attention processor gathers
        # Q angles and keeps the original positions for every key.
        temb, ids, angles = args
        prefix = torch.arange(self.prefix, device=x.device)
        selected = torch.cat((prefix, video + self.prefix))
        compact = x.index_select(1, selected)
        chosen_ids = ids.index_select(0, selected)
        # On A100, one long selective query tile can round differently
        # from 4096 + a short tail. Keep K/V and dense queries adaptive.
        cap = 4096 if decision.get("reason") == "transition" else None
        if cap is not None:
            limit = group.layers[0].attn.processor.chunk or cap
            decision["query_chunk"] = min(cap, limit, selected.numel())
        self.transport = transport
        try:
            for i, layer in enumerate(group.layers):
                with self.bind(layer, group.offset + i, selected, query_cap=cap):
                    compact = layer(compact, temb, chosen_ids, angles)
        finally:
            self.transport = None
        result = x + group.delta
        if transport is not None:
            rows = transport.rows + self.prefix
            result[0, rows] = x[0, rows] + transport.interpolate(group.delta[0, self.prefix :])
        result.index_copy_(1, selected, compact)
        n = len(group.layers)
        decision.update(query_rows=selected.numel(), video_rows=video.numel())
        self.report["partial_calls"] += n
        self.report["query_rows"] += n * selected.numel()
        self.report["saved_query_rows"] += n * (x.size(1) - selected.numel())
        return result


def allocate_context(blocks, bounds, video, prompt, width, opts, info, state):
    """Account for the full INT8 slab before committing weights and reference KV."""
    from .memory import block_bytes, weight_budget

    total = state.get("token_tags").numel()
    start = total - video.numel()
    report = info["tokens"] = {
        "rows": total,
        "video_rows": video.numel(),
        "partial_calls": 0,
        "query_rows": 0,
        "saved_query_rows": 0,
        "h2d_bytes": 0,
        "d2h_bytes": 0,
        "storage": "disabled",
        "bytes": 0,
    }
    if not torch.equal(video, torch.arange(start, total, device=video.device)):
        report["fallback"] = "non-contiguous target video"
        return None
    compact = opts.token_history == "int8"
    report["multi_reference"] = (
        len(state.get("normalized_references") or state.get("references") or ()) > 1
    )
    if compact:
        from .history import GROUP, encoded_bytes

        if width % GROUP:
            report["fallback"] = "unaligned activation width"
            return None
        layers = max(b - a for a, b in itertools.pairwise(bounds))
        shape = (layers, encoded_bytes(video.numel() * width))
        dtype = torch.uint8
        size = layers * shape[1]
    else:
        shape = (bounds[-1] - bounds[0], video.numel(), width)
        dtype = prompt.dtype
        size = shape[0] * shape[1] * width * prompt.element_size()
        report["codec"] = "bf16"
    host = False
    if prompt.is_cuda:
        kv = 0
        if opts.ref_kv_blocks:
            refs = sum(state.get("num_condition_" + k + "_rows", 0) for k in ("audio", "video"))
            kv = 2 * refs * blocks[0].attn.inner_dim * prompt.element_size() * opts.ref_kv_blocks
        sizes = [block_bytes(layer) for layer in blocks]
        budget = weight_budget(opts) - info["input_bytes"]
        host = sum(sizes) + kv + size > budget
        # Joint compact streaming starts with just one GPU staging row.
        # After placement, spend unclaimed space on a device history prefix.
        if (
            compact
            and opts.adaptive
            and opts.joint_kv
            and not (opts.compact_weights and opts.prefetch)
        ):
            from .adaptive import history_fits

            host = not history_fits(sizes, budget, size, kv, opts.prefetch)
    if host:
        import psutil

        if size > min(3072 * MIB, psutil.virtual_memory().available // 4):
            report["fallback"] = "host memory budget"
            return None
    try:
        buffer = torch.empty(
            shape, device="cpu" if host else prompt.device, dtype=dtype, pin_memory=host
        )
        history = TokenContext(buffer, start, report, compact=compact)
    except RuntimeError as exc:
        if not host and not isinstance(exc, torch.cuda.OutOfMemoryError):
            raise
        report["fallback"] = "history allocation failed"
        return None
    report.update(storage="pinned" if host else prompt.device.type, bytes=size)
    return history
