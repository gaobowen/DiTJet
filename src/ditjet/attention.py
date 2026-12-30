"""Chunked dense attention and optional request-local reference K/V snapshots."""

from contextlib import contextmanager

import torch
from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
from torch.nn import functional as F

from .config import MIB
from .quant import PackedLinear


@contextmanager
def _projection(layer):
    # Each dequantized matrix must expire before its block's swap slot is released.
    if not isinstance(layer, PackedLinear) or layer.mode != "int8":
        yield
        return
    try:
        layer.reuse = True
        yield
    finally:
        layer.expanded = None
        layer.reuse = False


class ChunkedAttention:
    def __init__(
        self, chunk, fused=False, *, start=0, cache=None, refresh=(), stats=None, fast_stats=None
    ):
        self.chunk = chunk
        self.fused = fused
        self.start = start
        self.cache = cache
        self.refresh = refresh
        self.stats = stats
        self.step = 0
        self.fast_stats = fast_stats
        self.context = None

    def rotate(self, x, angles, i, j):
        if angles is None:
            return x
        cos, sin = angles
        if self.fused:
            from .kernels import rope_pair

            return rope_pair(x, None, cos[i:j], sin[i:j])[0]
        return _apply_rotary_emb(x, cos[i:j], sin[i:j])

    def normalize(self, x, norm, angles, i, j, out=None):
        if (
            self.fast_stats is not None
            and angles is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            from .kernels import norm_rope

            self.fast_stats["norm_rope"] = self.fast_stats.get("norm_rope", 0) + 1
            return norm_rope(x, norm, angles[0][i:j], angles[1][i:j], out)
        result = self.rotate(norm(x), angles, i, j)
        return result if out is None else out.copy_(result)

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        x = hidden_states
        if x.shape[0] != 1 or attn.fused_projections:
            raise ValueError("Expected one packed H3 sequence with separate Q/K/V")
        kv = x
        query_angles = rotary_emb
        if self.context is not None:
            history, index, selected = self.context
            if selected is None:
                history.capture(index, x)
            else:
                kv = history.restore(index, x, selected)
                if rotary_emb is not None:
                    query_angles = tuple(a.index_select(0, selected) for a in rotary_emb)
                if attention_mask is not None and attention_mask.size(-2) != 1:
                    attention_mask = attention_mask.index_select(-2, selected)
        rows = kv.size(1)
        chunk = self.chunk or rows
        shape = (1, rows, attn.heads, attn.head_dim)
        spans = [(0, rows)]
        key = x.new_empty(shape)
        value = torch.empty_like(key)
        if self.cache is not None:
            a = self.start
            b = a + self.cache.size(2)
            refresh = self.refresh[self.step]
            self.step += 1
            self.stats["refreshes" if refresh else "hits"] += 1
            if not refresh:
                key[:, a:b].copy_(self.cache[0])
                value[:, a:b].copy_(self.cache[1])
                spans = [(0, a), (b, rows)]

        for dest, linear in ((key, attn.to_k), (value, attn.to_v)):
            with _projection(linear):
                for lo, hi in spans:
                    for i in range(lo, hi, chunk):
                        j = min(i + chunk, hi)
                        if (
                            dest is value
                            and self.fast_stats is not None
                            and isinstance(linear, PackedLinear)
                        ):
                            linear.project_into(kv[:, i:j], dest[:, i:j].flatten(2))
                            continue
                        part = linear(kv[:, i:j]).view(1, j - i, attn.heads, attn.head_dim)
                        if dest is key:
                            self.normalize(part, attn.norm_k, rotary_emb, i, j, dest[:, i:j])
                        else:
                            dest[:, i:j].copy_(part)
                        del part
        if self.cache is not None and refresh:
            self.cache[0].copy_(key[:, a:b])
            self.cache[1].copy_(value[:, a:b])

        # Chunk only the query axis for SDPA. Each query still sees every key.
        del kv
        rows = x.size(1)
        result = x.new_empty((1, rows, attn.inner_dim))
        with _projection(attn.to_q):
            for i in range(0, rows, chunk):
                j = min(rows, i + chunk)
                q = attn.to_q(x[:, i:j]).view(1, j - i, attn.heads, attn.head_dim)
                q = self.normalize(q, attn.norm_q, query_angles, i, j)
                mask = attention_mask
                if mask is not None and mask.size(-2) != 1:
                    mask = mask[..., i:j, :]
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask
                )
                result[:, i:j].copy_(y.transpose(1, 2).flatten(2))
                del q, y
        del key, value, dest
        return attn.to_out[1](attn.to_out[0](result))


def reference_span(state):
    """Exclude text, including its vision pads, and all generated rows."""
    start = state.get("text_indices").numel()
    ids = torch.cat(
        [
            state.get(kind + "_indices")[: state.get("num_condition_" + kind + "_rows", 0)]
            for kind in ("video", "audio")
        ]
    ).cpu()
    if not ids.numel() or not torch.equal(ids.sort().values, torch.arange(start, start + len(ids))):
        raise ValueError("Expected contiguous H3 reference rows after the text")
    return start, len(ids)


def refresh_plan(plan, start, count, interval, restart):
    # A changed reference noise level or the refinement boundary forces a miss.
    # Batch the clock readback across the entire request.
    clocks = torch.stack([times[indices[start : start + count]] for times, indices in plan]).cpu()
    last = 0
    refresh = []
    for i, clock in enumerate(clocks):
        write = i in (0, restart) or i - last >= interval or not torch.equal(clocks[last], clock)
        if write:
            last = i
        refresh.append(write)
    return refresh


def configure_attention(blocks, state, opts, device, stats, plan):
    chunk = opts.qkv_chunk
    cache = None
    start = 0
    refresh = []
    info = None
    placement = None
    depth = opts.ref_kv_blocks
    unit = 0
    if depth:
        if depth > len(blocks):
            raise ValueError("ref_kv_blocks exceeds denoiser depth")
        start, count = reference_span(state)
        attn = blocks[0].attn
        dtype = state.get("prompt_embeds").dtype
        unit = 2 * count * attn.inner_dim * dtype.itemsize
    if (opts.joint_kv or opts.adaptive) and device.type == "cuda":
        from .memory import block_bytes, plan_compact, plan_joint, weight_budget

        # The residual is already allocated. The range wrapper may also
        # retain its BF16 input while inner blocks execute.
        headroom = stats.get("features", {}).get("input_bytes", 0)
        planner = plan_joint
        extra = {}
        if opts.compact_weights:
            planner = plan_compact
            if "features" in stats:
                extra["span"] = (stats["features"]["first"], stats["features"]["stop"])
        sizes = [block_bytes(b) for b in blocks]
        budget = weight_budget(opts) - headroom

        def place(room):
            return planner(sizes, room, opts.prefetch, depth, unit, **extra)

        placement = place(budget)
        if opts.adaptive:
            from .adaptive import allocator_margin, chunks, free_bytes

            weight_room = budget
            margin = allocator_margin() if placement.swapped else 0
            if margin and budget - margin >= max(sizes):
                guarded = place(budget - margin)
                if guarded.kv_blocks == placement.kv_blocks:
                    placement = guarded
                    budget -= margin
            rows = state.get("token_tags").numel()
            first = blocks[0]
            hidden = first.norm1.weight.numel()
            chunk, ffn = chunks(
                rows,
                hidden,
                first.attn.inner_dim,
                first.ff.ff.net[2].in_features,
                opts.reserve_mib * MIB,
                budget,
                opts.qkv_chunk,
                streaming=bool(placement.swapped),
            )
            for block in blocks:
                block.ff.chunk = ffn
                block.ff.adaptive = True
            # On a partially resident 14 GiB stack leave room for some hot
            # expanded weights. Protect the KV prefix and both DMA slots.
            if (
                opts.compact_weights
                and opts.prefetch
                and placement.swapped
                and budget >= 8192 * MIB
                and opts.int8_kernel in ("auto", "fused")
                and free_bytes(placement, sizes) < 128 * MIB
            ):
                alt = place(budget - 128 * MIB)
                if (alt.kv_blocks, alt.slots) == (
                    placement.kv_blocks,
                    placement.slots,
                ) and alt.resident >= placement.resident - 1:
                    from dataclasses import replace

                    placement = replace(alt, budget=budget)
            stats["adaptive"] = {
                "rows": rows,
                "qkv_chunk": chunk,
                "ffn_chunk": ffn,
                "allocator_margin_bytes": weight_room - budget,
            }
        depth = placement.kv_blocks
    stats["qkv_chunk"] = chunk
    if opts.ref_kv_blocks:
        size = unit * depth
        if size > (opts.vram_mib - opts.reserve_mib) * MIB:
            raise ValueError("Reference KV exceeds budget. Reduce ref_kv_blocks or reference size.")
        if depth:
            refresh = refresh_plan(plan, start, count, opts.ref_kv_interval, opts.steps - 1)
            cache = torch.empty(
                (depth, 2, 1, count, attn.heads, attn.head_dim), device=device, dtype=dtype
            )
        info = stats["reference_kv"] = {
            "rows": count,
            "bytes": size,
            "requested_blocks": opts.ref_kv_blocks,
            "blocks": depth,
            "refreshes": 0,
            "hits": 0,
            "refresh_steps": [i for i, v in enumerate(refresh) if v],
        }
    fast_stats = None
    if opts.fast_attention:
        stats["attention"] = "dense-fused-norm-rope" if device.type == "cuda" else "dense"
        fast_stats = stats["fast_attention"] = {}
    for i, block in enumerate(blocks):
        if opts.fast_attention or chunk or i < depth or opts.token_recompute:
            slot = cache[i] if i < depth else None
            block.attn.set_processor(
                ChunkedAttention(
                    chunk,
                    opts.fused_rope,
                    start=start,
                    cache=slot,
                    refresh=refresh,
                    stats=info,
                    fast_stats=fast_stats,
                )
            )
    return placement
