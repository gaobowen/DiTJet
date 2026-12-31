"""Request-local H3 RES 20 planning. All sizes include real conditioning rows."""

from .config import MIB


def history_fits(sizes, budget, size, kv, prefetch):
    """Admit a complete history slab even with a streamed suffix.

    For smaller devices protect the overlap buffers and the weight working set.
    Don't introduce streaming into an otherwise fully resident request.
    """
    room = budget - kv
    weights = sum(sizes)
    if weights <= room:
        return weights + size <= room
    return (
        size * 16 <= room
        and room - size >= (1 + int(prefetch)) * max(sizes)
        and room - size >= weights * 3 // 4
    )


def allocator_margin():
    """Avoid filling fixed-size CUDA segments up to the last FFN allocation."""
    import torch

    # Query the active allocator, since the environment can change after
    # CUDA initialization. Older runtimes may omit allocator settings.
    snapshot = getattr(torch.cuda.memory, "_snapshot", None)
    try:
        settings = snapshot().get("allocator_settings", {}) if snapshot else {}
    except RuntimeError:
        settings = {}
    return 0 if settings.get("expandable_segments") else 256 * MIB


def chunks(rows, hidden, inner, ffn_dim, reserve, available, ceiling=0, *, streaming=False):
    """Choose the largest aligned token tiles within a transient memory estimate.

    Attention and FFN execute sequentially. Budget the dense FFN expansion,
    five hidden states and allocator slack before sizing gate/value/SwiGLU.
    Key/value and Q/output tiles share the same reserve at a different time.
    """
    workspace = min(reserve, available // 3)
    # With both swap streams active, keep an extra 128 MiB for the allocator.
    # Long paired prompts otherwise churn through segments at the 14 GiB limit.
    fixed = (384 if streaming else 256) * MIB + 5 * rows * hidden * 2
    ffn = workspace - fixed - 6 * hidden * ffn_dim
    attn = workspace - fixed - 2 * inner * hidden - 4 * rows * inner
    # Smaller devices have more allocation churn from double-buffered swaps.
    maximum = 6144 if available >= 20 * 1024 * MIB else 4096 if available >= 8192 * MIB else 3072

    def tile(cap, room, unit):
        n = min(cap, max(256, room // unit))
        return min(rows, 1 << (n.bit_length() - 1))

    qkv = tile(4096 if maximum == 3072 else 8192, attn, 6 * inner)
    bound = min(maximum, ffn // (6 * ffn_dim))
    cap = next((n for n in (6144, 4096, 3072, 1024, 512) if n <= bound), 256)
    return min(ceiling or qkv, qkv), max(ffn_splits(rows, cap))


def ffn_splits(rows, cap):
    """Keep the same final <1024 rows as the original FFN.

    A100 BF16 GEMMs at 2048 rows can use a different reduction. Use tested
    multiples of 1024 for the full tiles and keep short selective tails
    separate. Prefer two 3072s over 4096 followed by two 1024s.
    """
    parts = []
    while rows:
        n = next((n for n in (6144, 4096, 3072, 1024) if n <= min(cap, rows)), min(cap, rows))
        if n == 4096 and 6144 <= rows < 7168:
            n = 3072
        parts.append(n)
        rows -= n
    return tuple(parts)


def free_bytes(plan, sizes):
    indices = plan.resident_indices
    if indices is None:
        indices = range(plan.resident)
    used = sum(sizes[i] for i in indices) + plan.kv_bytes + plan.slots * plan.slot_bytes
    return plan.budget - used


def expansion_plan(blocks, resident, spare, span, *, first_only=False):
    """Replace packed projections only in permanent slots, W8 and hot blocks first."""
    from .memory import _aligned
    from .quant import PackedLinear

    candidates = []
    for i in sorted(resident):
        cold = span is not None and span[0] <= i < span[-1]
        for m in blocks[i].modules():
            if not isinstance(m, PackedLinear) or m.mode not in ("int4", "int8"):
                continue
            if m.kernel not in ("auto", "fused"):
                continue
            # Fused GEMM on short rows has different rounding. Keep that path
            # available for plain auto projections which can take it.
            if m.kernel == "auto" and m.packed.ndim != 1 and m.scale.element_size() != 2:
                continue
            dense = 2 * m.in_features * m.out_features
            cost = (dense + 255) // 256 * 256 - _aligned(m.packed) - _aligned(m.scale)
            candidates.append(((m.mode != "int8", cold, i, cost), i, m, cost))
    selected = {}
    growth = 0
    for _, i, module, cost in sorted(candidates, key=lambda item: item[0]):
        if cost + growth <= spare:
            selected.setdefault(i, []).append(module)
            growth += cost
            if first_only:
                break
    return selected, growth


def expand_resident(block, layers):
    """Detach all live tensors from the single packed allocation before recycling it."""
    from torch import nn

    from .memory import _tensors

    # Keep the same expansion kernels and BF16 scale rounding as the streaming path.
    weights = [layer.expand_bf16() for layer in layers]
    discard = {id(t) for layer in layers for t in (layer.packed, layer.scale)}
    copies = []
    for mapping, key, t in _tensors(block):
        if id(t) not in discard:
            value = t.clone()
            if isinstance(t, nn.Parameter):
                value = nn.Parameter(value, requires_grad=False)
            copies.append((mapping, key, value))
    # Commit only after every allocation succeeded. Auto can still stream
    # the original tensors if this optional initialization failed.
    for layer, weight in zip(layers, weights, strict=True):
        layer.packed = layer.scale = None
        layer.resident_weight = weight
    for mapping, key, value in copies:
        mapping[key] = value


def pipeline_plan(sizes, ff_sizes, baseline, span=None):
    """Overlap H3 attention with FFN transfers in one partitioned GPU buffer.

    For each FFN capacity, every block with a larger FFN has to be resident.
    The other partition includes norms and all non-FFN weights. Their peaks
    need not occur on the same block. Never reduce the negotiated KV depth.
    """
    from .memory import Plan

    if not baseline.swapped:
        return baseline
    front = [s - f for s, f in zip(sizes, ff_sizes, strict=True)]
    if min(front) <= 0 or min(ff_sizes) <= 0:
        return baseline
    passes = [15 if span and span[0] <= i < span[-1] else 20 for i in range(len(sizes))]
    order = sorted(range(len(sizes)), key=lambda i: (passes[i], sizes[i]), reverse=True)
    room = baseline.budget - baseline.kv_bytes
    best = baseline
    benefit = sum(sizes[i] * passes[i] for i in baseline.resident_indices)
    for ff in set(ff_sizes):
        required = {i for i, size in enumerate(ff_sizes) if size > ff}
        spare = room - ff - sum(sizes[i] for i in required)
        if spare <= 0:
            continue
        for head in set(front):
            keep = required.union(i for i, size in enumerate(front) if size > head)
            left = spare - head - sum(sizes[i] for i in keep - required)
            if left < 0:
                continue
            for i in order:
                if i not in keep and sizes[i] <= left:
                    keep.add(i)
                    left -= sizes[i]
            score = sum(sizes[i] * passes[i] for i in keep)
            if score > benefit or (score == benefit and head + ff < best.slot_bytes):
                benefit = score
                best = Plan(
                    len(keep),
                    len(sizes) - len(keep),
                    1,
                    head + ff,
                    baseline.budget,
                    tuple(sorted(keep)),
                    baseline.kv_blocks,
                    baseline.kv_bytes,
                    ff,
                )
    return best
