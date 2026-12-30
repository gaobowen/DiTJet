"""Optional Triton W8A16, W4A16 and rotary kernels. Imported only for CUDA BF16 inference."""

import torch
import triton
import triton.language as tl

from .quant import INT4_GROUP


@triton.jit
def _unpack_pairs(pair):
    v = pair.to(tl.int8, bitcast=True)
    lo = (v << 4).to(tl.int8) >> 4
    hi = v >> 4
    return tl.join(lo, hi)


@triton.jit
def _expand4(
    W, S, Y, LUT, K: tl.constexpr, PAD: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr
):
    # One vector load per pair and one scale per group. H3 matrices need no tail masks.
    row = tl.program_id(0)
    begin = tl.program_id(1) * BLOCK
    col = begin + tl.arange(0, BLOCK // 2) * 2
    pair = tl.load(W + row * (PAD // 2) + col // 2, mask=col < K, other=0)
    delta = tl.reshape(_unpack_pairs(pair), (BLOCK // GROUP, GROUP))
    g = begin // GROUP + tl.arange(0, BLOCK // GROUP)
    scale = tl.load(S + row * (PAD // GROUP) + g, mask=g < PAD // GROUP, other=0.0)
    if LUT is not None:
        scale = tl.load(LUT + scale.to(tl.int32) + 32768)
    w = tl.reshape(delta.to(tl.float32) * scale[:, None], (BLOCK,))
    out = begin + tl.arange(0, BLOCK)
    tl.store(Y + row * K + out, w, mask=out < K)


def expand4(packed, scale, k):
    """Unpack nibbles and apply the FP32 group scale with one BF16 rounding."""
    n, p = packed.shape
    if 2 * p != triton.cdiv(k, INT4_GROUP) * INT4_GROUP or scale.shape != (n, 2 * p // INT4_GROUP):
        raise ValueError("Invalid INT4 tensor shapes")
    out = torch.empty((n, k), device=packed.device, dtype=torch.bfloat16)
    lut = None
    if scale.dtype == torch.int16:
        from .transport import scale_table

        lut = scale_table(packed.device)
    _expand4[(n, triton.cdiv(k, 1024))](packed, scale, out, lut, k, p * 2, INT4_GROUP, 1024)
    return out


@triton.jit
def _expand(W, S, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    # One row segment per program. Match the eager BF16 rounding of scales.
    segments: tl.constexpr = tl.cdiv(K, BLOCK)
    pid = tl.program_id(0)
    row = pid // segments
    columns = (pid % segments) * BLOCK + tl.arange(0, BLOCK)
    indices = row * K + columns
    s = tl.load(S + row).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + indices, mask=columns < K, other=0).to(tl.float32)
    tl.store(Y + indices, w * s, mask=columns < K)


def expand(packed, scale):
    n, k = packed.shape
    out = torch.empty((n, k), device=packed.device, dtype=torch.bfloat16)
    block = 1024
    _expand[(n * triton.cdiv(k, block),)](packed, scale, out, k, block, num_warps=4)
    return out


@triton.jit
def _packed_gemm(
    X,
    W,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    FOUR: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # Reuse compressed weight tiles across a small group of neighbouring M tiles.
    pid = tl.program_id(0)
    count_n: tl.constexpr = (N + BN - 1) // BN
    first = pid // (GROUP_M * count_n) * GROUP_M
    group = tl.minimum(tl.cdiv(M, BM) - first, GROUP_M)
    tile = pid % (GROUP_M * count_n)
    rows = (first + tile % group) * BM + tl.arange(0, BM)
    cols = (tile // group) * BN + tl.arange(0, BN)
    if not FOUR:
        scale = tl.load(S + cols, mask=cols < N, other=0.0).to(tl.bfloat16).to(tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Several CTAs share K only for narrow GEMMs with low tile occupancy.
    # Use disjoint FP32 partials rather than racing atomic additions.
    part = tl.program_id(1)
    span: tl.constexpr = (K + BK - 1) // BK // SPLIT
    for offset in range(span):
        step = part * span + offset
        k = step * BK + tl.arange(0, BK)
        x = tl.load(
            X + rows[:, None] * K + k[None, :], mask=(rows[:, None] < M) & (k[None, :] < K), other=0
        )
        if FOUR:
            # A BK tile corresponds to one padded INT4 group per output channel.
            groups: tl.constexpr = (K + BK - 1) // BK
            byte = step * (BK // 2) + tl.arange(0, BK // 2)
            pair = tl.load(
                W + cols[:, None] * (groups * (BK // 2)) + byte[None, :],
                mask=cols[:, None] < N,
                other=0,
            )
            q = tl.reshape(_unpack_pairs(pair), (BN, BK))
            s = tl.load(S + cols * groups + step, mask=cols < N, other=0.0)
            w = (q.to(tl.float32) * s[:, None]).to(tl.bfloat16)
        else:
            q = tl.load(
                W + cols[:, None] * K + k[None, :],
                mask=(cols[:, None] < N) & (k[None, :] < K),
                other=0,
            )
            w = (q.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Y + (part * M + rows[:, None]) * N + cols[None, :],
        acc,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _reduce_partials(P, Y, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for part in tl.static_range(SPLIT):
        acc += tl.load(P + part * MN + cols, mask=cols < MN, other=0.0)
    tl.store(Y + cols, acc, mask=cols < MN)


def _gemm_tiles(m, n, k, four):
    if m > 64:
        # The explicit low-workspace path. Auto prefers one expansion here.
        bm, bn = (128, 64) if four and m <= 1024 else (64, 128)
        return bm, bn, 1, 4, 3
    bm = max(16, triton.next_power_of_2(m))
    # Parallelize over K for small M on wide H3 projections. Bound the
    # temporary reduction to 8 MiB and keep an unsplit tail-safe path.
    if n <= 8192 and k >= 4096 and k % (4 * INT4_GROUP) == 0:
        if four and m > 32:
            return bm, 64, 4, 2, 4
        return bm, (64 if m <= 32 else 128), 4, 4, 3
    return bm, 64, 1, 4, 3


def linear(x, packed, scale):
    """W8A16 or groupwise W4A16, with no dense weight allocation."""
    n, width = packed.shape
    k = x.shape[-1]
    four = packed.dtype == torch.uint8
    groups = triton.cdiv(k, INT4_GROUP) if four else 1
    if width != (groups * INT4_GROUP // 2 if four else k) or scale.shape != (n, groups):
        raise ValueError("Invalid packed GEMM shapes")
    m = x.numel() // k
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    if not m or not n:
        return out
    bm, bn, split, warps, stages = _gemm_tiles(m, n, k, four)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), split)
    dest = out if split == 1 else torch.empty((split, m, n), device=x.device, dtype=torch.float32)
    _packed_gemm[grid](
        x.contiguous(),
        packed.contiguous(),
        scale.contiguous(),
        dest,
        m,
        n,
        k,
        four,
        bm,
        bn,
        INT4_GROUP,
        4,
        split,
        num_warps=warps,
        num_stages=stages,
    )
    if split != 1:
        _reduce_partials[(triton.cdiv(m * n, 1024),)](dest, out, m * n, split, 1024)
    return out


@triton.jit
def _rope_pair(Q, K, C, S, OQ, OK, N, D: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    # One CTA handles a contiguous group of channels in one token. Load both
    # halves explicitly to allow non-power-of-two rotary widths.
    row = tl.program_id(0)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = lane % D
    valid = lane < N
    rotated = col < R
    opposite = tl.where(col < R // 2, R // 2, -(R // 2))
    index = row * N + lane
    other = index + tl.where(rotated, opposite, 0)
    angle = row * R + col
    c = tl.load(C + angle, mask=rotated, other=1.0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(S + angle, mask=rotated, other=0.0).to(tl.bfloat16).to(tl.float32)
    s = tl.where(col < R // 2, -s, s)
    q = tl.load(Q + index, mask=valid, other=0.0).to(tl.float32)
    q2 = tl.load(Q + other, mask=valid, other=0.0).to(tl.float32)
    # Preserve the two intermediate BF16 roundings of the eager calculation.
    qr = (q * c).to(tl.bfloat16).to(tl.float32) + (q2 * s).to(tl.bfloat16).to(tl.float32)
    tl.store(OQ + index, tl.where(rotated, qr, q), mask=valid)
    if OK is not None:
        k = tl.load(K + index, mask=valid, other=0.0).to(tl.float32)
        k2 = tl.load(K + other, mask=valid, other=0.0).to(tl.float32)
        kr = (k * c).to(tl.bfloat16).to(tl.float32) + (k2 * s).to(tl.bfloat16).to(tl.float32)
        tl.store(OK + index, tl.where(rotated, kr, k), mask=valid)


def rope_pair(q, k, cos, sin):
    single = k is None
    if single:
        k = q
    if q.ndim != 4 or q.shape != k.shape or q.shape[0] != 1 or not q.is_cuda:
        raise ValueError("Expected a single CUDA H3 Q/K pair")
    _, rows, heads, d = q.shape
    r = cos.shape[-1]
    if (
        not 0 < r <= d
        or r % 2
        or cos.shape != (rows, r)
        or cos.shape != sin.shape
        or any(v.device != q.device for v in (cos, sin, k))
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
    ):
        raise ValueError("Expected aligned BF16 Q/K and rotary angles")
    oq = torch.empty_like(q, memory_format=torch.contiguous_format)
    ok = None if single else torch.empty_like(oq)
    width = heads * d
    _rope_pair[(rows, triton.cdiv(width, 512))](
        q.contiguous(),
        k.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        oq,
        ok,
        width,
        d,
        r,
        512,
        num_warps=4,
        # FP contraction can bypass one BF16 product rounding on Ampere.
        enable_fp_fusion=False,
    )
    return oq, ok


@triton.jit
def _swiglu(X, Y, N, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = i + i // D * D
    v = tl.load(X + src, mask=i < N, other=0.0).to(tl.float32)
    g = tl.load(X + src + D, mask=i < N, other=0.0).to(tl.float32)
    # Preserve the BF16 activation boundary of the two eager operations.
    silu = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, v * silu, mask=i < N)


def swiglu(x):
    """One pass over H3's packed [value, gate] projection."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] % 2:
        raise ValueError("Expected CUDA BF16 SwiGLU pairs")
    d = x.shape[-1] // 2
    y = x.new_empty((*x.shape[:-1], d))
    if y.numel():
        _swiglu[(triton.cdiv(y.numel(), 1024),)](x.contiguous(), y, y.numel(), d, 1024)
    return y


@triton.jit
def _norm_rope(
    X,
    W,
    C,
    S,
    Y,
    EPS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A program normalizes BLOCK heads in one token and reuses its rotary rows.
    row = tl.program_id(0)
    heads = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, D)
    base = (row * H + heads)[:, None] * D
    ix = base + col[None, :]
    valid = heads[:, None] < H
    x = tl.load(X + ix, mask=valid, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    weight = tl.load(W + col).to(tl.float32)
    norm = (x * inv[:, None] * weight[None, :]).to(tl.bfloat16)
    # Pair within the rotary prefix only. The final D-R columns are normalized too.
    rot = col < R
    half = col < R // 2
    partner = col + tl.where(rot, tl.where(half, R // 2, -(R // 2)), 0)
    other = tl.gather(norm, tl.broadcast_to(partner[None, :], (BLOCK, D)), axis=1)
    c = tl.load(C + row * R + col, mask=rot, other=1.0).to(tl.bfloat16)
    s = tl.load(S + row * R + col, mask=rot, other=0.0).to(tl.bfloat16)
    sin = tl.where(half, -s.to(tl.float32), s.to(tl.float32))
    a = (norm.to(tl.float32) * c[None, :].to(tl.float32)).to(tl.bfloat16)
    b = (other.to(tl.float32) * sin[None, :]).to(tl.bfloat16)
    tl.store(Y + ix, a.to(tl.float32) + b.to(tl.float32), mask=valid)


def norm_rope(x, norm, cos, sin, out=None):
    """Write RMS-normalized rotated Q or K directly into a packed BF16 buffer."""
    batch, rows, heads, d = x.shape
    r = cos.shape[-1]
    if (
        batch != 1
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or d <= 0
        or (d & (d - 1)) != 0
        or d > 256
        or not 0 < r <= d
        or r % 2
        or cos.shape != (rows, r)
        or sin.shape != cos.shape
        or norm.weight.shape != (d,)
        or any(t.device != x.device for t in (norm.weight, cos, sin))
    ):
        raise ValueError("Expected single-sequence H3 BF16 heads and matching rotary angles")
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if (
        out.shape != x.shape
        or out.device != x.device
        or out.dtype != x.dtype
        or not out.is_contiguous()
    ):
        raise ValueError("Expected a contiguous Q/K output")
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    _norm_rope[(rows, triton.cdiv(heads, 8))](
        x.contiguous(),
        norm.weight.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        out,
        eps,
        heads,
        d,
        r,
        8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _history(X, Q, PEAK, N, PACK: tl.constexpr, GROUP: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    idx = row[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    valid = row < N
    if PACK:
        x = tl.load(X + idx, mask=valid[:, None], other=0.0).to(tl.float32)
        peak = tl.max(tl.abs(x), axis=1)
        scale = 127.0 / tl.maximum(peak, 1.0e-30)
        value = x * scale[:, None]
        q = tl.where(value >= 0, value + 0.5, value - 0.5).to(tl.int8)
        tl.store(Q + idx, q, mask=valid[:, None])
        tl.store(PEAK + row, peak, mask=valid)
    else:
        peak = tl.load(PEAK + row, mask=valid, other=0.0).to(tl.float32)
        q = tl.load(Q + idx, mask=valid[:, None], other=0).to(tl.float32)
        tl.store(X + idx, q * (peak / 127.0)[:, None], mask=valid[:, None])


def pack_history(groups, codes, peaks):
    _history[(triton.cdiv(len(peaks), 8),)](
        groups, codes, peaks, len(peaks), True, groups.shape[1], 8
    )


def unpack_history(codes, peaks, groups):
    _history[(triton.cdiv(len(peaks), 8),)](
        groups, codes, peaks, len(peaks), False, groups.shape[1], 8
    )


@triton.jit
def _expand_escaped(W, S, Y, NTAIL, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    # The final byte may straddle the index table. Its upper bits are masked.
    byte = (idx // 8) * 7 + ((idx % 8) * 7 // 8)
    bits = tl.load(W + byte).to(tl.int32) | (tl.load(W + byte + 1).to(tl.int32) << 8)
    code = (bits >> ((idx % 8) * 7 % 8)) & 127
    escaped = code == 127
    rank = tl.cumsum(escaped.to(tl.int32), axis=0)
    table: tl.constexpr = N // 8 * 7
    start = tl.load((W + table).to(tl.pointer_type(tl.int32)) + pid)
    tail: tl.constexpr = table + N // BLOCK * 4
    pos = start + rank - 1
    # Never trust an out-of-range index in a file-backed cache.
    extra = tl.load(W + tail + pos, mask=escaped & (pos >= 0) & (pos < NTAIL), other=0)
    q = tl.where(escaped, extra.to(tl.int8, bitcast=True).to(tl.int32), code - 63)
    scale = tl.load(S + idx // K).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, q.to(tl.float32) * scale)


def expand_escaped(packed, scale, k):
    from .transport import TILE

    n = len(scale) * k
    tail = packed.numel() - (n // 8 * 7 + n // TILE * 4)
    if tail < 0 or n % TILE or packed.dtype != torch.uint8:
        raise ValueError("Invalid compact W8 weight")
    out = torch.empty((len(scale), k), device=packed.device, dtype=torch.bfloat16)
    _expand_escaped[(n // TILE,)](packed, scale, out, tail, k, n, TILE)
    return out
