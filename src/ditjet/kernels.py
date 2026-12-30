"""Optional Triton W8A16, W4A16 and rotary kernels. Imported only for CUDA BF16 inference."""

import torch
import triton
import triton.language as tl

from .quant import INT4_GROUP


@triton.jit
def _expand4(W, S, Y, K: tl.constexpr, PAD: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row * PAD + cols
    valid = cols < K
    pair = tl.load(W + idx // 2, mask=valid, other=0).to(tl.int32)
    nibble = (pair >> ((cols & 1) * 4)) & 15
    delta = ((nibble ^ 8) - 8).to(tl.float32)
    scale = tl.load(S + idx // GROUP, mask=valid, other=0.0)
    tl.store(Y + row * K + cols, delta * scale, mask=valid)


def expand4(packed, scale, k):
    """Unpack nibbles and apply the FP32 group scale with one BF16 rounding."""
    n, p = packed.shape
    if 2 * p != triton.cdiv(k, INT4_GROUP) * INT4_GROUP or scale.shape != (n, 2 * p // INT4_GROUP):
        raise ValueError("Invalid INT4 tensor shapes")
    out = torch.empty((n, k), device=packed.device, dtype=torch.bfloat16)
    _expand4[(n, triton.cdiv(k, 1024))](packed, scale, out, k, p * 2, INT4_GROUP, 1024)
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
def _w8a16(
    X,
    W,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    scale = tl.load(S + cols, mask=cols < N, other=0).to(tl.bfloat16).to(tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + tl.arange(0, BK)
        x = tl.load(
            X + rows[:, None] * K + k[None, :], mask=(rows[:, None] < M) & (k[None, :] < K), other=0
        )
        q = tl.load(
            W + cols[:, None] * K + k[None, :], mask=(cols[:, None] < N) & (k[None, :] < K), other=0
        )
        w = (q.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Y + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & (cols[None, :] < N)
    )


def linear(x, packed, scale):
    """Dequantize within the GEMM, without a dense weight allocation."""
    n, k = packed.shape
    m = x.numel() // k
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    bm = 32 if m <= 32 else 64
    bn = 128
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _w8a16[grid](x.contiguous(), packed, scale, out, m, n, k, bm, bn, 64, num_warps=4, num_stages=3)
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
