"""Optional Triton W8A16 kernels. Imported only for CUDA BF16 inference."""

import torch
import triton
import triton.language as tl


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
