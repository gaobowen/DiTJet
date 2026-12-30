"""Compact H3 projection storage, preserving every expanded BF16 weight."""

from functools import lru_cache

import torch

TILE = 512
# Each of the four odd multipliers crosses 128 BF16 boundaries on [1, 2).
BINS = 513


def pack_codes(q):
    """Pack eight signed W8 entries in seven bytes plus a sparse escape stream."""
    if q.dtype != torch.int8 or q.numel() % TILE:
        return q
    # Bound temporary storage during cold conversion of large FFN projections.
    parts, tails, counts = [], [], []
    shift = torch.arange(7, device=q.device, dtype=torch.uint8)
    for chunk in q.flatten().split(2**23):
        escape = (chunk < -63) | (chunk > 63)
        counts.append(escape.view(-1, TILE).sum(1, dtype=torch.int32))
        tails.append(chunk[escape].view(torch.uint8))
        codes = torch.where(escape, 127, chunk + 63).view(torch.uint8).view(-1, 8)
        parts.append(((codes[:, :-1] >> shift) | (codes[:, 1:] << (7 - shift))).flatten())
    n = torch.cat(counts)
    starts = torch.cumsum(n, 0, dtype=torch.int32) - n
    data = torch.cat([*parts, starts.view(torch.uint8), *tails])
    return data if data.numel() < q.numel() else q


def unpack_codes(data, shape):
    """Torch reference decoder. The fused CUDA path reads one tile independently."""
    n = shape[0] * shape[1]
    end = n * 7 // 8
    out = torch.empty(n, dtype=torch.int8, device=data.device)
    start = end + 4 * (n // TILE)
    # Avoid allocating several full-size integer index tensors for an H3
    # projection when Triton is unavailable.
    for i in range(0, n, 2**20):
        stop = min(n, i + 2**20)
        offset = torch.arange(i, stop, device=data.device) * 7
        pos = offset >> 3
        pair = data[pos].int() | (data[pos + 1].int() << 8)
        codes = ((pair >> (offset.int() & 7)) & 127).to(torch.int8)
        mask = codes == 127
        length = int(mask.sum())
        values = codes - 63
        values[mask] = data[start : start + length].view(torch.int8)
        out[i:stop] = values
        start += length
    if start != data.numel():
        raise ValueError("Incorrect number of escaped W8 codes")
    return out.view(shape)


@lru_cache(maxsize=1)
def _boundaries():
    # Find the first FP32 value for each change of the *rounded product*.
    # Searching integer bit patterns also handles ties and FP32 double rounding.
    odd = torch.tensor([1, 3, 5, 7], dtype=torch.float32, device="cpu")
    base = odd.bfloat16().view(torch.int16)
    target = base[:, None] + torch.arange(1, 129, device="cpu")
    lo = torch.full_like(target, 0x3F800000, dtype=torch.int32)
    hi = torch.full_like(lo, 0x40000000)
    for _ in range(23):
        mid = (lo + hi) // 2
        product = (mid.view(torch.float32) * odd[:, None]).bfloat16().view(torch.int16)
        lo, hi = torch.where(product < target, mid, lo), torch.where(product < target, hi, mid)
    return hi.flatten().unique(sorted=True)


@lru_cache(maxsize=4)
def scale_table(device):
    # A code selects a representative inside the same rounding interval.
    edges = _boundaries()
    starts = torch.cat((edges.new_tensor([0x3F800000]), edges))
    ids = torch.arange(-32768, 32768, dtype=torch.int32, device="cpu")
    bits = starts[(ids % BINS).clamp_max(len(edges))] + ((ids // BINS) << 23)
    return bits.view(torch.float32).to(device)


def pack_scales(scale):
    """Store the exponent and joint BF16 rounding bin for |q| = 1..7."""
    if scale.dtype != torch.float32:
        return scale
    bits = scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) - 127
    if not ((exponent >= -60) & (exponent <= 60)).all():
        return scale
    significand = (bits & 0x7FFFFF) | 0x3F800000
    bucket = torch.searchsorted(
        _boundaries().to(scale.device), significand, right=True, out_int32=True
    )
    # Even multipliers are power-of-two shifts of an odd multiplier.
    return (exponent * BINS + bucket).short()


def compact_block(block, device):
    from .quant import PackedLinear

    for layer in block.modules():
        if isinstance(layer, PackedLinear):
            if layer.mode == "int8":
                layer.packed = pack_codes(layer.packed.to(device)).cpu()
            elif layer.mode == "int4":
                layer.scale = pack_scales(layer.scale.to(device)).cpu()
