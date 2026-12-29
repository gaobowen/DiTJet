"""Row-scaled inference-only linear layers. No custom CUDA extension required."""

import torch
from torch import nn
from torch.nn import functional as F


def pack6(q):
    # Four signed 6-bit values in three adjacent bytes.
    a, b, c, d = (q.to(torch.uint8) & 63).unflatten(1, (-1, 4)).unbind(-1)
    return torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1).flatten(1)


def unpack6(packed):
    a, b, c = packed.unflatten(1, (-1, 3)).unbind(-1)
    q = torch.stack((a, (a >> 6) | (b << 2), (b >> 4) | (c << 4), c >> 2), -1)
    return ((q.flatten(1) << 2).to(torch.int8) >> 2).contiguous()


def _compress(w, mode):
    limit = {"int8": 127, "fp8": 448, "w6a8": 31}[mode]
    scale = w.abs().amax(1, keepdim=True).float().clamp_min(1e-12) / limit
    q = (w.float() / scale).clamp_(-limit, limit)
    if mode == "fp8":
        return q.to(torch.float8_e4m3fn), scale
    q = q.round_().to(torch.int8)
    return (pack6(q) if mode == "w6a8" else q), scale


class PackedLinear(nn.Module):
    def __init__(self, layer, mode, device):
        super().__init__()
        self.mode = mode
        self.in_features, self.out_features = layer.in_features, layer.out_features
        if mode == "w6a8" and self.in_features % 4:
            raise ValueError("W6 requires input width divisible by four")
        # Bound conversion workspace even for H3's large SwiGLU projections.
        parts = [_compress(chunk.to(device), mode) for chunk in layer.weight.detach().split(512)]
        weights, scales = zip(*parts)
        self.register_buffer("packed", torch.cat(weights).cpu())
        self.register_buffer("scale", torch.cat(scales).cpu())
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().cpu())

    def forward(self, x):
        if self.mode == "w6a8":
            flat = x.reshape(-1, self.in_features)
            a_scale = flat.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 127
            a = (flat.float() / a_scale).round_().clamp_(-127, 127).to(torch.int8)
            w = unpack6(self.packed)
            if x.is_cuda and self.in_features % 16 == 0 and self.out_features % 16 == 0:
                padded = F.pad(a, (0, 0, 0, max(32 - a.size(0), (-a.size(0)) % 16)))
                accum = torch._int_mm(padded, w.t())[: a.size(0)].float()
            else:
                accum = F.linear(a.float(), w.float())
            y = (accum * a_scale * self.scale.t()).to(x.dtype).view(*x.shape[:-1], -1)
        else:
            # Ampere has no native FP8 matmul. Decompress one projection at a time.
            weight = self.packed.to(x.dtype)
            weight.mul_(self.scale.to(x.dtype))
            y = F.linear(x, weight)
        return y if self.bias is None else y + self.bias.to(x.dtype)


def quantize(block, mode, device):
    if mode == "bf16":
        return
    for name, child in list(block.named_children()):
        if name == "adaln_proj":
            continue
        if isinstance(child, nn.Linear):
            setattr(block, name, PackedLinear(child, mode, device))
        else:
            quantize(child, mode, device)
