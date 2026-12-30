"""Decode H3 video latents with the pinned Sol INT8 weights.

Architecture: https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE
Batch equal-length windows without padding, so SDPA never needs a 3-D mask.
The original H3 encoder and the audio path remain independent.
"""

from collections import defaultdict
from itertools import product

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoRotaryPosEmbed
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .convrot import _projection


def _pieces(n, size, offset):
    return [slice(max(0, i), min(i + size, n)) for i in range(-offset, n, size)]


def window_plan(shape, shifted, device):
    """Each row queries exactly once. Index the global rows after all spatial rows."""
    t, h, w = shape
    pixels = torch.arange(t * h * w).view(shape)
    globals_ = torch.arange(t * h * w, t * h * w + 5 * ((t + 4) // 5)).view(-1, 5)
    buckets = defaultdict(list)

    def add(q, kv):
        buckets[len(q), len(kv)].append((q, kv))

    for i, g in enumerate(globals_):
        add(g, torch.cat((pixels[5 * i : 5 * i + 5].flatten(), g)))

    offsets = (2, 8, 8) if shifted else (0, 0, 0)
    spans = [_pieces(n, size, offset) for n, size, offset in zip(shape, (5, 16, 16), offsets)]
    for time, y, x in product(*spans):
        q = pixels[time, y, x].flatten()
        shared = globals_[time.start // 5 : (time.stop + 4) // 5]
        add(q, torch.cat((q, shared.flatten())))
    batches = []
    for (_, length), entries in buckets.items():
        queries, keys = (torch.stack(indices).to(device) for indices in zip(*entries))
        # Bound the workspace for gathered K/V even for many full windows.
        batch = max(1, 16384 // length)
        batches.extend(zip(queries.split(batch), keys.split(batch)))
    return batches


def window_attention(q, k, v, plan):
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    for rows, cols in plan:
        y = F.scaled_dot_product_attention(
            q[rows].transpose(1, 2), k[cols].transpose(1, 2), v[cols].transpose(1, 2)
        )
        out.index_copy_(0, rows.flatten(), y.transpose(1, 2).flatten(0, 1))
    return out


def _positions(rope, shape, shifted, device):
    offsets = (2, 8, 8) if shifted else (0, 0, 0)
    axes = [
        ((torch.arange(n, device=device) + offset) % size + 0.5) * (2 / size) - 1
        for n, size, offset in zip(shape, (5, 16, 16), offsets)
    ]
    ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).view(1, -1, 3)
    return tuple(a[0].bfloat16() for a in rope(ids))


def _rotate(x, cos, sin):
    n, _, d = cos.shape
    values = x[:n, :, :d]
    a, b = values.chunk(2, -1)
    values.copy_(values * cos + torch.cat((-b, a), dim=-1) * sin)


def unpatch(patches):
    """Every native block emits one frame for its first latent and four thereafter."""
    t, h, w, _ = patches.shape
    stacked = patches.view(t, h, w, 3, 4, 16, 16).permute(3, 0, 4, 1, 5, 2, 6)
    frames = stacked.reshape(1, 3, t * 4, h * 16, w * 16)
    keep = [i for i in range(t * 4) if i % 20 >= 3]
    return frames.index_select(2, torch.tensor(keep, device=frames.device))


class SolBlock(nn.Module):
    def __init__(self, tensors, prefix, kernel, counts):
        super().__init__()
        for attr in ("scale1", "scale2", "norm1.weight", "norm2.weight"):
            self.register_buffer(attr.split(".")[0], tensors.pop(prefix + attr).float())
        for attr, path in (
            ("qkv", "attn.to_qkv"),
            ("out", "attn.to_out"),
            ("up", "ff.w1"),
            ("down", "ff.w2"),
        ):
            projection = _projection(tensors, prefix + path, counts)
            projection.bias = tensors.pop(prefix + path + ".bias").bfloat16()
            projection.kernel = kernel
            setattr(self, attr, projection)

    def forward(self, x, plan, angles):
        norm = F.rms_norm(x.float(), (2048,), self.norm1, eps=1e-5).bfloat16()
        q, k, v = self.qkv(norm).view(-1, 32, 3, 64).unbind(2)
        del norm
        q = F.rms_norm(q.float(), (64,), eps=1e-5).bfloat16()
        k = F.rms_norm(k.float(), (64,), eps=1e-5).bfloat16()
        _rotate(q, *angles)
        _rotate(k, *angles)
        attended = window_attention(q, k, v, plan)
        del q, k, v
        x.addcmul_(self.out(attended.flatten(1)), self.scale1)
        del attended
        for rows in x.split(4096):
            norm = F.rms_norm(rows.float(), (2048,), self.norm2, eps=1e-5).bfloat16()
            gate, up = self.up(norm).chunk(2, -1)
            rows.addcmul_(self.down(F.silu(gate) * up), self.scale2)
        return x


class SolDecoder(nn.Module):
    """Small interface consumed by the Diffusers H3 video decode block."""

    def __init__(self, path, config, kernel, stats):
        super().__init__()
        self.config = config
        self.rope = MiniMaxH3VideoRotaryPosEmbed(48, theta=100.0)
        with safe_open(path, framework="pt", device="cpu") as f:
            tensors = {
                k: f.get_tensor(k)
                for k in f.keys()  # noqa: SIM118 - safe_open is not iterable
                if k.startswith(("decoder.", "post_quant_conv."))
            }
        counts = stats["int8_calls"] = {}
        self.layers = nn.ModuleList(
            SolBlock(tensors, f"decoder.blocks.{i}.", kernel, counts) for i in range(24)
        )
        self.register_buffer("registers", tensors.pop("decoder.register_tokens").float())
        for name, prefix in (
            ("post", "post_quant_conv"),
            ("embed", "decoder.x_embedder"),
            ("norm", "decoder.norm_out"),
            ("project", "decoder.proj_out"),
        ):
            for key in ("weight", "bias"):
                self.register_buffer(name + "_" + key, tensors.pop(prefix + "." + key).float())
        if tensors:
            raise ValueError("Unknown Sol decoder tensors")

    @torch.inference_mode()
    def decode(self, latents, *, return_dict=False):
        if return_dict or latents.ndim != 5 or latents.shape[:2] != (1, 24):
            raise ValueError("Sol requires one batch of 24-channel H3 latents and tuple output")
        shape = latents.shape[2:]
        device = latents.device
        pixel_ids = latents[0].movedim(0, -1).reshape(-1, 24).float()
        raw = F.linear(pixel_ids, self.post_weight.flatten(1), self.post_bias)
        x = F.linear(raw, self.embed_weight, self.embed_bias)
        registers = F.pad(self.registers[0], (0, 0, 0, 1)).repeat((shape[0] + 4) // 5, 1)
        tokens = torch.cat((x, registers))
        plans = [
            (window_plan(shape, odd, device), _positions(self.rope, shape, odd, device))
            for odd in (False, True)
        ]
        for i, layer in enumerate(self.layers):
            tokens = layer(tokens, *plans[i % 2])
        pixels = F.layer_norm(tokens[: len(x)], (2048,), self.norm_weight, self.norm_bias, 1e-5)
        patches = F.linear(pixels, self.project_weight, self.project_bias)
        return (unpatch(patches.view(*shape, -1)),)
