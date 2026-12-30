"""INT8 data adapters for the two pinned short-sequence Ref2VA exports.

Both exports store a curve instead of the time MLP and rotated INT8 projections.
OmniRef also stores a base projection plus 31 differences for each PDD head.
No checkpoint-supplied code, graph executor or third-party nodes are used.
"""

import json
from functools import lru_cache

import torch
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .quant import PackedLinear
from .sampling import pdd_grid

# The pinned short-clip template falls back to dense attention below this length.
SPARSE_THRESHOLD = 12_288


@lru_cache(maxsize=3)
def rotation(group):
    if group not in (16, 64, 256):
        raise ValueError("Unsupported ConvRot group size")
    h = (torch.ones(4, 4) - 2 * torch.eye(4).flip(1)) / 2
    matrix = h
    while matrix.shape[0] < group:
        matrix = torch.kron(matrix, h)
    return matrix.bfloat16()


class RotatedLinear(PackedLinear):
    def __init__(self, packed, scale, group, counters):
        n, k = packed.shape
        if group not in (16, 64, 256) or k % group or scale.shape != (n, 1):
            raise ValueError("Invalid ConvRot weight shape")
        linear = nn.Linear(k, n, bias=False, device="meta")
        super().__init__(linear, "int8", "cpu", cached=(packed, scale), counters=counters)
        self.register_buffer("basis", rotation(group))

    def forward(self, x):
        flat = x.reshape(-1, self.basis.size(0))
        return super().forward((flat @ self.basis).reshape_as(x))


class GateFirst(nn.Module):
    """The packaged SwiGLU projects gate before value."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def forward(self, x):
        gate, value = self.projection(x).chunk(2, dim=-1)
        return F.silu(gate) * value


class TimeCurve(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = nn.Parameter(table, requires_grad=False)

    def forward(self, timesteps):
        end = self.table.size(0) - 1
        u = timesteps.float().clamp(0, 1) * end
        left = u.long().clamp(max=end - 1)
        return torch.lerp(self.table[left], self.table[left + 1], (u - left)[:, None])


class Modulation(nn.Module):
    """The curve already includes the SiLU applied before the original AdaLN."""

    def __init__(self, weights, prefix):
        super().__init__()
        for name in ("weight", "bias"):
            tensor = weights.pop(f"{prefix}.linear.{name}").float()
            self.register_parameter(name, nn.Parameter(tensor, requires_grad=False))

    def project(self, t):
        return F.linear(t, self.weight, self.bias).bfloat16()

    def forward(self, t):
        return self.project(t).view(-1, self.weight.shape[0] // 3).chunk(6, dim=-1)


class OutputNorm(Modulation):
    def __init__(self, weights, norm):
        super().__init__(weights, "final_layer.adaln_proj")
        self.norm = norm

    def forward(self, hidden_states, temb, timestep_indices):
        shift, scale = self.project(temb)[timestep_indices].chunk(2, dim=-1)
        return self.norm(hidden_states) * (1 + scale) + shift


def fuse_heads(tensor, grid):
    """Integrate each group of four stored PDD heads on its own modality's grid."""
    if len(grid) != 33 or tensor.shape[0] % 32 or not torch.all(grid[:-1] > grid[1:]):
        raise ValueError("Expected 32 PDD heads and a descending 33-node grid")
    heads = tensor.float().reshape(32, -1)
    # Rows 1..31 store deltas against head zero. The contribution of head
    # zero is common to the entire interval, since the coefficients sum to 1.
    lengths = (grid[:-1] - grid[1:]).reshape(8, 4)
    coeff = (lengths / lengths.sum(1, keepdim=True)).float()
    coeff[0, 0] = 0
    change = (heads.reshape(8, 4, -1) * coeff[:, :, None]).sum(1)
    return (change + heads[0]).reshape(8, tensor.shape[0] // 32, *tensor.shape[1:])


class PDDProjection(nn.Module):
    def __init__(self, weights, prefix, grid):
        super().__init__()
        self.register_buffer("weight", fuse_heads(weights.pop(prefix + ".weight"), grid))
        self.register_buffer("bias", fuse_heads(weights.pop(prefix + ".bias"), grid))
        self.step = 0

    def forward(self, x):
        i = self.step
        self.step += 1
        return F.linear(x, self.weight[i], self.bias[i])


def _assign(module, weights, prefix):
    params = {}
    for name, expected in module.state_dict().items():
        value = weights.pop(f"{prefix}.{name}")
        if value.shape != expected.shape:
            raise ValueError(f"Wrong shape for {prefix}.{name}")
        params[name] = value
    module.load_state_dict(params, strict=True, assign=True)


def _projection(weights, prefix, counters):
    meta = json.loads(bytes(weights.pop(prefix + ".comfy_quant").tolist()))
    if meta.get("format") != "int8_tensorwise" or meta.get("convrot") is not True:
        raise ValueError(f"Unexpected quantization metadata for {prefix}")
    packed = weights.pop(prefix + ".weight")
    scale = weights.pop(prefix + ".weight_scale")
    if packed.dtype != torch.int8 or scale.dtype != torch.float32:
        raise ValueError(f"Unexpected packed dtypes for {prefix}")
    return RotatedLinear(packed, scale, meta["convrot_groupsize"], counters)


def _block(block, weights, key, counters, *, refiner, omni):
    def linear(name):
        prefix = key + "." + name
        if refiner and not omni:
            weight = weights.pop(prefix + ".weight")
            if weight.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 for {prefix}")
            out_dim, in_dim = weight.shape
            layer = nn.Linear(in_dim, out_dim, bias=False, device="meta")
            layer.weight = nn.Parameter(weight, requires_grad=False)
            return layer
        return _projection(weights, prefix, counters)

    attn = block.attn
    for mod, name in (
        (block.norm1, "norm1"),
        (block.norm2, "norm2"),
        (attn.norm_q, "attn.q_norm"),
        (attn.norm_k, "attn.k_norm"),
    ):
        _assign(mod, weights, key + "." + name)
    del attn.to_q, attn.to_k, attn.to_v
    attn.fused_projections = True
    attn.to_qkv = linear("attn.qkv_proj")
    attn.to_out[0] = linear("attn.out_proj")
    block.ff.net[0] = GateFirst(linear("mlp.fc1"))
    block.ff.net[2] = linear("mlp.fc2")
    if not refiner and omni:
        # Validate the unused sparse branch too. The dense template path
        # neither evaluates nor transfers its compression gate.
        linear("attn.to_gate_compress")
    if not refiner:
        block.adaln_proj = Modulation(weights, key + ".adaln_proj")


def load_convrot(root, path, state, report, *, omni, kernel="auto"):
    tokens = state.get("row_timestep_plan")[0][1].numel()
    if omni and tokens >= SPARSE_THRESHOLD:
        raise ValueError(
            "OmniRef requires fewer than 12288 packed tokens. Reduce dimensions or reference size."
        )
    counters = {}
    info = report["omniref" if omni else "h3_r2v"] = {
        "packed_tokens": tokens,
        "attention": "dense SDPA",
        "int8_calls": counters,
    }
    if omni:
        info.update(sparse_threshold=SPARSE_THRESHOLD, pdd_heads=32, heads_per_step=4)
    config = json.loads((root / "transformer_ref/config.json").read_text())
    with init_empty_weights(include_buffers=False):
        model = MiniMaxH3Transformer3DModel.from_config(config)
    data = load_file(path, device="cpu", backend="mmap")
    for module, prefix in (
        (model.proj_in, "video_patch_proj"),
        (model.audio_proj_in, "audio_patch_proj"),
        (model.context_embedder, "condition_proj"),
        (model.token_refiner.final_norm, "token_refiner.final_norm"),
        (model.norm_out.norm, "final_layer.norm"),
    ):
        _assign(module, data, prefix)
    model.rope.inv_freq = data.pop("rope.inv_freq")
    model.time_proj = nn.Identity()
    model.time_embedder = TimeCurve(data.pop("adaln_t_table"))
    model.norm_out = OutputNorm(data, model.norm_out.norm)
    for i, block in enumerate(model.token_refiner.refiner_blocks):
        _block(block, data, f"token_refiner.blocks.{i}", counters, refiner=True, omni=omni)
    for i, block in enumerate(model.transformer_blocks):
        _block(block, data, f"blocks.{i}", counters, refiner=False, omni=omni)
    for kind, shift, attr in (("video", 12, "proj_out"), ("audio", 3, "audio_proj_out")):
        if not omni:
            _assign(getattr(model, attr), data, f"final_layer.{kind}_out")
            continue
        grid = pdd_grid(shift)
        setattr(model, attr, PDDProjection(data, f"final_layer.{kind}_out", grid))
        latent = state.get("latents" if kind == "video" else "audio_latents")
        # Reference rows stay fixed when scaling the initial target noise.
        latent[state.get(f"num_condition_{kind}_rows") :].mul_(grid[0].item())
    if data or any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError(f"Incomplete ConvRot mapping, unused keys: {list(data)[:5]}")
    for module in model.modules():
        if isinstance(module, RotatedLinear):
            module.kernel = kernel
    return model.eval().requires_grad_(False)
