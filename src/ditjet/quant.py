"""Row- or group-scaled inference-only linear layers. No custom CUDA extension required."""

import torch
from torch import nn
from torch.nn import functional as F

INT4_GROUP = 64


def pack4(w, *, optimize=False):
    """Symmetric per-group W4A16. Store the first signed nibble in the low bits."""
    n, k = w.shape
    padded = F.pad(w, (0, -k % INT4_GROUP)) if k % INT4_GROUP else w
    groups = padded.view(n, -1, INT4_GROUP)
    scale = groups.abs().amax(-1).float().clamp_min_(1e-12).div_(7)
    q = (groups.float() / scale[..., None]).round_().clamp_(-7, 7)
    if optimize:
        # Minimize group reconstruction error at fixed codes, then round again.
        for _ in range(2):
            scale = (q * groups).sum(-1).div_(q.square().sum(-1).clamp_min_(1)).clamp_min_(1e-12)
            q = (groups.float() / scale[..., None]).round_().clamp_(-7, 7)
    q = q.to(torch.uint8).view(n, -1)
    return (q[:, ::2] & 15) | (q[:, 1::2] << 4), scale


def unpack4(packed, scale, width, dtype):
    n = packed.shape[0]
    pairs = torch.stack((packed << 4, packed), dim=-1).view(torch.int8) >> 4
    groups = pairs.reshape(n, -1, INT4_GROUP)
    return (groups * scale[..., None]).flatten(1)[:, :width].to(dtype)


def pack6(q):
    # Four signed 6-bit values in three adjacent bytes.
    a, b, c, d = (q.to(torch.uint8) & 63).unflatten(1, (-1, 4)).unbind(-1)
    return torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1).flatten(1)


def unpack6(packed):
    a, b, c = packed.unflatten(1, (-1, 3)).unbind(-1)
    q = torch.stack((a, (a >> 6) | (b << 2), (b >> 4) | (c << 4), c >> 2), -1)
    return ((q.flatten(1) << 2).to(torch.int8) >> 2).contiguous()


def _compress(w, mode, *, optimize=False):
    if mode == "int4":
        return pack4(w, optimize=optimize)
    limit = {"int8": 127, "fp8": 448, "w6a8": 31}[mode]
    scale = w.abs().amax(1, keepdim=True).float().clamp_min(1e-12) / limit
    q = (w.float() / scale).clamp_(-limit, limit)
    if mode == "fp8":
        return q.to(torch.float8_e4m3fn), scale
    q = q.round_().to(torch.int8)
    return (pack6(q) if mode == "w6a8" else q), scale


class PackedLinear(nn.Module):
    def __init__(
        self, layer, mode, device, *, cached=None, kernel="auto", counters=None, optimize=False
    ):
        super().__init__()
        self.mode = mode
        self.kernel = kernel
        self.counters = counters if counters is not None else {}
        self.reuse = False
        self.expanded = None
        self.register_buffer("resident_weight", None, persistent=False)
        self.in_features, self.out_features = layer.in_features, layer.out_features
        if mode == "w6a8" and self.in_features % 4:
            raise ValueError("W6 requires input width divisible by four")
        # Bound conversion workspace even for H3's large SwiGLU projections.
        if cached is None:
            parts = [
                _compress(chunk.to(device), mode, optimize=optimize)
                for chunk in layer.weight.detach().split(512)
            ]
            weights, scales = zip(*parts)
            cached = torch.cat(weights).cpu(), torch.cat(scales).cpu()
        self.register_buffer("packed", cached[0])
        self.register_buffer("scale", cached[1])
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().cpu())

    def _count(self, name):
        self.counters[name] = self.counters.get(name, 0) + 1

    def expand_bf16(self):
        from . import kernels

        if self.mode == "int4":
            return kernels.expand4(self.packed, self.scale, self.in_features)
        if self.packed.dtype == torch.uint8:
            return kernels.expand_escaped(self.packed, self.scale, self.in_features)
        return kernels.expand(self.packed, self.scale)

    def _packed_linear(self, x, out=None):
        def project(weight):
            if out is None:
                return F.linear(x, weight)
            torch.mm(x.view(-1, self.in_features), weight.t(), out=out.view(-1, self.out_features))
            return out

        four = self.mode == "int4"
        prefix = "int4_" if four else ""
        if self.resident_weight is not None:
            self._count(prefix + "resident")
            return project(self.resident_weight)
        if self.expanded is not None:
            self._count(prefix + "chunk_reuse")
            return project(self.expanded)
        escaped = not four and self.packed.dtype == torch.uint8
        binned = four and self.scale.dtype == torch.int16
        weight = None
        if self.kernel != "torch" and x.is_cuda and x.dtype == torch.bfloat16 and x.numel():
            try:
                from . import kernels

                # Avoid a full BF16 weight for short GEMMs. For sustained large M
                # reuse one expansion across all chunks and use the vendor GEMM.
                rows = x.numel() // self.in_features
                if not (escaped or binned) and (
                    self.kernel == "gemm"
                    or (self.kernel == "auto" and not self.reuse and rows <= 64)
                ):
                    y = kernels.linear(x, self.packed, self.scale)
                    self._count(prefix + "gemm")
                    return y if out is None else out.copy_(y)
                weight = self.expand_bf16()
                self._count(prefix + "fused")
            except (ImportError, RuntimeError) as exc:
                if self.kernel != "auto" or isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                self._count("fallback")
                self.kernel = "torch"
        if weight is None:
            self._count(prefix + "torch")
            from .transport import scale_table, unpack_codes

            if binned and x.dtype != torch.bfloat16:
                raise ValueError("Compact INT4 scales require BF16 inference")
            if four:
                scale = self.scale
                if binned:
                    scale = scale_table(scale.device)[scale.int() + 32768]
                weight = unpack4(self.packed, scale, self.in_features, x.dtype)
            else:
                q = self.packed
                if escaped:
                    q = unpack_codes(q, (self.out_features, self.in_features))
                weight = q.to(x.dtype)
                weight.mul_(self.scale.to(x.dtype))
        if self.reuse:
            self.expanded = weight
        return project(weight)

    def project_into(self, x, out):
        """Inference-only chunk projection without allocating and copying a second output."""
        if out.shape != (*x.shape[:-1], self.out_features) or not out.is_contiguous():
            raise ValueError("Expected a contiguous projection destination of the correct shape")
        if (
            self.mode in ("int4", "int8")
            and self.bias is None
            and x.is_contiguous()
            and not torch.is_grad_enabled()
            and x.dtype == out.dtype
            and x.device == out.device
        ):
            return self._packed_linear(x, out=out)
        return out.copy_(self(x))

    def forward(self, x):
        if self.mode in ("int8", "int4"):
            y = self._packed_linear(x)
        elif self.mode == "w6a8":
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


def linear_layers(block, prefix=""):
    for name, child in block.named_children():
        if name == "adaln_proj":
            continue
        if isinstance(child, nn.Linear):
            yield prefix + name, block, name, child
        else:
            yield from linear_layers(child, prefix + name + ".")


def projection_mode(mode, name):
    if mode == "mixed-int4":
        return "int4" if name.startswith("ff.") else "int8"
    return mode


def quantize(block, mode, device, *, cached=None, kernel="auto", counters=None):
    if mode == "bf16":
        return
    for key, parent, name, layer in list(linear_layers(block)):
        data = None if cached is None else (cached[key + ".packed"], cached[key + ".scale"])
        packed = PackedLinear(
            layer,
            projection_mode(mode, key),
            device,
            cached=data,
            kernel=kernel,
            counters=counters,
            optimize=mode == "mixed-int4",
        )
        setattr(parent, name, packed)
