"""MiniMax H3 architecture and fixed, data-only loaders."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLMiniMaxH3,
    AutoencoderKLMiniMaxH3Audio,
    MiniMaxH3ModularPipeline,
    MiniMaxH3Scheduler,
    MiniMaxH3Transformer3DModel,
)
from safetensors.torch import load_file
from torch import nn
from transformers import (
    Qwen2TokenizerFast,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)


class H3Pipeline(MiniMaxH3ModularPipeline):
    # A streamed model does not have one meaningful module.device.
    @property
    def _execution_device(self):
        return self.execution_device


def load_module(path: Path):
    config = json.loads((path / "config.json").read_text())
    kind = path.name
    classes = {
        "transformer": MiniMaxH3Transformer3DModel,
        "transformer_ref": MiniMaxH3Transformer3DModel,
        "vae": AutoencoderKLMiniMaxH3,
        "audio_vae": AutoencoderKLMiniMaxH3Audio,
    }
    with init_empty_weights(include_buffers=False):
        if kind == "text_encoder":
            model = Qwen3VLForConditionalGeneration(Qwen3VLConfig.from_dict(config))
        else:
            model = classes[kind].from_config(config)
    weights = {}
    for shard in sorted(path.glob("*.safetensors")):
        tensors = load_file(shard, device="cpu", backend="mmap")
        if weights.keys() & tensors.keys():
            raise ValueError(f"Duplicate tensor names in {shard}")
        weights.update(tensors)
    # Assign mmap-backed tensors without materializing a second state dict.
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def build_pipeline(root, workflow, device):
    pipe = H3Pipeline(workflow=workflow)
    pipe.execution_device = device
    pipe.tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    pipe.processor = Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True)
    for name in ("scheduler", "audio_scheduler"):
        config = json.loads((root / name / "scheduler_config.json").read_text())
        setattr(pipe, name, MiniMaxH3Scheduler.from_config(config))
    return pipe


class CpuEmbedding(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return self.embedding(ids.cpu()).to(ids.device)


class ChunkedFF(nn.Module):
    def __init__(self, ff, chunk=1024):
        super().__init__()
        self.ff = ff
        self.chunk = chunk

    def forward(self, x):
        if x.size(1) <= self.chunk:
            return self.ff(x)
        result = torch.empty_like(x)
        for dest, src in zip(result.split(self.chunk, 1), x.split(self.chunk, 1)):
            dest.copy_(self.ff(src))
        return result


class _ModulationTable(nn.Module):
    def __init__(self, rows, clock):
        super().__init__()
        # Keep tables on the host. A step needs only its own few modulation rows.
        self.rows, self.clock = rows, clock

    def forward(self, temb):
        return self.rows[self.clock[0]].to(temb.device).chunk(6, dim=-1)


def cache_adaln(model, row_plan, device):
    """Compile the exact request schedule, then release each large projection."""
    times = [pair[0] for pair in row_plan]
    if not times:
        raise ValueError("Empty denoising plan")
    model.time_embedder.to(device)
    model.time_proj.to(device)
    emb = model.time_proj(torch.cat(times).to(device))
    emb = model.time_embedder(emb.to(next(model.time_embedder.parameters()).dtype))
    clock = [-1]
    saved = 0
    for block in model.transformer_blocks:
        projection = block.adaln_proj.to(device)
        saved += sum(t.nbytes for t in projection.parameters())
        table = torch.cat(projection(emb), dim=-1).cpu()
        lengths = [t.numel() * 3 for t in times]
        block.adaln_proj = _ModulationTable(table.split(lengths), clock)
        saved -= table.nbytes
        del projection

    def select(module, args, kwargs):
        step = clock[0] + 1
        if step >= len(times) or kwargs.get("timestep") is not times[step]:
            raise RuntimeError("AdaLN schedule mismatch. Rebuild the request-specific cache.")
        clock[0] = step

    model.register_forward_pre_hook(select, with_kwargs=True)
    return saved
