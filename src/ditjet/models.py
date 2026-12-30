"""MiniMax H3 architecture and fixed, data-only loaders."""

import json
import time
from contextlib import nullcontext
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
    def __init__(self, ff, chunk=1024, *, fast_stats=None):
        super().__init__()
        self.ff = ff
        self.chunk = chunk
        self.adaptive = False
        self.fast_stats = fast_stats

    def _chunk(self, src, dest):
        from .quant import PackedLinear

        if self.fast_stats is not None and src.is_cuda and src.dtype == torch.bfloat16:
            from .kernels import swiglu

            act, dropout, down = self.ff.net
            gated = dropout(swiglu(act.proj(src)))
            self.fast_stats["fused_chunks"] = self.fast_stats.get("fused_chunks", 0) + 1
            if isinstance(down, PackedLinear):
                return down.project_into(gated, dest)
            return dest.copy_(down(gated))
        return dest.copy_(self.ff(src))

    def forward(self, x):
        split = self.chunk
        if self.adaptive:
            from .adaptive import ffn_splits

            split = ffn_splits(x.size(1), self.chunk)
        elif x.size(1) <= self.chunk and self.fast_stats is None:
            return self.ff(x)
        from .quant import PackedLinear

        # A swap slot belongs to this block only until its forward hook returns.
        # Keep at most this FFN's two dense projections across the token chunks.
        linears = [
            m
            for m in self.ff.modules()
            if isinstance(m, PackedLinear) and m.mode in ("int8", "int4")
        ]
        result = torch.empty_like(x)
        try:
            for layer in linears:
                layer.reuse = True
            for dest, src in zip(result.split(split, 1), x.split(split, 1), strict=True):
                self._chunk(src, dest)
        finally:
            for layer in linears:
                layer.reuse = False
                layer.expanded = None
        return result


class _RefinedPrompt(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.register_buffer("embeddings", embeddings, persistent=False)

    def forward(self, _):
        return self.embeddings


def cache_prompt(model, prompt, device, options, stats):
    """The two BF16 refiner blocks depend only on the request's fixed prompt."""
    from .memory import stream_blocks

    embedder = model.context_embedder.to(device)
    refiner = model.token_refiner
    refiner.final_norm.to(device)
    with stream_blocks(refiner.refiner_blocks, device, options, stats):
        embeddings = refiner(embedder(prompt.to(device=device, dtype=embedder.weight.dtype)))

    def check_prompt(module, args, kwargs):
        if kwargs.get("encoder_hidden_states") is not prompt:
            raise RuntimeError("Prompt changed during denoising. Rebuild the prompt cache.")

    model.register_forward_pre_hook(check_prompt, with_kwargs=True)
    model.context_embedder = _RefinedPrompt(embeddings)
    model.token_refiner = nn.Identity()


class _ModulationTable(nn.Module):
    def __init__(self, index, active):
        super().__init__()
        self.index, self.active = index, active

    def forward(self, temb):
        return self.active[0][self.index].chunk(6, dim=-1)


def cache_adaln(model, row_plan, device, *, options=None, report=None):
    """Compile the exact request schedule, then release each large projection."""
    start = time.perf_counter()
    times = [pair[0] for pair in row_plan]
    if not times:
        raise ValueError("Empty denoising plan")
    model.time_embedder.to(device)
    model.time_proj.to(device)
    emb = model.time_proj(torch.cat(times).to(device))
    emb = model.time_embedder(emb.to(next(model.time_embedder.parameters()).dtype))
    step = 0
    tables = []
    active = [None]
    lengths = [t.numel() * 3 for t in times]
    saved = 0
    # The time projection of each block is used once. Stream these large
    # matrices through two slots so CPU packing can overlap the previous
    # transfer. Keeping them resident would displace the actual denoiser.
    context = nullcontext()
    streamed = False
    stats = {} if report is None else report
    if options is not None and options.prefetch and device.type == "cuda":
        from .memory import Plan, block_bytes, stream_blocks, weight_budget

        projections = [block.adaln_proj for block in model.transformer_blocks]
        size = max(block_bytes(p) for p in projections)
        budget = weight_budget(options)
        if 2 * size <= budget:
            plan = Plan(0, len(projections), 2, size, budget, ())
            context = stream_blocks(projections, device, options, stats, placement=plan)
            streamed = True

    with context:
        for block in model.transformer_blocks:
            projection = block.adaln_proj
            saved += sum(t.nbytes for t in projection.parameters())
            if not streamed:
                projection.to(device)
            table = torch.cat(projection(emb), dim=-1).cpu()
            block.adaln_proj = _ModulationTable(len(tables), active)
            tables.append(table.split(lengths))
            saved -= table.nbytes
            del projection
    stats["seconds"] = round(time.perf_counter() - start, 4)

    def select(module, args, kwargs):
        nonlocal step
        if step >= len(times) or kwargs.get("timestep") is not times[step]:
            raise RuntimeError("AdaLN schedule mismatch. Rebuild the request-specific cache.")
        # One transfer per step. Blocking inside every block would stall the
        # CPU while the previous kernels run and delay the next weight prefetch.
        active[0] = torch.stack([rows[step] for rows in tables]).to(device)
        step += 1

    model.register_forward_pre_hook(select, with_kwargs=True)
    return saved


class FusedRoPEAttention:
    """Full single-document SDPA with a shared Q/K positional rotation launch."""

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from .kernels import rope_pair

        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = (proj(hidden_states) for proj in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = (tensor.unflatten(-1, (-1, attn.head_dim)) for tensor in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            q, k = rope_pair(q, k, *rotary_emb)
        result = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask
        )
        return attn.to_out[1](attn.to_out[0](result.transpose(1, 2).flatten(2)))
