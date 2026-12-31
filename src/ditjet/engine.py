"""Execute the typed H3 blocks one stage at a time, without a server or graph UI."""

import gc
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from .checkpoint import EXPORTS, MANIFEST, SOL, verify
from .config import FASTH3, Options


def _read_packs(layouts, mode, component, opts):
    """Read and validate CPU data without accessing the live model or CUDA."""
    from .int8_cache import BlockCache

    start = time.perf_counter()
    modes = [mode] * len(layouts)
    if mode == "mixed-int4":
        edge = opts.int4_edge_blocks
        if 2 * edge >= len(layouts):
            raise ValueError("int4_edge_blocks leaves no mixed DiT blocks")
        modes = [
            "int8" if i < edge or i >= len(layouts) - edge else mode for i in range(len(layouts))
        ]
    compact = opts.compact_weights and component != "text_encoder"
    entries = [None] * len(layouts)
    sources = {}
    caches = {}
    if opts.int8_cache and mode in ("int8", "int4", "mixed-int4"):
        for fmt in dict.fromkeys(modes):
            indices = [i for i, value in enumerate(modes) if value == fmt]
            cache = BlockCache(
                opts.int8_cache, component, mode=fmt, rebuild=opts.full_verify, compact=compact
            )
            caches[fmt] = cache
            for i, entry in zip(indices, cache.read_layouts(layouts, indices), strict=True):
                entries[i] = entry
            missing = [i for i in indices if entries[i] is None]
            if compact and missing and not opts.full_verify:
                plain = BlockCache(opts.int8_cache, component, mode=fmt)
                sources.update(zip(missing, plain.read_layouts(layouts, missing), strict=True))
                cache.stats["converted"] = plain.stats["hits"]
    return modes, entries, sources, caches, time.perf_counter() - start


def _prepare_blocks(blocks, mode, device, scratch, component, opts, stats, *, pending=None):
    from safetensors.torch import load_file, save_file

    from .int8_cache import projection_layouts
    from .quant import PackedLinear, quantize

    if mode == "bf16":
        return
    start = time.perf_counter()
    if pending is None:
        packs = _read_packs(projection_layouts(blocks), mode, component, opts)
    else:
        packs = pending.result()
        stats["pack_wait_seconds"] = round(time.perf_counter() - start, 4)
    modes, entries, sources, caches, seconds = packs
    stats["pack_read_seconds"] = round(seconds, 4)
    for fmt, cache in caches.items():
        stats[fmt + "_cache"] = cache.stats
    if mode == "mixed-int4":
        stats["int4_ffn_blocks"] = [i for i, value in enumerate(modes) if value == mode]
    compact = opts.compact_weights and component != "text_encoder"
    counters = {}
    if mode in ("int8", "int4", "mixed-int4"):
        stats[mode + "_calls"] = counters
    for i, (block, cached) in enumerate(zip(blocks, entries, strict=True)):
        cache = caches.get(modes[i])
        quantize(
            block,
            modes[i],
            device,
            cached=cached if cached is not None else sources.get(i),
            kernel=opts.int8_kernel,
            counters=counters,
        )
        if compact and cached is None:
            from .transport import compact_block

            compact_block(block, device)
        if cache and cached is None:
            mapped = cache.write(i, block)
            for key, layer in block.named_modules():
                if isinstance(layer, PackedLinear):
                    layer.packed = mapped[key + ".packed"]
                    layer.scale = mapped[key + ".scale"]
        elif cache is None and scratch is not None:
            # Let the OS reclaim compressed pages rather than swapping anonymous RAM.
            path = scratch / f"layer-{i}.safetensors"
            save_file(block.state_dict(), path)
            block.load_state_dict(load_file(path, backend="mmap"), assign=True)
    if compact:
        packed = [
            layer
            for block in blocks
            for layer in block.modules()
            if isinstance(layer, PackedLinear)
        ]
        stats["compact_weights"] = {
            "escaped": sum(layer.mode == "int8" and layer.packed.ndim == 1 for layer in packed),
            "binned": sum(
                layer.mode == "int4" and layer.scale.element_size() == 2 for layer in packed
            ),
            "saved_bytes": sum(
                layer.in_features * layer.out_features - layer.packed.nbytes
                if layer.mode == "int8"
                else layer.scale.numel() * 4 - layer.scale.nbytes
                for layer in packed
            ),
        }
    stats["prepare_seconds"] = round(time.perf_counter() - start, 4)


def prequantize(
    model_dir,
    cache_dir,
    workflow,
    *,
    quantization="int8",
    int4_edge_blocks=Options.int4_edge_blocks,
    compact_weights=False,
):
    """Prepare the selected DiT partition(s) once, without running the decoders."""
    import torch

    from .models import load_module

    root = Path(model_dir).resolve()
    if quantization not in ("int8", "mixed-int4"):
        raise ValueError("Only INT8 and mixed-int4 DiT packs can be persisted")
    options = Options(
        int8_cache=Path(cache_dir),
        quantization=quantization,
        int4_edge_blocks=int4_edge_blocks,
        compact_weights=compact_weights,
    )
    if Path(cache_dir).resolve().is_relative_to(root):
        raise ValueError("Choose a cache outside the source model directory")
    if not torch.cuda.is_available():
        raise RuntimeError("DiT prequantization requires a CUDA device")
    report = {"verify": verify(root, workflow, reuse=True)}
    names = ["transformer_ref"] if workflow == "ref2va" else ["transformer"]
    if workflow == "all":
        names.append("transformer_ref")
    with torch.inference_mode():
        for name in names:
            model = load_module(root / name)
            stats = report[name] = {}
            _prepare_blocks(
                model.transformer_blocks,
                quantization,
                torch.device("cuda"),
                None,
                name,
                options,
                stats,
            )
            del model
    return report


def _condition(pipe, block, state, model, device, opts, stats, scratch, vision):
    from .memory import stream_blocks
    from .models import CpuEmbedding

    text = model.model.language_model
    # H3 reads hidden_states[50] before final norm. Keep a following layer so
    # Transformers still returns the unnormalized state at index 50.
    text.layers = text.layers[: pipe.text_encoder_layer + 1]
    text.embed_tokens = CpuEmbedding(text.embed_tokens)
    text.rotary_emb.to(device)
    text.norm.to(device)
    if vision:
        model.model.visual.to(device)
    # The conditioner runs once, so converting it on every request can dominate
    # the time and host memory needed to stream the original BF16 weights.
    _prepare_blocks(
        text.layers, opts.text_quantization, device, scratch, "text_encoder", opts, stats
    )
    # Text layers are visited once. Retaining a long prefix competes with
    # the vision prompt and INT4 expansion without avoiding a single copy.
    placement = None
    if opts.adaptive and opts.prefetch and device.type == "cuda":
        from .memory import Plan, block_bytes, weight_budget

        size = max(block_bytes(layer) for layer in text.layers)
        budget = weight_budget(opts)
        if 2 * size <= budget:
            placement = Plan(0, len(text.layers), 2, size, budget, ())
    pipe.text_encoder = model
    try:
        with stream_blocks(text.layers, device, opts, stats, placement=placement):
            block(pipe, state)
    finally:
        pipe.text_encoder = None


def _denoise(pipe, block, state, model, device, opts, stats, scratch, name):
    from .features import prepare_reuse, reuse_blocks
    from .memory import stream_blocks
    from .models import ChunkedFF, FusedRoPEAttention, cache_adaln, cache_prompt
    from .refine import refine_plan, refine_video

    # Release the one-shot refiner before budgeting the repeated denoiser.
    refiner = stats["refiner"] = {}
    cache_prompt(model, state.get("prompt_embeds"), device, opts, refiner)
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        if key in refiner:
            stats[key] = refiner[key]
    sigmas, extra = refine_plan(pipe, state, opts, device)
    blocks = model.transformer_blocks
    # Validate projections while the distinct AdaLN matrices are in flight.
    # No worker reads a live block or enqueues a CUDA operation. A miss is
    # still quantized by the caller after the modulation slots are released.
    pending = None
    with ThreadPoolExecutor(max_workers=1) as reader:
        if (
            opts.compact_weights
            and opts.int8_cache
            and opts.adaln_cache
            and opts.prefetch
            and not opts.full_verify
        ):
            from .int8_cache import projection_layouts

            pending = reader.submit(
                _read_packs, projection_layouts(blocks), opts.quantization, name, opts
            )
        if opts.adaln_cache:
            modulation = stats["adaln"] = {}
            stats["adaln_saved_bytes"] = cache_adaln(
                model,
                state.get("row_timestep_plan") + extra,
                device,
                options=opts if opts.token_history == "int8" else None,
                report=modulation,
            )
            for key in ("peak_allocated_mib", "peak_reserved_mib"):
                if key in modulation:
                    stats[key] = max(stats.get(key, 0), modulation[key])
        if opts.denoiser == "h3":
            _prepare_blocks(
                blocks, opts.quantization, device, scratch, name, opts, stats, pending=pending
            )
    del pending
    ffn_stats = stats.setdefault("fast_ffn", {}) if opts.fast_ffn else None
    for layer in blocks:
        layer.ff = ChunkedFF(layer.ff, fast_stats=ffn_stats)
        if opts.fused_rope:
            layer.attn.set_processor(FusedRoPEAttention())
    stats["attention"] = "dense-fused-rope" if opts.fused_rope else "dense"
    for key, module in model.named_children():
        if key != "transformer_blocks":
            module.to(device)
    reuse = prepare_reuse(model, state, opts, stats, scheduler=pipe.scheduler)
    context = reuse[1].ranges[0].history if opts.token_recompute else None
    placement = None
    if (
        opts.adaptive
        or opts.qkv_chunk
        or opts.ref_kv_blocks
        or opts.joint_kv
        or opts.fast_attention
        or opts.token_recompute
    ):
        from .attention import configure_attention

        placement = configure_attention(
            blocks, state, opts, device, stats, state.get("row_timestep_plan") + extra
        )
    setattr(pipe, name, model)
    try:
        with (
            stream_blocks(
                blocks,
                device,
                opts,
                stats,
                placement=placement,
                reuse_span=reuse[0] if reuse else None,
                history=context.cache if context else None,
            ),
            reuse_blocks(model, reuse),
        ):
            block(pipe, state)
            if extra:
                refine_video(pipe, block, state, opts, sigmas, extra)
                stats["refinement"] = {"sampler": "euler", "sigmas": sigmas, "audio": "preserved"}
    finally:
        setattr(pipe, name, None)


def _decode_video(pipe, block, state, vae, device, opts, stats):
    # H3 VAE weights are FP32. Keep normalization and the residual stream in
    # FP32 while reducing the dense decoder stack to BF16.
    import torch
    from torch import nn

    from .memory import stream_blocks

    decoder = vae.decoder
    for layer in decoder.transformer_blocks:
        for module in layer.modules():
            if isinstance(module, nn.Linear):
                module.to(dtype=torch.bfloat16)
    vae.post_quant_conv.to(device)
    decoder.register_tokens.data = decoder.register_tokens.data.to(device)
    for key, module in decoder.named_children():
        if key != "transformer_blocks":
            module.to(device)
    vae.enable_tiling(tile_sample_min_height=opts.tile, tile_sample_min_width=opts.tile)
    pipe.vae = vae
    try:
        with stream_blocks(decoder.transformer_blocks, device, opts, stats):
            block(pipe, state)
    finally:
        pipe.vae = None


def _run(pipe, state, workflow, load, opts, report):
    from .memory import stage

    device = pipe._execution_device
    transformer = "transformer_ref" if workflow == "ref2va" else "transformer"
    if workflow == "ref2va" and opts.reference_image_short_edge is not None:
        pipe.register_to_config(reference_image_short_edge=opts.reference_image_short_edge)
    for name, block in pipe.blocks.sub_blocks.items():
        with stage(name, report, device) as stats:
            if name in ("text_encoder", "denoise.denoise"):
                with tempfile.TemporaryDirectory(dir=opts.scratch) as tmp:
                    scratch = Path(tmp) if opts.scratch else None
                    if name == "text_encoder":
                        _condition(
                            pipe,
                            block,
                            state,
                            load(name),
                            device,
                            opts,
                            stats,
                            scratch,
                            workflow != "t2va",
                        )
                    else:
                        _denoise(
                            pipe,
                            block,
                            state,
                            load(transformer),
                            device,
                            opts,
                            stats,
                            scratch,
                            transformer,
                        )
                    gc.collect()
            elif name == "vae_encoder" and opts.refmod_cache and workflow == "ref2va":
                from .refmod import encode_references

                encode_references(pipe, block, state, opts, load, stats)
            elif name == "vae_encoder":
                pipe.vae = load("vae")
                pipe.vae.enable_tiling(
                    tile_sample_min_height=opts.tile, tile_sample_min_width=opts.tile
                )
                pipe.vae.encoder.to(device)
                pipe.vae.quant_conv.to(device)
                if workflow == "ref2va":
                    pipe.audio_vae = load("audio_vae").to(device)
                try:
                    block(pipe, state)
                finally:
                    pipe.vae = pipe.audio_vae = None
            elif name == "decode.video" and opts.video_decoder == "sol-int8":
                from .sol import SolDecoder

                # Only the final decode changes. The reference encoder stays on H3.
                pipe.vae = SolDecoder(
                    Path(opts.weights_dir) / SOL["filename"],
                    load("vae").config,
                    opts.int8_kernel,
                    stats,
                ).to(device)
                try:
                    block(pipe, state)
                finally:
                    pipe.vae = None
            elif name == "decode.video":
                _decode_video(pipe, block, state, load("vae"), device, opts, stats)
            elif name == "decode.audio":
                pipe.audio_vae = load("audio_vae").to(device)
                try:
                    block(pipe, state)
                finally:
                    pipe.audio_vae = None
            else:
                block(pipe, state)
    return state


def _state(prompt, opts, image=None, last_image=None, references=()):
    import torch
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )
    from diffusers.modular_pipelines.modular_pipeline import PipelineState
    from PIL import Image

    if not prompt.strip():
        raise ValueError("A non-empty prompt is required")
    if references and (image or last_image):
        raise ValueError("Use keyframes or references separately")
    state = PipelineState()
    state.set("prompt", prompt)
    state.set("height", opts.height)
    state.set("width", opts.width)
    state.set("num_frames", opts.aligned_frames)
    state.set("num_inference_steps", opts.steps)
    state.set("generator", torch.Generator(device="cpu").manual_seed(opts.seed))
    state.set("output_type", "pil")
    for key, path in (("image", image), ("last_image", last_image)):
        if path:
            with Image.open(path) as frame:
                state.set(key, frame.convert("RGB"))
    if references:
        types = {
            "image": MiniMaxH3ImageReference,
            "video": MiniMaxH3VideoReference,
            "audio": MiniMaxH3AudioReference,
        }
        media = []
        for entry in references:
            kind, _, path = entry.partition("=")
            if kind not in types or not Path(path).is_file():
                raise ValueError("Reference must be image=FILE, video=FILE or audio=FILE")
            media.append(types[kind].from_file(Path(path).resolve()))
        state.set("references", media)
    return state


def _export(state, output):
    from diffusers.utils.export_utils import encode_video

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "result.mp4"
        encode_video(
            state.get("videos")[0],
            fps=24,
            output_path=str(path),
            audio=state.get("audio")[0].cpu(),
            audio_sample_rate=state.get("sampling_rate"),
        )
        path.replace(output)


def generate(
    model_dir, prompt, output, *, options=None, image=None, last_image=None, references=()
):
    """Generate one local MP4 and return a JSON-serializable execution report."""
    import torch

    from .memory import stage
    from .models import build_pipeline, load_module

    opts = options or Options()
    root, output = Path(model_dir).resolve(), Path(output).resolve()
    workflow = "ref2va" if references else "fl2va" if image or last_image else "t2va"
    if opts.face_guard is not None:
        from .compensation import check_detector

        if workflow != "ref2va":
            raise ValueError("Face protection requires Ref2VA references")
        check_detector(opts.face_guard)
    if (opts.refmod_cache or opts.ref_kv_blocks) and workflow != "ref2va":
        raise ValueError("Reference caching requires Ref2VA references")
    if opts.refmod_cache and any(
        Path(opts.refmod_cache).resolve().is_relative_to(p)
        for p in (root, Path(opts.weights_dir).resolve())
    ):
        raise ValueError("Choose a RefMod cache outside the model directories")
    export = EXPORTS.get(opts.denoiser)
    if export and workflow != "ref2va":
        raise ValueError("ConvRot denoisers require at least one reference")
    if export or opts.video_decoder != "h3":
        weights_dir = Path(opts.weights_dir).resolve()
        if output.is_relative_to(weights_dir):
            raise ValueError("Choose an output outside the denoiser directory")
    if opts.int8_cache and Path(opts.int8_cache).resolve().is_relative_to(root):
        raise ValueError("Choose a cache outside the source model directory")
    if output.suffix.lower() != ".mp4" or output.is_relative_to(root):
        raise ValueError("Choose a .mp4 output outside the model directory")
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("H3 requires a CUDA PyTorch build with BF16 support (Ampere or newer)")
    device = torch.device("cuda", torch.cuda.current_device())
    if opts.vram_profile == "open":
        from .config import MIB

        opts = replace(opts, vram_mib=torch.cuda.get_device_properties(device).total_memory // MIB)
    report = {
        "workflow": workflow,
        "revision": MANIFEST["revision"],
        "device": torch.cuda.get_device_name(),
        "options": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(opts).items()},
        "frames": opts.aligned_frames,
        "steps": opts.steps - 1 + opts.refine_steps,
        "weight_format": "INT8 ConvRot" if export else opts.quantization,
        "stages": {},
    }
    stages = report["stages"]
    if export:
        report["denoiser_weights"] = export.copy()
    if opts.video_decoder == "sol-int8":
        report["video_decoder_weights"] = SOL.copy()
    if opts.scratch:
        Path(opts.scratch).mkdir(parents=True, exist_ok=True)
    from .memory import allocator_limit

    with allocator_limit(opts, device), torch.inference_mode():
        state = _state(prompt, opts, image, last_image, references)
        with stage("verify", stages, device) as stats:
            stats.update(
                verify(
                    root,
                    workflow,
                    reuse=not opts.full_verify,
                    denoiser=opts.denoiser,
                    video_decoder=opts.video_decoder,
                    weights_dir=opts.weights_dir,
                )
            )
        pipe = build_pipeline(root, workflow, device)
        if opts.sampler != "euler":
            from .sampling import schedule

            pipe.scheduler = schedule(opts.sampler, 12.0)
            pipe.audio_scheduler = schedule(opts.sampler, 3.0)

        def load(name):
            if name == "transformer_ref" and export:
                from .convrot import load_convrot

                return load_convrot(
                    root,
                    weights_dir / export["filename"],
                    state,
                    report,
                    omni=opts.denoiser == FASTH3,
                    kernel=opts.int8_kernel,
                )
            return load_module(root / name)

        _run(pipe, state, workflow, load, opts, stages)
        report["sigmas"] = pipe.scheduler.sigmas.tolist()
        with stage("export", stages, device):
            _export(state, output)
    return report
