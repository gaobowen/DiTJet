"""Cache deterministic H3 VAE conditioning per normalized reference, before noise."""

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from safetensors import SafetensorError
from safetensors.torch import load, save

from .checkpoint import MANIFEST


def _key(ref, pipe, tile):
    # Hash the actual processor output. A path, timestamp or user seed does
    # not describe the pixels, resampling, audio trim or conditioning seed.
    config = [
        "refmod-v1",
        MANIFEST["revision"],
        diffusers.__version__,
        str(torch.__version__),
        ref.kind,
        pipe.pixel_mean,
        pipe.pixel_std,
        pipe.keyframe_encode_seed,
        tile,
        pipe.vae_frames_per_chunk,
        pipe.vae_latents_per_chunk,
    ]
    digest = hashlib.sha256(json.dumps(config).encode())

    def append(arr):
        arr = np.ascontiguousarray(arr)
        digest.update(json.dumps([arr.shape, arr.dtype.str]).encode())
        digest.update(memoryview(arr).cast("B"))

    if ref.kind == "image":
        append(np.asarray(ref.image))
    elif ref.kind == "video":
        append(ref.frames)
    if ref.has_audio:
        append(ref.audio.cpu().numpy())
    return digest.hexdigest()


def _read(path, key, ref, pipe):
    try:
        s = path.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise ValueError(f"Unsafe RefMod entry: {path}")
        data = path.read_bytes()
        checksum, data = data[:32], data[32:]
        if checksum != hashlib.sha256(bytes.fromhex(key) + data).digest():
            return None
        values = load(data)
        expected = set()
        if ref.kind != "audio":
            expected.add("visual")
            x = values.get("visual")
            if x is None or x.ndim != 5 or x.shape[:2] != (1, pipe.vae_latent_channels):
                return None
        if ref.has_audio:
            expected.add("audio")
            x = values.get("audio")
            if x is None or x.ndim != 2 or x.shape[1] != pipe.audio_latent_channels:
                return None
        if values.keys() != expected or any(
            v.dtype != torch.float32 or not v.numel() for v in values.values()
        ):
            return None
        return values
    except (FileNotFoundError, SafetensorError):
        return None


def _write(path, key, values):
    data = save({k: v.contiguous() for k, v in values.items()})
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / "partial"
        with tmp.open("xb") as stream:
            stream.write(hashlib.sha256(bytes.fromhex(key) + data).digest())
            stream.write(data)
        tmp.chmod(0o600)
        tmp.replace(path)


def encode_references(pipe, block, state, opts, load_model, stats):
    root = Path(opts.refmod_cache) / "refmod-v1"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = root.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError("Use a private RefMod cache directory")
    counts = stats["refmod"] = {"hits": 0, "built": 0, "bytes": 0}
    visuals, audios = [], []
    loaded = False
    try:
        for ref in state.get("normalized_references"):
            key = _key(ref, pipe, opts.tile)
            path = root / (key + ".refmod")
            entry = None if opts.full_verify else _read(path, key, ref, pipe)
            if entry is None:
                if not loaded:
                    pipe.vae = load_model("vae")
                    pipe.vae.enable_tiling(
                        tile_sample_min_height=opts.tile, tile_sample_min_width=opts.tile
                    )
                    pipe.vae.encoder.to(pipe._execution_device)
                    pipe.vae.quant_conv.to(pipe._execution_device)
                    pipe.audio_vae = load_model("audio_vae").to(pipe._execution_device)
                    loaded = True
                request = PipelineState()
                request.set("normalized_references", [ref])
                block(pipe, request)
                entry = {}
                if ref.kind != "audio":
                    entry["visual"] = request.get("condition_latents")[0]
                if ref.has_audio:
                    entry["audio"] = request.get("audio_condition_latents")[0]
                _write(path, key, entry)
                counts["built"] += 1
            else:
                counts["hits"] += 1
            if "visual" in entry:
                visuals.append(entry["visual"])
            if "audio" in entry:
                audios.append(entry["audio"])
            counts["bytes"] += sum(t.nbytes for t in entry.values())
    finally:
        if loaded:
            pipe.vae = pipe.audio_vae = None
    state.set("condition_latents", visuals)
    state.set("audio_condition_latents", audios)
