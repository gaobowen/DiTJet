"""Offline integration with small real H3 modules and random, disposable weights."""

import hashlib

import av
import pytest
import torch
from diffusers import (
    AutoencoderKLMiniMaxH3,
    AutoencoderKLMiniMaxH3Audio,
    MiniMaxH3Scheduler,
    MiniMaxH3Transformer3DModel,
)
from safetensors.torch import save_file
from transformers import (
    Qwen2TokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from ditjet import Options, generate
from ditjet.checkpoint import MANIFEST
from ditjet.engine import _export, _run, _state
from ditjet.models import build_pipeline, load_module


def tiny_checkpoint(root):
    torch.manual_seed(16)
    tok = Qwen2TokenizerFast(
        vocab={
            k: i
            for i, k in enumerate(
                [
                    "<|endoftext|>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "x",
                ]
            )
        }
    )
    tok.save_pretrained(root / "tokenizer")
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16),
        tokenizer=tok,
        video_processor=Qwen3VLVideoProcessor(),
    )
    processor.save_pretrained(root / "processor")
    config = Qwen3VLConfig(
        image_token_id=1,
        video_token_id=2,
        vision_start_token_id=3,
        vision_end_token_id=4,
        text_config={
            "vocab_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 51,
            "num_attention_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "num_key_value_heads": 2,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [],
            "num_position_embeddings": 16,
        },
    )
    text = Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)
    transformer = MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=3,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=32,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).to(torch.bfloat16)
    for key in transformer._keep_in_fp32_modules:
        getattr(transformer, key).float()
    vae = AutoencoderKLMiniMaxH3(
        block_out_channels=(8, 8, 8, 8, 8, 8),
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=2,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
    )
    audio = AutoencoderKLMiniMaxH3Audio(
        encoder_dim=2,
        latent_dim=64,
        decoder_dim=128,
        num_attention_heads=2,
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1,),),
        latents_mean=[0.0] * 32,
        latents_std=[1.0] * 32,
    )
    for name, model in (
        ("text_encoder", text),
        ("transformer", transformer),
        ("transformer_ref", transformer),
        ("vae", vae),
        ("audio_vae", audio),
    ):
        dest = root / name
        dest.mkdir()
        if name == "text_encoder":
            model.config.save_pretrained(dest)
        else:
            model.save_config(dest)
        save_file(model.state_dict(), dest / "weights.safetensors")
    for name, shift in (("scheduler", 12.0), ("audio_scheduler", 3.0)):
        MiniMaxH3Scheduler(shift=shift).save_pretrained(root / name)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    root = tmp_path_factory.mktemp("h3")
    tiny_checkpoint(root)
    return root


def check_video(path):
    with av.open(str(path)) as clip:
        assert len(clip.streams.audio) == len(clip.streams.video) == 1
        assert clip.streams.audio[0].codec_context.sample_rate == 32000
        assert clip.streams.video[0].average_rate == 24
        assert len(list(clip.decode(video=0))) == 124


@torch.inference_mode()
def test_cpu_pipeline(small, tmp_path):
    torch.set_num_threads(2)
    opts = Options(width=64, height=64, steps=3, scratch=tmp_path)
    pipe = build_pipeline(small, "t2va", torch.device("cpu"))
    state = _state("xxx", opts)
    _run(pipe, state, "t2va", lambda k: load_module(small / k), opts, {})
    assert torch.isfinite(state.audio).all()
    _export(state, tmp_path / "out.mp4")
    check_video(tmp_path / "out.mp4")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_pipeline(small, tmp_path, monkeypatch):
    files = {
        p.relative_to(small).as_posix(): {
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in small.rglob("*")
        if p.is_file()
    }
    monkeypatch.setitem(MANIFEST, "files", files)
    opts = Options(
        width=128, height=96, steps=3, tile=96, quantization="w6a8", text_quantization="w6a8"
    )
    report = generate(small, "xxx", tmp_path / "out.mp4", options=opts)
    assert report["stages"]["denoise.denoise"]["layers"][-1]["calls"] == 2
    assert report["stages"]["denoise.denoise"]["refiner"]["layers"][0]["calls"] == 1
    for name in ["text_encoder", "denoise.denoise", "decode.video"]:
        stage = report["stages"][name]
        assert stage["peak_reserved_mib"] >= stage["peak_allocated_mib"]
        for layer in stage["layers"]:
            assert 0 < layer["peak_allocated_mib"] <= stage["peak_allocated_mib"]
            assert 0 <= layer["peak_extra_mib"] <= layer["peak_allocated_mib"]
    check_video(tmp_path / "out.mp4")


@pytest.mark.parametrize("workflow", ["fl2va", "ref2va"])
@torch.inference_mode()
def test_conditioned_workflows(small, tmp_path, workflow):
    from PIL import Image

    torch.set_num_threads(2)
    frame = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), (55, 120, 255)).save(frame)
    opts = Options(width=64, height=64, steps=3, reference_image_short_edge=64)
    pipe = build_pipeline(small, workflow, torch.device("cpu"))
    if workflow == "ref2va":
        state = _state("xxx", opts, references=[f"image={frame}"])
    else:
        state = _state("xxx", opts, image=frame, last_image=frame)
    loaded = []

    def load(name):
        loaded.append(name)
        return load_module(small / name)

    _run(pipe, state, workflow, load, opts, {})
    if workflow == "ref2va":
        assert pipe.config.reference_image_short_edge == 64
    assert len(state.videos[0]) == opts.frames
    assert torch.isfinite(state.audio).all()
    assert ("transformer_ref" in loaded) == (workflow == "ref2va")
    assert ("transformer" in loaded) == (workflow == "fl2va")


@torch.inference_mode()
def test_same_size_refinement(small, tmp_path):
    from PIL import Image

    torch.set_num_threads(2)
    frame = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), (99, 10, 108)).save(frame)

    def execute(steps):
        opts = Options(
            width=64, height=64, steps=4, reference_image_short_edge=64, refine_steps=steps
        )
        pipe = build_pipeline(small, "ref2va", torch.device("cpu"))
        state = _state("xxx", opts, references=[f"image={frame}"])
        stages = {}
        _run(pipe, state, "ref2va", lambda k: load_module(small / k), opts, stages)
        return state, stages["denoise.denoise"]

    base, _ = execute(0)
    refined, stats = execute(2)
    assert stats["refinement"]["sigmas"] == [0.2, 0.1, 0.0]
    assert torch.equal(base.audio_latents, refined.audio_latents)
    assert not torch.equal(base.latents, refined.latents)
    assert torch.isfinite(refined.latents).all()
    assert torch.equal(execute(2)[0].latents, refined.latents)
    with pytest.raises(ValueError, match="FastH3"):
        Options(denoiser="fasth3-omniref-r2v", refine_steps=1)
    with pytest.raises(ValueError, match="sigma"):
        Options(refine_steps=3, refine_sigma=1.1)


@torch.inference_mode()
def test_p0_pipeline_reuses_clean_latents(small, tmp_path):
    from PIL import Image

    torch.set_num_threads(2)
    file = tmp_path / "input.png"
    Image.new("RGB", (64, 64), (22, 44, 33)).save(file)

    def run(seed):
        opts = Options(
            width=64,
            height=64,
            steps=4,
            reference_image_short_edge=64,
            refmod_cache=tmp_path / "ref",
            qkv_chunk=128,
            ref_kv_blocks=2,
            seed=seed,
            text_quantization="int4",
            int8_cache=tmp_path / "packed",
        )
        pipe = build_pipeline(small, "ref2va", torch.device("cpu"))
        state = _state("xxx", opts, references=[f"image={file}"])
        report = {}
        _run(pipe, state, "ref2va", lambda k: load_module(small / k), opts, report)
        assert report["denoise.denoise"]["reference_kv"]["hits"] == 2
        return report["vae_encoder"]["refmod"], state

    counts, a = run(1)
    assert counts["built"] == 1
    counts, b = run(1)
    assert counts["hits"] == 1 and torch.equal(a.latents, b.latents)
    assert run(2)[0]["hits"] == 1
    path = next((tmp_path / "ref").rglob("*.refmod"))
    path.write_bytes(b"broken")
    assert run(2)[0]["built"] == 1
    Image.new("RGB", (64, 64), (88, 33, 99)).save(file)
    assert run(1)[0]["built"] == 1


@torch.inference_mode()
def test_res20_mixed_ffn_roundtrip(small, tmp_path):
    from PIL import Image

    from ditjet.sampling import schedule

    torch.set_num_threads(2)
    file = tmp_path / "input.png"
    Image.new("RGB", (64, 64), (101, 22, 5)).save(file)
    opts = Options(
        sampler="res20",
        width=64,
        height=64,
        reference_image_short_edge=64,
        ref_kv_blocks=2,
        joint_kv=True,
        quantization="mixed-int4",
        int4_edge_blocks=0,
        int8_cache=tmp_path / "packed",
    )
    results = []
    for key in ("built", "hits"):
        pipe = build_pipeline(small, "ref2va", torch.device("cpu"))
        pipe.scheduler = schedule("res20", 12.0)
        pipe.audio_scheduler = schedule("res20", 3.0)
        state = _state("xxx", opts, references=[f"image={file}"])
        report = {}
        _run(pipe, state, "ref2va", lambda k: load_module(small / k), opts, report)
        denoise = report["denoise.denoise"]
        assert denoise["mixed-int4_cache"][key] == len(denoise["int4_ffn_blocks"])
        assert denoise["mixed-int4_calls"]["int4_torch"] > 0
        assert denoise["mixed-int4_calls"]["torch"] > 0
        assert denoise["reference_kv"]["hits"] > 0
        assert torch.isfinite(state.latents).all()
        results.append(state.latents)
    assert torch.equal(*results)
