from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.attention import ChunkedAttention, reference_span, refresh_plan
from ditjet.engine import _prepare_blocks
from ditjet.quant import PackedLinear, pack4, unpack4


@pytest.mark.parametrize("width", [7, 64, 129])
def test_nibbles(width):
    w = torch.randn(10, width)
    w[0].zero_()
    data, scale = pack4(w)
    assert data.shape == (10, 32 * ((width + 63) // 64))
    reconstructed = unpack4(data, scale, width, torch.float32)
    assert (reconstructed - w).abs().max() <= w.abs().max() / 14 + 1e-6
    assert torch.equal(reconstructed[0], w[0])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_int4_kernel_and_rope():
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    from ditjet.kernels import expand4, rope_pair

    for k in [77, 1024, 1536]:
        w = torch.randn(128, k, device="cuda", dtype=torch.bfloat16)
        data, sc = pack4(w)
        assert torch.equal(expand4(data, sc, k), unpack4(data, sc, k, torch.bfloat16))
    x = torch.randn(1, 20, 56, 128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(20, 96, device="cuda")
    y, _ = rope_pair(x, None, angles.cos(), angles.sin())
    assert torch.equal(y, _apply_rotary_emb(x, angles.cos(), angles.sin()))


def test_int4_persistent(tmp_path):
    def build(mode):
        blocks = nn.ModuleList([nn.Sequential(nn.Linear(77, 33, bias=False))])
        stats = {}
        _prepare_blocks(
            blocks, mode, "cpu", None, "text_encoder", Options(int8_cache=tmp_path), stats
        )
        return blocks[0][0], stats[mode + "_cache"]

    assert build("int8")[1]["built"] == 1
    first, stats = build("int4")
    assert stats["built"] == 1
    second, stats = build("int4")
    assert stats["hits"] == 1
    x = torch.randn(2, 77)
    assert torch.equal(first(x), second(x))
    assert build("int8")[1]["hits"] == 1


def test_plan_guards():
    v = torch.tensor([3, 5, 7, 8])
    a = torch.tensor([2, 4, 6])
    state = {
        "video_indices": v,
        "audio_indices": a,
        "text_indices": torch.arange(2),
        "num_condition_video_rows": 2,
        "num_condition_audio_rows": 2,
    }
    assert reference_span(state) == (2, 4)
    a[0] = 7
    with pytest.raises(ValueError):
        reference_span(state)
    plan = [
        (torch.tensor([0.0, val]), torch.tensor([0, 0, 1, 0]))
        for val in [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    ]
    assert refresh_plan(plan, 2, 1, 2, 5) == [True, False, True, False, True, True]
    with pytest.raises(ValueError):
        Options(ref_kv_interval=1)
    with pytest.raises(ValueError):
        Options(denoiser="h3-convrot", qkv_chunk=5)


@pytest.mark.parametrize("chunk", [0, 3, 25])
def test_chunked_reuse(chunk):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

    torch.manual_seed(1)
    model = MiniMaxH3Attention(32, 2, 16)
    model.to_k = PackedLinear(model.to_k, "int8", "cpu")
    x = torch.randn(1, 21, 32)
    angles = torch.randn(21, 12)
    rope = angles.cos(), angles.sin()
    y = x.clone()
    y[:, :3] += 0.4
    y[:, 8:] += 0.8
    z = y + 1.0
    mask = torch.rand(21, 21) > 0.1
    baseline = [model(t, rope, mask) for t in (x, y, z)]
    counts = {"refreshes": 0, "hits": 0}
    cache = torch.empty(2, 1, 5, 2, 16)
    proc = ChunkedAttention(chunk, start=3, cache=cache, refresh=[True, False, True], stats=counts)
    model.set_processor(proc)
    rows = []
    model.to_k.register_forward_pre_hook(lambda m, args: rows.append(args[0].shape[1]))
    for data, ref in zip((x, y, z), baseline):
        torch.testing.assert_close(model(data, rope, mask), ref, atol=1e-5, rtol=1e-5)
    assert sum(rows) == 3 * 21 - 5 and max(rows) <= (chunk or 21)
    assert counts == {"refreshes": 2, "hits": 1}
    assert model.to_k.expanded is None and not model.to_k.reuse


def test_refmod_audio_video_keys():
    import numpy as np

    from ditjet.refmod import _key

    pipe = SimpleNamespace(
        pixel_mean=[1.0],
        pixel_std=[1.0],
        keyframe_encode_seed=2,
        vae_frames_per_chunk=17,
        vae_latents_per_chunk=5,
    )
    ref = SimpleNamespace(
        kind="video",
        frames=np.zeros((3, 8, 16, 3), dtype=np.uint8),
        audio=torch.ones(2, 8),
        has_audio=True,
    )
    before = _key(ref, pipe, 128)
    assert _key(ref, pipe, 256) != before
    ref.audio[0, 3] = 2.0
    after = _key(ref, pipe, 128)
    assert after != before
    ref.frames[1, 2, 3, 0] = 12
    assert _key(ref, pipe, 128) != after


def test_refmod_mixed_hits_keep_order_and_skip_models(tmp_path):
    import numpy as np
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    from ditjet.refmod import encode_references

    pipe = SimpleNamespace(
        pixel_mean=[1.0],
        pixel_std=[1.0],
        keyframe_encode_seed=2,
        vae_frames_per_chunk=17,
        vae_latents_per_chunk=5,
        _execution_device="cpu",
        vae_latent_channels=4,
        audio_latent_channels=8,
    )
    video = SimpleNamespace(
        kind="video",
        frames=np.zeros((22, 16, 16, 3), dtype=np.uint8),
        audio=torch.zeros(2, 8),
        has_audio=True,
        mark=1.0,
    )
    sound = SimpleNamespace(kind="audio", audio=torch.ones(2, 8), has_audio=True, mark=2.0)
    model = SimpleNamespace(
        enable_tiling=lambda **kw: None, encoder=nn.Identity(), quant_conv=nn.Identity()
    )
    calls = []

    def load(component):
        calls.append(component)
        return model if component == "vae" else nn.Identity()

    def encode(_, state):
        (ref,) = state.get("normalized_references")
        if ref.kind == "video":
            state.set("condition_latents", [torch.full((1, 4, 2, 1, 1), ref.mark)])
        state.set("audio_condition_latents", [torch.full((2, 8), ref.mark)])

    def run(refs, full=False):
        calls.clear()
        state = PipelineState()
        state.set("normalized_references", refs)
        stats = {}
        encode_references(
            pipe, encode, state, Options(refmod_cache=tmp_path, full_verify=full), load, stats
        )
        assert [t[0, 0].item() for t in state.get("audio_condition_latents")] == [
            r.mark for r in refs
        ]
        assert len(state.get("condition_latents")) == sum(r.kind == "video" for r in refs)
        return stats["refmod"]

    assert run([sound])["built"] == 1
    assert run([video, sound])["hits"] == 1
    assert run([sound, video])["hits"] == 2 and calls == []
    assert run([video, sound], full=True)["built"] == 2
    path = next(tmp_path.rglob("*.refmod"))
    path.chmod(0o644)
    with pytest.raises(ValueError, match="Unsafe"):
        run([video, sound])
