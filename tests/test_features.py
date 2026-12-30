"""RES 20 reuse scheduling, conditional streaming, and H3 projection fusions."""

import copy

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.features import _eligible_steps, _probes, prepare_reuse, reuse_blocks
from ditjet.memory import Plan, block_bytes, stream_blocks
from ditjet.models import ChunkedFF
from ditjet.quant import PackedLinear, quantize


class Add(nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = amount
        self.calls = 0
        self.norm1 = nn.RMSNorm(32)

    def forward(self, x, scale):
        self.calls += 1
        return x + scale * self.amount


def state():
    return {
        "video_indices": torch.tensor([2, 3, 4]),
        "audio_indices": torch.tensor([5, 6]),
        "num_condition_video_rows": 1,
        "num_condition_audio_rows": 1,
        "token_tags": torch.zeros(7),
        "prompt_embeds": torch.ones(1, 2, 32),
        "row_timestep_plan": [
            (torch.tensor([1.0, step / 20]), torch.tensor([1, 1, 0, 1, 1, 0, 1]))
            for step in range(20)
        ],
    }


def test_reuse_guards():
    for values in (
        {"feature_threshold": 0.1},
        {"feature_threshold": float("nan"), "sampler": "res20"},
        {"fast_ffn": True, "denoiser": "h3-convrot"},
        {"fast_attention": True, "denoiser": "h3-convrot"},
    ):
        with pytest.raises(ValueError):
            Options(**values)
    data = state()
    assert [r.tolist() for r in _probes(data)] == [[3, 4], [6]]
    plan = data["row_timestep_plan"]
    assert _eligible_steps(data, plan) == [5, 7, 9, 11, 13]
    plan[7][0][0] = 0.9
    assert _eligible_steps(data, plan) == [5, 9, 11, 13]


@torch.inference_mode()
def test_reuses_delta_not_old_output_and_refreshes_after_drift():
    opts = Options(sampler="res20", feature_threshold=0.1, ref_kv_blocks=9)
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList(
        [Add(0) for _ in range(9)] + [Add(1), Add(2)] + [Add(0) for _ in range(4)]
    )
    original = model.transformer_blocks
    stats = {}
    data = state()
    reuse = prepare_reuse(model, data, opts, stats)
    with reuse_blocks(model, reuse):
        for step in range(22):
            x = torch.full((1, 7, 32), 1.0 + step * 0.001)
            if step == 5:
                x[:, :3] += 8  # prompt/reference drift does not mask or trigger the target gate
            if step == 7:
                x[:, 6] *= 2  # audio
            if step == 9:
                x[:, 4] *= 3  # video
            y = x
            for layer in model.transformer_blocks:
                y = layer(y, step)
            expected = x + 3 * (step - 1 if step in (5, 11, 13) else step)
            torch.testing.assert_close(y, expected)
    assert model.transformer_blocks is original
    assert stats["features"]["hit_steps"] == [6, 12, 14]
    assert stats["features"]["refreshes"] == 5
    assert [layer.calls for layer in original] == [22] * 9 + [19, 19] + [22] * 4
    with pytest.raises(ValueError), reuse_blocks(model, prepare_reuse(model, data, opts, {})):
        model.transformer_blocks[9](torch.ones(1, 8, 32), 1)
    assert model.transformer_blocks is original


def test_packed_projection_into():
    x = torch.randn(1, 16, 128)
    for mode in ("int8", "int4"):
        layer = PackedLinear(nn.Linear(128, 64, bias=False), mode, "cpu")
        out = torch.empty(1, 16, 64)
        with torch.inference_mode():
            assert layer.project_into(x, out) is out
            assert torch.equal(out, layer(x))
        with pytest.raises(ValueError):
            layer.project_into(x, out[:, :3])


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("resident", [(), (0, 1, 5, 6), (0, 2, 4), (2, 6)])
@pytest.mark.parametrize("prefetch", [False, True])
@torch.inference_mode()
def test_conditional_swap_never_prefetches_skipped_layers(resident, prefetch):
    layers = nn.ModuleList(nn.Linear(32, 32) for _ in range(7))
    expected = copy.deepcopy(layers).cuda()
    size = block_bytes(layers[0])
    plan = Plan(len(resident), 7 - len(resident), 1 + int(prefetch), size, 20 * size, resident)
    stats = {}
    opts = Options(prefetch=prefetch)
    with stream_blocks(
        layers, torch.device("cuda"), opts, stats, placement=plan, reuse_span=(2, 5)
    ):
        for hit in (False, True, False, True):
            a = b = torch.randn(7, 32, device="cuda")
            for i, layer in enumerate(layers):
                if not hit or i < 2 or i >= 5:
                    a, b = layer(a), expected[i](b)
            torch.testing.assert_close(a, b)
    for i, layer in enumerate(stats["layers"]):
        calls = 2 if 2 <= i < 5 else 4
        assert layer["calls"] == calls
        assert layer["h2d_bytes"] == (0 if i in resident else calls * size)


@pytest.mark.cuda
@cuda
@torch.inference_mode()
def test_fused_operators_with_tails():
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    from ditjet.kernels import norm_rope, swiglu

    torch.manual_seed(1)
    packed = torch.randn(1, 17, 258, device="cuda", dtype=torch.bfloat16)
    v, g = packed.chunk(2, -1)
    torch.testing.assert_close(
        swiglu(packed), v * torch.nn.functional.silu(g), atol=0.01, rtol=0.01
    )
    x = torch.randn(1, 17, 11, 128, device="cuda", dtype=torch.bfloat16)
    norm = nn.RMSNorm(128, eps=1e-5, device="cuda", dtype=torch.bfloat16)
    norm.weight.uniform_(0.5, 1.5)
    angle = torch.randn(17, 48, device="cuda").repeat(1, 2)
    expected = _apply_rotary_emb(norm(x), angle.cos(), angle.sin())
    dst = torch.empty_like(x)
    assert norm_rope(x, norm, angle.cos(), angle.sin(), dst) is dst
    torch.testing.assert_close(dst, expected, atol=0.035, rtol=0.02)


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("mode", ["int4", "int8"])
@torch.inference_mode()
def test_fast_ffn_expansion_lifetime(mode):
    from diffusers.models.attention import FeedForward

    ff = FeedForward(128, inner_dim=256, activation_fn="swiglu", bias=False).bfloat16().eval()
    quantize(ff, mode, "cuda")
    ff.cuda()
    x = torch.randn(1, 333, 128, device="cuda", dtype=torch.bfloat16)
    stats = {}
    result = ChunkedFF(ff, 128, fast_stats=stats)(x)
    assert stats["fused_chunks"] == 3
    assert all(
        m.expanded is None and not m.reuse for m in ff.modules() if isinstance(m, PackedLinear)
    )
    torch.testing.assert_close(result, ChunkedFF(ff, 128)(x), atol=0.008, rtol=0.03)


@pytest.mark.cuda
@cuda
@torch.inference_mode()
def test_fused_attention_keeps_full_keys_and_refreshes():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

    from ditjet.attention import ChunkedAttention

    a = MiniMaxH3Attention(128, 2, 128).bfloat16().eval()
    quantize(a, "int8", "cuda")
    a.cuda()
    x = torch.randn(1, 203, 128, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(203, 48, device="cuda").repeat(1, 2)
    rope = angle.cos(), angle.sin()
    base = ChunkedAttention(96)(a, x, rope)
    stats = {}
    cache = x.new_empty(2, 1, 37, 2, 128)
    counts = {"hits": 0, "refreshes": 0}
    proc = ChunkedAttention(
        96, start=23, cache=cache, refresh=[True, False], stats=counts, fast_stats=stats
    )
    for _ in range(2):
        torch.testing.assert_close(proc(a, x, rope), base, atol=0.025, rtol=0.03)
    assert counts == {"hits": 1, "refreshes": 1} and stats["norm_rope"] > 0
