import copy

import pytest
import torch
from torch import nn

import ditjet.memory as mem
from ditjet import Options
from ditjet.models import cache_adaln, cache_prompt
from ditjet.quant import PackedLinear, pack6, quantize, unpack6


def test_packing_signed():
    q = torch.arange(-32, 32, dtype=torch.int8).view(4, 16)
    packed = pack6(q)
    assert packed.nbytes == 48
    assert torch.equal(q, unpack6(packed))


@pytest.mark.parametrize("mode,atol", [("fp8", 0.09), ("int8", 0.025), ("w6a8", 0.08)])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"),
            ],
        ),
    ],
)
def test_packed_linear(mode, atol, device):
    torch.manual_seed(12)
    layer = nn.Linear(64, 64)
    layer.weight.data[1, :].zero_()
    quant = PackedLinear(layer, mode, device).to(device)
    assert quant.packed.nbytes + quant.scale.nbytes < layer.weight.nbytes
    x = torch.randn(1, 3, 64, device=device)
    x[0, 0, :].zero_()
    torch.testing.assert_close(quant(x), layer.to(device)(x), atol=atol, rtol=0.02)


def test_plan():
    assert mem.plan_blocks([4] * 5, 20, True).slots == 0
    p = mem.plan_blocks([4] * 5, 12, True)
    assert (p.resident, p.swapped, p.slots) == (1, 4, 2)
    assert mem.plan_blocks([4] * 5, 7, True).slots == 1
    assert mem.plan_blocks([4] * 5, 12, False).resident == 2
    with pytest.raises(RuntimeError):
        mem.plan_blocks([4] * 5, 3, True)
    p = mem.plan_blocks([8, 8] + [4] * 8, 32, True)
    assert (p.resident, p.swapped, p.slot_bytes) == (4, 6, 4)
    assert p.slots == 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("prefetch,capacity", [(True, 2), (True, 3), (True, 5), (False, 3)])
@torch.inference_mode()
def test_repeated_swap(monkeypatch, prefetch, capacity):
    layers = nn.ModuleList(
        nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64)) for _ in range(6)
    )
    for layer in layers:
        quantize(layer, "int8", "cpu")
    ref = copy.deepcopy(layers).cuda()
    stats = {}
    size = mem.block_bytes(layers[0])
    opts = Options(prefetch=prefetch)
    monkeypatch.setattr(
        mem, "available_bytes", lambda: (opts.reserve_mib * 2**20 + size * capacity, 2**33)
    )
    with mem.stream_blocks(layers, torch.device("cuda"), opts, stats):
        for _ in range(3):
            x = torch.randn(8, 64, device="cuda")
            for a, b in zip(layers, ref):
                x = a(x)
                assert x.is_cuda
            y = torch.randn(12, 64, device="cuda")
            z = y
            for a, b in zip(layers, ref):
                y = a(y)
                z = b(z)
            torch.testing.assert_close(y, z)
    assert stats["plan"]["slots"] == (2 if prefetch else 1)
    assert stats["layers"][-1]["h2d_bytes"] == 6 * size
    assert stats["swap_h2d_bytes"] == stats["plan"]["swapped"] * 6 * size
    assert stats["resident_weight_bytes"] == stats["plan"]["resident"] * size
    assert stats["swap_h2d_ms"] > 0
    assert next(layers[-1].buffers()).device.type == "cpu"


@torch.inference_mode()
def test_cached_prompt_and_adaln_match_uncached():
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=32,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).eval()
    baseline = copy.deepcopy(model)
    plan = [(torch.tensor([1.0]), None), (torch.tensor([0.4, 0.8]), None)]
    cache_adaln(model, plan, torch.device("cpu"))
    prompt = torch.randn(1, 1, 32)
    cache_prompt(model, prompt, torch.device("cpu"), Options(), {})
    assert isinstance(model.token_refiner, nn.Identity)
    assert not hasattr(model.transformer_blocks[0].adaln_proj, "linear")
    for t, _ in plan:
        inputs = {
            "hidden_states": torch.randn(1, 3, 96),
            "audio_hidden_states": torch.randn(1, 2, 32),
            "encoder_hidden_states": prompt,
            "timestep": t,
            "timestep_indices": torch.arange(6) % len(t),
            "position_ids": torch.randn(6, 3),
            "token_tags": torch.tensor([1, 0, 0, 0, 2, 2]),
            "text_indices": torch.tensor([0]),
            "video_indices": torch.tensor([1, 2, 3]),
            "audio_indices": torch.tensor([4, 5]),
            "return_dict": False,
        }
        torch.testing.assert_close(model(**inputs), baseline(**inputs))
    with pytest.raises(RuntimeError, match="schedule mismatch"):
        model(**inputs)

    other = copy.deepcopy(baseline)
    cache_prompt(other, prompt, torch.device("cpu"), Options(), {})
    with pytest.raises(RuntimeError, match="Prompt changed"):
        other(**{**inputs, "encoder_hidden_states": prompt.clone()})


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dim,width,heads", [(128, 96, 56), (16, 12, 2)])
def test_exact_rope(dim, width, heads):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    from ditjet.kernels import rope_pair

    torch.manual_seed(5)
    q, k = torch.randn(2, 1, 123, heads, dim, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(123, width, device="cuda")
    cos, sin = a.cos(), a.sin()
    actual = rope_pair(q, k, cos, sin)
    for ref, result in zip((q, k), actual):
        assert torch.equal(result, _apply_rotary_emb(ref, cos, sin))
