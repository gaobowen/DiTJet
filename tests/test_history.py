"""Demand prediction, compressed activation lifetime and safe prefetch boundaries."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.history import ActivationCache, encoded_bytes, forecast
from ditjet.tokens import active_rows, allocate_context


def test_policy_and_legacy_profiles():
    opts = Options(sampler="res20", feature_threshold=0.12, motion_guard=True, token_recompute=True)
    assert opts.token_history == "int8"
    with pytest.raises(ValueError, match="token_recompute"):
        Options(token_history="int8")
    settings = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["settings"]
    before = {
        "options": {"motion_guard": True, "feature_threshold": 0.12, "token_recompute": True},
        "prompt": "",
        "workflow": "t2va",
        "hardware": {},
        "revision": "same",
    }
    after = before | {"options": before["options"] | {"token_history": "int8"}}
    assert settings(before) != settings(after)
    assert settings(before, history=True) == settings(after, history=True)
    after["options"]["feature_threshold"] = 0.14
    assert settings(before, history=True) != settings(after, history=True)
    with pytest.raises(ValueError, match="independently"):
        settings(before, tokens=True, history=True)


def test_legacy_and_compact_storage():
    state = {"token_tags": torch.arange(17), "references": [object(), object()]}
    stats = {}
    video = torch.arange(4, 17)
    for mode in ("int8", "bf16"):
        ctx = allocate_context(
            [],
            (8, 20, 34, 46),
            video,
            torch.ones(2, dtype=torch.bfloat16),
            128,
            SimpleNamespace(token_history=mode),
            stats,
            state,
        )
        assert ctx.prefix == 4 and ctx.report["multi_reference"]
        assert ctx.report["codec"] == mode
        assert ctx.report["bytes"] == (14 * 13 * 130 if mode == "int8" else 38 * 13 * 256)
    with pytest.raises(ValueError, match="whole"):
        encoded_bytes(127)


def test_demand_follows_drift_and_protects_initial_layout():
    guard = SimpleNamespace(
        motion={}, grid=(5, 4, 3), scheduler=SimpleNamespace(previous=torch.ones(60, 8))
    )
    groups = [
        SimpleNamespace(guard=guard, stats={"decisions": {}}, threshold=0.12, layers=[None] * 3)
        for _ in range(3)
    ]
    assert forecast(groups, 6, False) == 2
    assert forecast(groups, 6, True) is None
    guard.motion["6"] = {"risk": 0.6}
    for g in groups:
        g.stats["decisions"]["6"] = {"local_l1": 0.01, "upstream_floor": 0.0, "reason": "reuse"}
    assert forecast(groups, 8, False) is None
    groups[0].stats["decisions"]["6"]["local_l1"] = 0.1
    assert forecast(groups, 8, False) == 0
    assert forecast(groups, 8, True) is None
    groups[-1].stats["decisions"]["6"]["upstream_floor"] = 0.07
    report = {"multi_reference": True}
    h = ActivationCache(torch.empty(3, 130, dtype=torch.uint8), report)
    h.plan(groups, 8)
    assert h.matches(2, 8) and not h.matches(0, 8) and not h.matches(2, 6)
    groups[-1].stats["decisions"]["6"]["upstream_floor"] = 0
    h.plan(groups, 10)
    assert not h.matches(2, 8) and not h.matches(2, 10)
    assert report["planned_groups"] == {"8": 2, "10": None}


def test_multi_reference_halo_preserves_temporal_support():
    hot = torch.tensor([2 * 49 + 24])
    previous = torch.ones(245, 4)
    current = previous.clone()
    current[hot] += 1
    small = set(active_rows((5, 7, 7), hot, current, previous).tolist())
    wide = set(active_rows((5, 7, 7), hot, current, previous, wide=True).tolist())
    assert small < wide
    assert 49 + 22 in wide and 22 not in wide


@torch.inference_mode()
def roundtrip(device, pin, prefix=0):
    shape = (3, encoded_bytes(13 * 128))
    buffer = torch.empty(shape, device="cpu" if pin else device, dtype=torch.uint8, pin_memory=pin)
    report = {"h2d_bytes": 0, "d2h_bytes": 0}
    cache = ActivationCache(buffer, report)
    cache.stop = 3
    if prefix:
        assert cache.promote(prefix * shape[1] + 10) == prefix * shape[1]
        assert cache.promote(buffer.nbytes) == 0
        assert report["storage"] == "hybrid"
    # Test the final partial Triton tile, zeros, outliers and overwritten snapshots.
    for n in range(3):
        x = torch.randn(3, 13, 128, device=device, dtype=torch.bfloat16)
        x[:, 0] = 0
        x[:, 2, 0] = 100
        x[:, 3] = 0.001
        x[:, 4, 0] = -9
        for i in range(3):
            cache.capture(i, x[i])
        if n == 0:
            continue
        restored = torch.empty_like(x)
        for i in range(3):
            cache.restore(i, restored[i])
        assert torch.equal(restored[:, 0], x[:, 0])
        peaks = x.float().abs().amax(-1)
        err = (restored.float() - x.float()).abs().amax(-1)
        assert (err <= peaks * 0.0081).all()
    assert report["saved_layers"] == 9
    remaining = (3 - prefix) * shape[1] if pin else 0
    assert report["h2d_bytes"] == 2 * remaining
    assert report["d2h_bytes"] == 3 * remaining
    assert report["prefix_captures"] == 3 * prefix
    assert report["prefix_replays"] == 2 * prefix
    assert report["prefetched_layers"] == (2 * (3 - max(1, prefix)) if pin else 0)


def test_cpu_codec():
    roundtrip("cpu", False)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("pin,prefix", [(True, 0), (False, 0), (True, 1), (True, 2), (True, 3)])
def test_cuda_codec(pin, prefix):
    roundtrip("cuda", pin, prefix)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
@pytest.mark.parametrize("resident", [(0, 1, 7), (3, 5, 7)])
def test_preload_crosses_only_guaranteed_dense_boundaries(resident):
    from ditjet.memory import Plan, block_bytes, stream_blocks

    layers = nn.ModuleList(nn.Linear(32, 32, bias=False) for _ in range(8))
    weights = [layer.weight.detach().clone().cuda() for layer in layers]
    size = block_bytes(layers[0])
    plan = Plan(3, 5, 2, size, size * 5, resident)
    stats = {"features": {"conditional_steps": [2, 4, 6]}}
    schedule = [(), (2, 3), (), (4, 5, 6), (), (2, 3, 4, 5, 6), ()]
    with stream_blocks(
        layers, torch.device("cuda"), Options(), stats, placement=plan, reuse_span=(2, 4, 7)
    ):
        for omitted in schedule:
            x = y = torch.randn(32, 32, device="cuda")
            for i, layer in enumerate(layers):
                if i not in omitted:
                    x = layer(x)
                    y = nn.functional.linear(y, weights[i])
            torch.testing.assert_close(x, y)
    assert stats["cross_group_prefetches"] == 8
    for i, layer in enumerate(stats["layers"]):
        assert layer["h2d_bytes"] == (
            0 if i in resident else size * sum(i not in o for o in schedule)
        )


@torch.inference_mode()
def test_compact_replay_has_no_cross_group_or_cross_step_reads():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    from ditjet.attention import ChunkedAttention
    from ditjet.features import GuardedRanges, ResidualRange
    from ditjet.tokens import TokenContext

    class Gate:
        grid = (4, 5, 6)
        active = torch.tensor([0])

        def __init__(self):
            self.motion = {}

        scheduler = SimpleNamespace(previous=torch.ones(120, 4))

        def sample(self, x):
            return x[0, 3:, ::64]

        def decide(self, depth, step, threshold, distance, video, previous, stats):
            self.motion[str(step)] = {"risk": 0.1}
            stats["decisions"][str(step)] = {
                "reason": "local",
                "local_l1": 0.01,
                "upstream_floor": 0.0,
            }
            return False

    report = {
        "rows": 123,
        "query_rows": 0,
        "saved_query_rows": 0,
        "partial_calls": 0,
        "multi_reference": False,
    }
    ctx = TokenContext(
        torch.empty(1, encoded_bytes(120 * 128), dtype=torch.uint8), 3, report, compact=True
    )
    gate = Gate()
    ranges = []
    x = torch.randn(1, 123, 128)
    args = (torch.randn(2, 128), torch.arange(123) % 2, None)
    for depth in range(3):
        block = MiniMaxH3TransformerBlock(128, 2, 32, 256, 128, 1e-6, 1e-5)
        block.attn.set_processor(ChunkedAttention(0))
        g = ResidualRange(
            [block],
            torch.empty_like(x),
            [torch.arange(123)],
            [1, 3],
            0.12,
            {},
            guard=gate,
            depth=depth,
        )
        g.history = ctx
        ranges.append(g)
    stack = GuardedRanges(ranges, {"first": 0, "stop": 3})
    for _ in range(4):
        assert torch.isfinite(stack(x, *args)).all()
    assert report["planned_groups"] == {"2": 2, "4": None}
    assert report["saved_layers"] == report["partial_calls"] == 1
    assert report["dense_fallbacks"] == 5
    assert "query_rows" in ranges[2].stats["decisions"]["2"]
    assert ranges[2].stats["decisions"]["4"]["fallback"] == "history not scheduled"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_pipelined_modulation_has_exact_cached_values():
    import copy

    from diffusers import MiniMaxH3Transformer3DModel

    from ditjet.models import cache_adaln

    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=5,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=32,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).eval()
    old = copy.deepcopy(model)
    device = torch.device("cuda")
    plan = [(torch.tensor([1.0]), None), (torch.tensor([0.3, 0.4, 0.7]), None)]
    stats = {}
    saved = cache_adaln(model, plan, device, options=Options(), report=stats)
    assert cache_adaln(old, plan, device) == saved
    assert stats["plan"]["slots"] == 2 and len(stats["layers"]) == 5
    assert all(s["calls"] == 1 and s["h2d_bytes"] == s["weight_bytes"] for s in stats["layers"])
    for t, _ in plan:
        for net in (model, old):
            for hook in net._forward_pre_hooks.values():
                hook(net, (), {"timestep": t})
        for a, b in zip(model.transformer_blocks, old.transformer_blocks, strict=True):
            assert all(
                torch.equal(x, y)
                for x, y in zip(a.adaln_proj(None), b.adaln_proj(None), strict=True)
            )
