"""H3 profile limits, independent lifetimes of weights and activations, and chunk plans."""

import copy
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ditjet import Options, cli
from ditjet.adaptive import chunks, expansion_plan, free_bytes, history_fits
from ditjet.config import MIB
from ditjet.memory import Plan, allocator_limit, block_bytes, stream_blocks
from ditjet.quant import PackedLinear
from ditjet.transport import compact_block


def test_profiles_and_cli(monkeypatch, tmp_path):
    assert Options().vram_mib == 7168
    assert Options(vram_profile="7g").vram_mib == 6528
    assert Options(vram_profile="14g").vram_mib == 13696
    assert Options(vram_profile="open").vram_mib is None
    with pytest.raises(ValueError, match="profile"):
        Options(vram_profile="14g", vram_mib=7168)
    with pytest.raises(ValueError, match="profile"):
        Options(vram_profile="12g")
    calls = []
    monkeypatch.setattr(cli, "generate", lambda **kwargs: calls.append(kwargs["options"]))
    argv = [
        "generate",
        "--prompt",
        "hello",
        "--sampler",
        "res20",
        "--output",
        str(tmp_path / "out.mp4"),
        "--vram-profile",
        "14g",
    ]
    cli.main(argv)
    assert calls[0].vram_mib == 13696 and calls[0].adaptive
    with pytest.raises(SystemExit):
        cli.main([*argv, "--vram-mib", "8500"])
    assert not Options(vram_profile="14g").adaptive


@pytest.mark.parametrize("previous", [0.1, 1.0])
def test_restore_allocator_even_on_failure(monkeypatch, previous):
    values = [previous]
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=40960 * MIB)
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: values[-1])
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda fraction, _: values.append(fraction)
    )
    with (
        pytest.raises(RuntimeError, match="abort"),
        allocator_limit(Options(vram_profile="14g"), 0),
    ):
        assert values[-1] == min(previous, 13696 / 40960)
        raise RuntimeError("abort")
    assert values[-1] == previous
    with allocator_limit(Options(vram_profile="open"), 0):
        assert values[-1] == previous


def test_history_protects_kv_and_streaming():
    sizes = [250] * 50
    assert history_fits(sizes, 11500, 389, 200, True)
    assert not history_fits(sizes, 4500, 389, 200, True)
    assert not history_fits(sizes, 11500, 389, 2100, True)
    assert not history_fits(sizes, 12800, 389, 200, True)
    assert history_fits(sizes, 13100, 389, 200, True)
    assert not history_fits([250, 250], 499, 16, 0, True)


def test_chunk_geometry_and_ceiling():
    def shape(budget, rows=7670, limit=0):
        return chunks(rows, 5376, 7168, 14336, 1536 * MIB, budget * MIB, limit)

    assert shape(4450) == (4096, 3072)
    assert shape(11300) == (7670, 4096)
    assert chunks(7670, 5376, 7168, 14336, 1536 * MIB, 11300 * MIB, streaming=True) == (7670, 3072)
    assert shape(11300, limit=3000) == (3000, 4096)
    assert shape(11300, rows=512) == (512, 512)
    assert shape(11300, rows=18000)[1] < 4096
    assert shape(11300, rows=32000) == (256, 256)


def example():
    torch.manual_seed(10)
    block = nn.Sequential(
        PackedLinear(nn.Linear(512, 512), "int8", "cpu", kernel="fused"),
        PackedLinear(nn.Linear(512, 512), "int4", "cpu", kernel="fused"),
    )
    return nn.ModuleList([copy.deepcopy(block) for _ in range(5)])


def test_only_residents_and_actual_growth_fit():
    blocks = example()
    sizes = [block_bytes(block) for block in blocks]
    selected, growth = expansion_plan(blocks, {1, 4}, 300000, (1, 3))
    assert selected == {4: [blocks[4][0]]}
    assert growth == 2 * 512 * 512 - blocks[4][0].packed.nbytes - blocks[4][0].scale.nbytes
    assert expansion_plan(blocks, {4}, growth - 1, None) == ({}, 0)
    plan = Plan(2, 3, 2, sizes[0], sum(sizes), (1, 4), 3, 300)
    assert free_bytes(plan, sizes) == sizes[0] - 300
    for layer in blocks[4]:
        layer.kernel = "gemm"
    assert expansion_plan(blocks, {4}, 2**30, None) == ({}, 0)


def test_matched_comparison_respects_profile_effective_limits():
    settings = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["settings"]
    source = {
        "workflow": "t2va",
        "prompt": "x",
        "revision": "test",
        "hardware": {},
        "stages": {"denoise.denoise": {"plan": {"kv_blocks": 8}}},
        "options": {"denoiser": "h3", "sampler": "res20", "vram_mib": 13696, "qkv_chunk": 4096},
    }
    candidate = source | {"options": source["options"] | {"vram_profile": "14g", "qkv_chunk": 0}}
    assert settings(source) != settings(candidate)
    assert settings(source, adaptive=True) == settings(candidate, adaptive=True)
    for key, value in (("vram_mib", 6528), ("int8_kernel", "torch"), ("detail_guard", True)):
        wrong = candidate | {"options": candidate["options"] | {key: value}}
        assert settings(source, adaptive=True) != settings(wrong, adaptive=True)
    wrong = candidate | {"stages": {"denoise.denoise": {"plan": {"kv_blocks": 7}}}}
    assert settings(source, adaptive=True) != settings(wrong, adaptive=True)
    with pytest.raises(ValueError, match="independently"):
        settings(source, adaptive=True, transport=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("extra,pinned", [(300000, False), (3000000, False), (300000, True)])
@torch.inference_mode()
def test_resident_and_swapped_roundtrip(extra, pinned):
    blocks = example()
    for layer in blocks:
        compact_block(layer, "cpu")
    ref = copy.deepcopy(blocks).cuda()
    sizes = [block_bytes(b) for b in blocks]
    plan = Plan(2, 3, 2, max(sizes), sizes[0] + sizes[4] + 2 * max(sizes) + extra, (0, 4))
    stats = {"adaptive": {}}
    if pinned:
        stats["features"] = {
            "input_bytes": 90000,
            "tokens": {"storage": "pinned", "staging_bytes": 40000},
        }

    opts = Options(sampler="res20", vram_profile="14g")
    with stream_blocks(blocks, torch.device("cuda"), opts, stats, placement=plan):
        info = stats["adaptive"]
        count = 0 if pinned else 1 if extra == 300000 else 4
        assert info["expanded_projections"] == count
        assert info["resident_device_bytes"] == sum(block_bytes(blocks[i]) for i in [0, 4])
        assert info["expansion_growth_bytes"] <= extra
        if pinned:
            assert blocks[0][0].packed.is_cuda and blocks[0][0].resident_weight is None
        else:
            assert blocks[0][0].packed is None and blocks[0][0].resident_weight.is_cuda
        for _ in range(3):
            x = torch.randn(1, 125, 512, device="cuda", dtype=torch.bfloat16)
            for layer, direct in zip(blocks, ref, strict=True):
                assert torch.equal(layer(x), direct(x))
                for mod in layer:
                    assert mod.expanded is None
            assert blocks[1][0].resident_weight is None and blocks[1][0].packed.device.type == "cpu"
    assert blocks[0][0].counters.get("resident", 0) == (0 if pinned else 3)
    assert info["saved_expansions"] == count * 2
    assert stats["swap_h2d_bytes"] == 3 * sum(sizes[1:4])


def test_failed_expansion_is_atomic(monkeypatch):
    from ditjet.adaptive import expand_resident

    block = example()[0]
    before = dict(block.named_buffers())

    def expand(layer):
        if layer.mode == "int4":
            raise RuntimeError("expansion failed")
        return torch.empty(512, 512, dtype=torch.bfloat16)

    monkeypatch.setattr(PackedLinear, "expand_bf16", expand)
    with pytest.raises(RuntimeError, match="expansion failed"):
        expand_resident(block, list(block))
    assert dict(block.named_buffers()) == before
    assert all(layer.resident_weight is None for layer in block)


def test_ffn_tail_respects_original_reductions():
    from ditjet.adaptive import ffn_splits

    assert ffn_splits(6739, 4096) == (3072, 3072, 595)
    assert ffn_splits(7670, 4096) == (4096, 3072, 502)
    assert ffn_splits(1930, 3072) == (1024, 906)
    assert ffn_splits(3485, 3072) == (3072, 413)
    for cap in (256, 512, 1024, 3072, 4096, 6144):
        for rows in range(1, 24000, 117):
            sizes = ffn_splits(rows, cap)
            assert sum(sizes) == rows and max(sizes) <= cap
            if cap >= 1024:
                assert all(s in (1024, 3072, 4096, 6144) for s in sizes[:-1])
                assert sizes[-1] == rows % 1024 or sizes[-1] % 1024 == 0


@pytest.mark.parametrize("expandable", [True, False, None])
def test_allocator_margin(monkeypatch, expandable):
    from ditjet.adaptive import allocator_margin

    details = {} if expandable is None else {"expandable_segments": expandable}
    monkeypatch.setattr(torch.cuda.memory, "_snapshot", lambda: {"allocator_settings": details})
    assert allocator_margin() == (0 if expandable else 256 * MIB)


def test_partitioned_pipeline_accounts_for_both_maxima_and_respects_kv():
    from ditjet.adaptive import pipeline_plan
    from ditjet.memory import plan_compact

    front = [55, 44, 38, 42, 43, 40, 42, 47, 35, 55]
    ff = [45, 51, 40, 36, 30, 42, 37, 60, 65, 45]
    sizes = [a + b for a, b in zip(front, ff, strict=True)]
    span = (2, 8)
    savings = 0

    def benefit(plan):
        return sum(sizes[i] * (15 if 2 <= i < 8 else 20) for i in plan.resident_indices)

    for budget in range(max(sizes), sum(sizes) + 100, 5):
        base = plan_compact(sizes, budget, True, 3, 10, span)
        plan = pipeline_plan(sizes, ff, base, span)
        assert (plan.kv_blocks, plan.kv_bytes) == (base.kv_blocks, base.kv_bytes)
        assert free_bytes(plan, sizes) >= 0 and benefit(plan) >= benefit(base)
        if plan.ff_bytes:
            assert plan.slots == 1
            for i in set(range(len(sizes))) - set(plan.resident_indices):
                assert front[i] <= plan.slot_bytes - plan.ff_bytes
                assert ff[i] <= plan.ff_bytes
            savings += benefit(plan) - benefit(base)
    assert savings > 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
@pytest.mark.parametrize("resident", [(0, 1, 7), (3, 5, 7)])
def test_pipeline_handles_skipped_groups_and_rotating_staging(resident):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(64, 32)
            self.ff = nn.Linear(32, 64, bias=False)

        def forward(self, x):
            return x + self.ff(self.head(x))

    layers = nn.ModuleList(Layer() for _ in range(8))
    reference = copy.deepcopy(layers).cuda()
    size = block_bytes(layers[0])
    plan = Plan(3, 5, 1, size, 4 * size, resident, ff_bytes=block_bytes(layers[0].ff))
    stats = {"adaptive": {}, "features": {"conditional_steps": [2, 4, 6]}}
    schedule = [(), (2, 3), (), (4, 5, 6), (), (2, 3, 4, 5, 6), ()]
    with stream_blocks(
        layers, torch.device("cuda"), Options(), stats, placement=plan, reuse_span=(2, 4, 7)
    ):
        for omitted in schedule:
            x = y = torch.randn(64, 64, device="cuda")
            for i, layer in enumerate(layers):
                if i not in omitted:
                    x = layer(x)
                    y = reference[i](y)
            assert torch.equal(x, y)
    assert stats["adaptive"]["weight_staging_bytes"] == 2 * size
    for i, info in enumerate(stats["layers"]):
        assert info["h2d_bytes"] == (
            0 if i in resident else size * sum(i not in skips for skips in schedule)
        )
        assert all(p.is_cuda == (i in resident) for p in layers[i].parameters())
        assert not layers[i].ff._forward_pre_hooks


def test_joint_traffic_counts_packed_upload_and_both_history_directions_once():
    traffic = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["joint_traffic"]
    assert traffic({}) is None
    denoise = {
        "resident_weight_bytes": 100,
        "adaptive": {"resident_device_bytes": 125},
        "swap_h2d_bytes": 250,
        "features": {"tokens": {"h2d_bytes": 30, "d2h_bytes": 40}},
    }
    assert traffic(denoise)["total_bytes"] == 420
    del denoise["features"]
    assert traffic(denoise)["total_bytes"] == 350
