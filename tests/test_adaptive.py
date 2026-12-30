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
