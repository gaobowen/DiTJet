"""INT4 FFN selection, block residency and BF16 tensor-core paths."""

import copy
from itertools import product

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.engine import _prepare_blocks
from ditjet.memory import block_bytes, plan_joint, stream_blocks
from ditjet.models import ChunkedFF
from ditjet.quant import PackedLinear, pack4, unpack4


def test_mixed_reuses_only_compatible_packs(tmp_path):
    torch.manual_seed(27)
    source = nn.ModuleList()
    for _ in range(6):
        block = nn.Module()
        block.attn = nn.Linear(129, 32)
        block.ff = nn.Sequential(nn.Linear(129, 71), nn.Linear(71, 129))
        block.adaln_proj = nn.Linear(3, 11)
        source.append(block)

    def load(mode, edge=1, full=False):
        blocks = copy.deepcopy(source)
        stats = {}
        opts = Options(
            int8_cache=tmp_path,
            int4_edge_blocks=edge,
            quantization=mode,
            full_verify=full,
        )
        _prepare_blocks(blocks, mode, "cpu", None, "transformer_ref", opts, stats)
        return blocks, stats

    base, _ = load("int8")
    built, stats = load("mixed-int4")
    assert stats["int8_cache"]["hits"] == 2
    assert stats["mixed-int4_cache"]["built"] == 4
    assert stats["int4_ffn_blocks"] == [1, 2, 3, 4]
    x = torch.randn(1, 19, 129)
    for i, block in enumerate(built):
        assert block.attn.mode == "int8"
        assert torch.equal(block.attn(x), base[i].attn(x))
        assert isinstance(block.adaln_proj, nn.Linear)
        assert all(layer.mode == ("int8" if i in (0, 5) else "int4") for layer in block.ff)
    cached, stats = load("mixed-int4", 2)
    assert stats["int8_cache"]["hits"] == 4 and stats["mixed-int4_cache"]["hits"] == 2
    assert torch.equal(cached[1].ff(x), base[1].ff(x))
    assert torch.equal(cached[2].ff(x), built[2].ff(x))
    wrapped = ChunkedFF(cached[2].ff, chunk=7)
    torch.testing.assert_close(wrapped(x), built[2].ff(x))
    assert stats["mixed-int4_calls"]["int4_chunk_reuse"] == 4
    assert all(layer.expanded is None and not layer.reuse for layer in wrapped.ff)
    assert load("mixed-int4", full=True)[1]["mixed-int4_cache"]["built"] == 4
    with pytest.raises(ValueError, match="leaves no"):
        load("mixed-int4", 3)
    with pytest.raises(ValueError, match="nonnegative"):
        Options(int4_edge_blocks=-1)


def test_int4_fit_and_odd_tail():
    torch.manual_seed(12)
    x = torch.randn(80, 209)
    x[0].zero_()
    simple, fitted = (
        unpack4(*pack4(x, optimize=mode), x.size(1), x.dtype) for mode in (False, True)
    )
    assert (fitted - x).square().sum() < (simple - x).square().sum()
    assert fitted[0].count_nonzero() == 0


def test_joint_planner_admits_snapshots_and_reserves_staging():
    # Pin both heavy edge blocks, shrinking *both* slots from 10 to 4.
    plan = plan_joint([10, 4, 4, 4, 4, 10], 30, True, 2, 1)
    assert plan.resident_indices == (0, 5)
    assert plan.kv_blocks == 2 and plan.slot_bytes == 4
    assert plan_joint([10, 2, 2, 2], 14, True, 0, 0).slots == 2
    assert plan_joint([10, 10], 21, True, 2, 4).kv_blocks == 0
    assert plan_joint([10, 10], 24, True, 2, 4).kv_blocks == 1
    assert plan_joint([10] * 10, 45, True, 8, 7).kv_blocks == 2
    assert plan_joint([10] * 10, 45, False, 8, 7).slots == 1
    with pytest.raises(RuntimeError, match="VRAM"):
        plan_joint([10], 8, False, 1, 2)
    with pytest.raises(ValueError, match="KV"):
        plan_joint([10], 20, True, 2, 2)


def test_joint_planner_against_exhaustive_placements():
    for sizes in ([7, 3, 3, 3, 3, 7], [4] * 7, [2, 8, 2, 8, 2]):
        for budget in range(max(sizes), sum(sizes) + 5):
            p = plan_joint(sizes, budget, True, 4, 2)
            assert p.budget == budget
            assert p.swapped + p.resident == len(sizes)
            feasible = []
            for mask in product((False, True), repeat=len(sizes)):
                swapped = [s for s, keep in zip(sizes, mask) if not keep]
                held = sum(sizes) - sum(swapped)
                free = budget - held - p.slots * max(swapped, default=0)
                if free >= 0 and (not swapped or p.slots):
                    feasible.append((min(free // 2, 4), held))
            floor = max(held for _, held in feasible) - min(sizes)
            retained = sum(sizes[i] for i in p.resident_indices)
            assert retained + p.slots * p.slot_bytes + p.kv_bytes <= budget
            assert (p.kv_blocks, retained) == max(item for item in feasible if item[1] >= floor)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["int8", "int4"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 64, 33),
        (31, 129, 99),
        (65, 192, 128),
        (641, 256, 385),
        (63, 4096, 513),
        (32, 5376, 7168),
    ],
)
@torch.inference_mode()
def test_packed_gemm(mode, shape):
    m, k, n = shape
    torch.manual_seed(92)
    linear = nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    linear.weight[1].zero_()
    layer = PackedLinear(linear, mode, "cuda", kernel="torch").cuda()
    x = torch.randn(1, m, k * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
    expected = layer(x)
    layer.kernel = "gemm"
    got = layer(x)
    assert layer.counters["int4_gemm" if mode == "int4" else "gemm"] == 1
    torch.testing.assert_close(got, expected, atol=0.015, rtol=0.015)
    assert got[..., 1].count_nonzero() == 0
    layer.kernel = "fused"
    assert torch.equal(layer(x), expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize(
    "modes", [("int8", "int4", "int4", "int4", "int8"), ("int4", "int8", "int4", "int8", "int4")]
)
@torch.inference_mode()
def test_sparse_residency_repeated_calls(prefetch, modes):
    blocks = nn.ModuleList(PackedLinear(nn.Linear(256, 256), m, "cpu") for m in modes)
    reference = copy.deepcopy(blocks).cuda()
    sizes = [block_bytes(b) for b in blocks]
    budget = 2 * max(sizes) + (2 if prefetch else 1) * min(sizes)
    placement = plan_joint(sizes, budget, prefetch, 0, 0)
    assert placement.resident_indices == tuple(i for i, mode in enumerate(modes) if mode == "int8")
    stats = {}
    with stream_blocks(
        blocks, torch.device("cuda"), Options(prefetch=prefetch), stats, placement=placement
    ):
        for _ in range(4):
            a = b = torch.randn(3, 256, device="cuda")
            for layer, expected in zip(blocks, reference):
                a, b = layer(a), expected(b)
            torch.testing.assert_close(a, b)
    assert stats["swap_h2d_bytes"] == 4 * sum(
        size for size, mode in zip(sizes, modes) if mode == "int4"
    )

    if prefetch:
        assert stats["resident_upload"]["bytes"] == stats["resident_weight_bytes"]
    else:
        assert "resident_upload" not in stats
