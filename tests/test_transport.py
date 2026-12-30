"""BF16 invariance and placement for compact DiT weight transfers."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.engine import _prepare_blocks
from ditjet.memory import plan_compact
from ditjet.motion import MotionGuard, concentrated
from ditjet.transport import _boundaries, pack_codes, pack_scales, scale_table, unpack_codes


def test_seven_bit_escapes_and_fallback():
    q = torch.zeros(9, 512, dtype=torch.int8)
    q[0, :256] = torch.arange(-128, 128, dtype=torch.int8)
    q[1::2, -1] = -128
    q[4, 0] = 127
    packed = pack_codes(q)
    assert packed.dtype == torch.uint8 and packed.numel() < q.numel()
    assert torch.equal(unpack_codes(packed, q.shape), q)
    assert pack_codes(q[:, :-1]).dtype == torch.int8
    assert pack_codes(torch.full_like(q, -64)).dtype == torch.int8
    q.zero_()
    assert torch.equal(unpack_codes(pack_codes(q), q.shape), q)


def test_all_bf16_rounding_boundaries():
    boundaries = _boundaries()
    assert len(boundaries) == 512
    values = torch.cat([boundaries + i for i in (-1, 0, 1)]).view(torch.float32)
    values = torch.cat([values * 2.0**e for e in (-60, -12, 0, 60)])
    codes = pack_scales(values)
    assert codes.dtype == torch.int16
    scales = scale_table("cpu")[codes.int() + 32768]
    for q in range(-7, 8):
        assert torch.equal((q * values).bfloat16(), (q * scales).bfloat16())
    assert pack_scales(torch.zeros(4)).dtype == torch.float32


def test_unequal_weights_plan_preserves_kv_and_slots():
    sizes = [48, 49, 33, 31, 29, 32, 47, 52]
    for budget in range(52, 360, 7):
        plan = plan_compact(sizes, budget, True, 3, 4, (2, 6))
        resident = plan.resident_indices
        assert len(resident) == plan.resident
        assert (
            sum(sizes[i] for i in resident) + plan.slots * plan.slot_bytes + plan.kv_bytes <= budget
        )
        assert all(s <= plan.slot_bytes for i, s in enumerate(sizes) if i not in resident)
    plan = plan_compact(sizes, 278, True, 3, 4, (2, 6))
    assert plan.kv_blocks == 3 and plan.resident_indices == (0, 1, 6, 7)
    assert plan.slot_bytes == 33


def test_transport_cache_isolated_and_reused(tmp_path):
    torch.manual_seed(7)
    block = nn.Module()
    block.attn = nn.Linear(512, 64, bias=False)
    block.ff = nn.Sequential(nn.Linear(512, 64, bias=False))
    block.attn.weight.data.normal_()

    def get(compact):
        layers = nn.ModuleList([copy.deepcopy(block)])
        opts = Options(
            quantization="mixed-int4",
            int4_edge_blocks=0,
            int8_cache=tmp_path,
            compact_weights=compact,
        )
        stats = {}
        _prepare_blocks(layers, opts.quantization, "cpu", None, "transformer_ref", opts, stats)
        return layers[0], stats["mixed-int4_cache"]

    orig, _ = get(False)
    loaded, built = get(True)
    assert built["converted"] == built["built"] == 1
    assert loaded.ff[0].scale.dtype == torch.int16 and orig.ff[0].scale.dtype == torch.float32
    compact, hits = get(True)
    assert hits["hits"] == 1 and get(False)[1]["hits"] == 1
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    for part in ("attn", "ff"):
        assert torch.equal(getattr(orig, part)(x), getattr(compact, part)(x))
    with pytest.raises(ValueError, match="Compact"):
        Options(compact_weights=True, int8_kernel="gemm")


def test_detail_gate_requires_concentrated_motion():
    assert not concentrated({"boundary": 0.4, "local_motion": 0.8, "mean_motion": 0.2})
    assert not concentrated({"boundary": 1.4, "local_motion": 0.8, "mean_motion": 0.8})
    clean = torch.ones(64, 2)
    clean[4] *= -10
    guard = MotionGuard(SimpleNamespace(previous=clean), (4, 4, 4), torch.arange(64), {})
    guard.detail = True
    stats = {"decisions": {}}
    guard.decide(0, 6, 0.12, 0.02, clean, clean, stats)
    assert stats["decisions"]["6"]["protect_detail"]
    with pytest.raises(ValueError, match="motion_guard"):
        Options(detail_guard=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_fused_transport_roundtrip():
    from ditjet.kernels import expand, expand4, expand_escaped
    from ditjet.quant import pack4

    q = torch.randint(-63, 64, (32, 768), device="cuda", dtype=torch.int8)
    s = torch.rand(32, 1, device="cuda")
    for tail in (False, True):
        if tail:
            q.flatten()[::27] = -128
            q.flatten()[-1] = 127
        codes = pack_codes(q)
        assert torch.equal(expand_escaped(codes, s, 768), expand(q, s))
    w = torch.randn(128, 448, device="cuda", dtype=torch.bfloat16)
    p, s = pack4(w, optimize=True)
    assert torch.equal(expand4(p, pack_scales(s), 448), expand4(p, s, 448))


def test_background_validation_uses_snapshot_and_recovers_bad_pack(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from ditjet.engine import _read_packs
    from ditjet.int8_cache import BlockCache, projection_layouts

    opts = Options(int8_cache=tmp_path, compact_weights=True)
    block = nn.Sequential(nn.Linear(512, 128, bias=False))
    block[0].weight.data.normal_()
    layout = projection_layouts([block])

    def prepare():
        layers = [copy.deepcopy(block)]
        stats = {}
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(_read_packs, layout, "int8", "transformer_ref", opts)
            _prepare_blocks(
                layers, "int8", "cpu", None, "transformer_ref", opts, stats, pending=pending
            )
        assert stats["pack_wait_seconds"] >= 0 and stats["pack_read_seconds"] >= 0
        return layers[0][0].packed, stats["int8_cache"]

    q, build = prepare()
    assert build["built"] == 1 and q.ndim == 1
    assert prepare()[1]["hits"] == 1
    path = BlockCache(tmp_path, "transformer_ref", compact=True).root / "0000.safetensors"
    # Atomic replacement preserves the already mapped snapshot.
    bad = path.with_suffix(".bad")
    bad.write_bytes(path.read_bytes()[:-1])
    bad.chmod(0o600)
    bad.replace(path)
    repaired, stats = prepare()
    assert torch.equal(q, repaired) and stats["built"] == 1


def test_transport_comparison_and_control_boxes():
    import runpy
    from pathlib import Path

    scripts = Path(__file__).parents[1] / "benchmarks"
    compare = runpy.run_path(str(scripts / "compare.py"))["settings"]
    guard = runpy.run_path(str(scripts / "guard.py"))
    boxes = guard["grip_boxes"]()
    assert len(boxes) == 124
    assert all(0 <= x == b - 64 <= 448 and 0 <= y == c - 64 <= 224 for x, y, b, c in boxes)
    assert boxes[0][1] > boxes[54][1] < boxes[120][1]
    video = torch.zeros(124, 1, 288, 512)
    assert guard["grip_crop"](video).shape == (124, 1, 64, 64)
    base = {
        "feature_threshold": 0.12,
        "motion_guard": True,
        "token_recompute": True,
        "token_history": "int8",
    }
    source = {
        "workflow": "t2va",
        "prompt": "x",
        "revision": "test",
        "hardware": {},
        "options": base,
    }
    changed = source | {"options": base | {"compact_weights": True, "detail_guard": True}}
    assert compare(source) != compare(changed)
    assert compare(source, transport=True) == compare(changed, transport=True)
    with pytest.raises(ValueError, match="independently"):
        compare(source, history=True, transport=True)
    wrong = changed | {"options": changed["options"] | {"int8_kernel": "torch"}}
    assert compare(source, transport=True) != compare(wrong, transport=True)
