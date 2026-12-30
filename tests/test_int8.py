import copy
import json

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.checkpoint import MANIFEST
from ditjet.engine import _prepare_blocks
from ditjet.models import ChunkedFF
from ditjet.quant import PackedLinear


def prepare(blocks, cache, component="transformer", full=False):
    stats = {}
    opts = Options(int8_cache=cache, full_verify=full)
    _prepare_blocks(blocks, "int8", torch.device("cpu"), None, component, opts, stats)
    return stats["int8_cache"]


def layers():
    return nn.ModuleList(
        nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32)) for _ in range(2)
    )


def test_cache_skips_quantization_and_maps_only_int8(tmp_path, monkeypatch):
    original = layers()
    built = copy.deepcopy(original)
    stats = prepare(built, tmp_path)
    assert stats["built"] == 2 and stats["hits"] == 0 and stats["file_bytes"] > 0
    x = torch.randn(2, 32)
    expected = built[1](built[0](x))

    def fail(*args):
        pytest.fail("A cache hit must not run the quantizer")

    monkeypatch.setattr("ditjet.quant._compress", fail)
    stats = prepare(original, tmp_path)
    assert stats["hits"] == 2 and stats["built"] == 0
    assert torch.equal(original[1](original[0](x)), expected)


def test_cache_invalidation_and_repair(tmp_path, monkeypatch):
    from ditjet.int8_cache import _stamp

    source = layers()
    prepare(copy.deepcopy(source), tmp_path)
    shard = next(tmp_path.rglob("*.safetensors"))
    with shard.open("r+b") as f:
        f.seek(-1, 2)
        changed = f.read(1)[0] ^ 1
        f.seek(-1, 2)
        f.write(bytes([changed]))
    # Simulate a same-clock-tick write even on filesystems with finer timestamps.
    receipt = shard.with_suffix(".json")
    record = json.loads(receipt.read_bytes())
    record[2] = _stamp(shard)
    receipt.write_text(json.dumps(record))
    stats = prepare(copy.deepcopy(source), tmp_path)
    assert (stats["hits"], stats["built"]) == (1, 1)
    shard.with_suffix(".json").write_text("{")
    assert prepare(copy.deepcopy(source), tmp_path)["built"] == 1
    assert prepare(copy.deepcopy(source), tmp_path, full=True)["built"] == 2
    assert prepare(copy.deepcopy(source), tmp_path, "transformer_ref")["built"] == 2
    monkeypatch.setitem(MANIFEST, "revision", "different")
    assert prepare(copy.deepcopy(source), tmp_path)["built"] == 2


def test_cache_rejects_unsafe_directory(tmp_path):
    prepare(layers(), tmp_path)
    next(tmp_path.iterdir()).chmod(0o777)
    with pytest.raises(ValueError, match="private"):
        prepare(layers(), tmp_path)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kernel", ["fused", "gemm"])
@pytest.mark.parametrize("shape", [(17, 129, 79), (256, 512, 384)])
@torch.inference_mode()
def test_int8_kernels(kernel, shape):
    m, k, n = shape
    torch.manual_seed(7)
    original = nn.Linear(k, n, bias=True, dtype=torch.bfloat16)
    original.weight[0].zero_()
    layer = PackedLinear(original, "int8", "cuda", kernel=kernel).cuda()
    x = torch.randn((1, m, 2 * k), device="cuda", dtype=torch.bfloat16)[..., ::2]
    result = layer(x)
    assert layer.counters == {kernel: 1}
    layer.kernel = "torch"
    expected = layer(x)
    if kernel == "fused":
        assert torch.equal(result, expected)
    else:
        torch.testing.assert_close(result, expected, atol=0.015, rtol=0.015)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.inference_mode()
def test_auto_kernel_switch_and_fallback(monkeypatch):
    from ditjet import kernels

    layer = PackedLinear(nn.Linear(128, 64, dtype=torch.bfloat16), "int8", "cuda").cuda()
    x = torch.randn((65, 128), device="cuda", dtype=torch.bfloat16)
    layer(x[:64])
    expected = layer(x)
    assert layer.counters == {"gemm": 1, "fused": 1}

    def unavailable(*args):
        raise ImportError("Triton unavailable")

    monkeypatch.setattr(kernels, "expand", unavailable)
    assert torch.equal(layer(x), expected)
    assert layer.kernel == "torch" and layer.counters["fallback"] == 1
    assert torch.equal(layer(x), expected)
    assert layer.counters["torch"] == 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.inference_mode()
def test_chunk_reuse_is_scoped_to_one_forward():
    layer = PackedLinear(
        nn.Linear(64, 64, dtype=torch.bfloat16), "int8", "cuda", kernel="fused"
    ).cuda()
    ff = ChunkedFF(layer, chunk=96)
    x = torch.randn((1, 240, 64), device="cuda", dtype=torch.bfloat16)
    first = ff(x)
    assert layer.counters == {"fused": 1, "chunk_reuse": 2}
    assert layer.expanded is None and not layer.reuse
    layer.packed.zero_()
    assert not torch.equal(ff(x), first)
    assert layer.counters["fused"] == 2
