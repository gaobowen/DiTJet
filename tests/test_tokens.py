"""Selective recomputation of packed MiniMax H3 queries."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

from ditjet import Options
from ditjet.attention import ChunkedAttention
from ditjet.tokens import TokenContext, active_rows


def test_selective_requires_matched_guard():
    with pytest.raises(ValueError, match="motion_guard"):
        Options(sampler="res20", feature_threshold=0.12, token_recompute=True)
    settings = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["settings"]
    opts = {"motion_guard": True, "feature_threshold": 0.12, "sampler": "res20"}
    base = {"options": opts, "prompt": "p", "hardware": {}, "revision": "x", "workflow": "t2va"}
    changed = base | {"options": opts | {"token_recompute": True}}
    assert settings(base) != settings(changed)
    assert settings(base, tokens=True) == settings(changed, tokens=True)
    changed["options"]["feature_threshold"] = 0.11
    assert settings(base, tokens=True) != settings(changed, tokens=True)
    with pytest.raises(ValueError, match="motion guard"):
        settings(base, tokens=True, guard=True)


def test_selection_has_spatiotemporal_halo_and_isolated_outlier():
    prev = torch.ones(60, 4)
    current = prev.clone()
    current[-1] *= 2
    rows = active_rows((3, 4, 5), torch.tensor([0]), current, prev)
    assert rows.tolist() == [0, 1, 5, 6, 20, 21, 25, 26, 59]


@torch.inference_mode()
def check_block(device, dtype):
    torch.manual_seed(12)
    block = MiniMaxH3TransformerBlock(64, 2, 32, 128, 64, 1e-6, 1e-5).to(device, dtype)
    proc = ChunkedAttention(7)
    block.attn.set_processor(proc)
    prefix = 5
    n = 37
    buffer = torch.empty((1, n - prefix, 64), dtype=dtype, pin_memory=device == "cuda")
    report = {
        "partial_calls": 0,
        "query_rows": 0,
        "saved_query_rows": 0,
        "h2d_bytes": 0,
        "d2h_bytes": 0,
    }
    history = TokenContext(buffer, prefix, report)
    x = torch.randn(1, n, 64, device=device, dtype=dtype)
    temb = torch.randn(3, 64, device=device, dtype=dtype)
    ids = torch.arange(n, device=device) % 3
    rot = torch.randn(n, 8, device=device).repeat(1, 2)
    args = (temb, ids, (rot.cos(), rot.sin()))
    with history.bind(block, 0):
        y = block(x, *args)
    group = SimpleNamespace(layers=[block], offset=0, delta=y - x)
    video = torch.tensor([0, 3, 9, 22, 31], device=device)
    chosen = torch.cat((torch.arange(prefix, device=device), video + prefix))
    # Only selected rows change, so their exact dense result is known for one block.
    new = x.clone()
    new[:, chosen] *= -1
    expected = block(new, *args)
    decision = {}
    result = history.recompute(group, new, args, video, decision)
    use = torch.ones(n, dtype=torch.bool, device=device)
    use[chosen] = False
    torch.testing.assert_close(
        result[:, chosen],
        expected[:, chosen],
        atol=0.02 if device == "cuda" else 1e-5,
        rtol=0.01 if device == "cuda" else 1e-5,
    )
    assert torch.equal(result[:, use], (new + group.delta)[:, use])
    assert proc.context is None
    assert report["staging_bytes"] == (x.nbytes if device == "cuda" else 0)
    assert decision == {"query_rows": 10, "video_rows": 5}
    assert report["saved_query_rows"] == 27 and report["partial_calls"] == 1
    assert report["d2h_bytes"] == report["h2d_bytes"] == (buffer.nbytes if device == "cuda" else 0)
    with (
        pytest.raises(RuntimeError, match="replay"),
        history.bind(block, 0),
        history.bind(block, 0),
    ):
        pass
    assert proc.context is None


def test_selected_queries_keep_full_keys_and_positions():
    check_block("cpu", torch.float32)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_pinned_history_round_trip():
    check_block("cuda", torch.bfloat16)


@pytest.mark.parametrize(
    ("reason", "broad", "expected"),
    [
        ("local", False, "partial"),
        ("upstream", False, "partial"),
        ("global", False, "full"),
        ("local", True, "full"),
        ("reuse", False, "hit"),
    ],
)
@torch.inference_mode()
def test_group_limits_partial_work_to_local_vetoes(reason, broad, expected):
    from ditjet.features import ResidualRange

    class Gate:
        grid = (4, 5, 6)
        active = torch.arange(120 if broad else 1)

        def sample(self, x):
            return x[0, 3:, ::16]

        def decide(self, depth, step, threshold, distance, video, previous, stats):
            stats["decisions"][str(step)] = {"reason": reason}
            return reason == "reuse"

    block = MiniMaxH3TransformerBlock(64, 2, 32, 128, 64, 1e-6, 1e-5)
    block.attn.set_processor(ChunkedAttention(0))
    sizes = []
    block.ff.register_forward_pre_hook(lambda layer, args: sizes.append(args[0].size(1)))
    x = torch.randn(1, 123, 64)
    args = (torch.randn(2, 64), torch.arange(123) % 2, None)
    report = {"partial_calls": 0, "query_rows": 0, "saved_query_rows": 0}
    group = ResidualRange(
        [block], torch.empty_like(x), [torch.arange(3, 123)], [1], 0.12, {}, guard=Gate()
    )
    group.history = TokenContext(torch.empty(1, 120, 64), 3, report)
    group(x, *args)
    group(x, *args)
    group(x, *args)
    assert sizes[0] == sizes[-1] == 123
    if expected == "partial":
        assert len(sizes) == 3 and 11 <= sizes[1] <= 12
        assert report["saved_query_rows"] == 123 - sizes[1]
    elif expected == "full":
        assert sizes == [123] * 3
    else:
        assert sizes == [123] * 2
    if broad:
        assert group.stats["decisions"]["2"]["fallback"] == "broad motion"


def test_noncontiguous_layout_keeps_dense_path():
    from ditjet.tokens import allocate_context

    info = {}
    video = torch.tensor([1, 2, 3])
    result = allocate_context(
        [], (8, 46), video, torch.ones(1), 64, None, info, {"token_tags": torch.arange(6)}
    )
    assert result is None
    assert info["tokens"]["storage"] == "disabled"
    assert "non-contiguous" in info["tokens"]["fallback"]
