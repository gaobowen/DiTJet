"""H3 latent shot changes and protected selective replay."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

from ditjet import Options, cli
from ditjet.features import GuardedRanges, ResidualRange
from ditjet.history import encoded_bytes, forecast
from ditjet.motion import MotionGuard
from ditjet.tokens import TokenContext
from ditjet.transition import TransitionGuard, detect_cut


def test_switch_and_matched_comparison(monkeypatch):
    with pytest.raises(ValueError, match="token_recompute"):
        Options(transition_guard=True)
    assert not Options().transition_guard
    calls = []
    monkeypatch.setattr(cli, "generate", lambda **kw: calls.append(kw["options"]))
    cli.main(
        [
            "generate",
            "--prompt",
            "test",
            "--output",
            "test.mp4",
            "--sampler",
            "res20",
            "--feature-threshold",
            "0.12",
            "--motion-guard",
            "--token-recompute",
            "--transition-guard",
        ]
    )
    assert calls[0].transition_guard
    match = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["settings"]
    opts = {
        "denoiser": "h3",
        "sampler": "res20",
        "motion_guard": True,
        "token_recompute": True,
        "detail_guard": True,
    }
    stage = {"plan": {"kv_blocks": 8}, "qkv_chunk": 4096}
    report = {
        "workflow": "t2va",
        "options": opts,
        "hardware": {},
        "revision": "test",
        "prompt": "test",
        "stages": {"denoise.denoise": stage},
    }
    updated = report | {"options": opts | {"transition_guard": True}}
    assert match(report) != match(updated)
    assert match(report, transition=True) == match(updated, transition=True)
    changed = updated | {"options": updated["options"] | {"detail_guard": False}}
    assert match(changed, transition=True) != match(report, transition=True)
    with pytest.raises(ValueError, match="independently"):
        match(updated, transition=True, adaptive=True)


def test_post_cut_selection_spans_the_shot_and_follows_content():
    grid = (20, 4, 6)
    guard = TransitionGuard(grid, {})
    guard.cut = 9
    torch.manual_seed(17)
    video = torch.randn(*grid, 16) * 0.05
    # Move a distinctive foreground patch from the left to the right.
    video[:9, 1, 0, 0] = 10
    video[9:, 1, -1, 0] = 10
    now = video.flatten(0, 2)
    decision = {}
    active = guard.select(now, now, decision)
    assert torch.equal(active, torch.unique(active))
    assert len(active) <= len(now) * 2 // 3
    mask = torch.zeros(len(now), dtype=torch.bool)
    mask[active] = True
    mask = mask.view(*grid)
    assert mask[8:11].all() and not mask[:8].any()
    assert mask[11:, 1, -1].all()
    assert (mask[11:].flatten(1).sum(1) == decision["post_rows_per_frame"]).all()


@pytest.mark.parametrize("cut,quota", [(14, 108), (15, 111), (21, 144)])
def test_short_second_shot_spends_available_rows_on_coverage(cut, quota):
    grid = (37, 9, 16)
    guard = TransitionGuard(grid, {})
    guard.cut = cut
    video = torch.randn(37 * 144, 8)
    decision = {}
    active = guard.select(video, video, decision)
    assert decision["post_rows_per_frame"] == quota
    assert active.numel() == 432 + quota * (37 - cut - 2)
    assert active.numel() <= len(video) * 2 // 3
    if quota == 144:
        assert torch.equal(active, torch.arange((cut - 1) * 144, len(video)))


def test_requires_neighboring_estimates():
    grid = (26, 3, 4)

    def clip(cut):
        x = torch.ones(*grid, 4)
        x[cut:] *= -1
        return x.flatten(0, 2)

    info = {}
    guard = TransitionGuard(grid, info)
    with pytest.raises(RuntimeError, match="prediction"):
        guard.observe(clip(12), 6, predict=False)
    guard.observe(clip(10), 6, predict=True)
    assert guard.predicted(6) and not guard.predicted(8)
    guard.observe(clip(11), 6, predict=False)
    assert guard.cut == 10
    guard.observe(clip(10), 8, predict=True)
    assert guard.cut is None
    guard.observe(clip(17), 8, predict=False)
    assert guard.cut is None
    assert info["transition"]["6"]["cut"] == 10


def test_cut_history_follows_only_selective_steps():
    grid = (20, 2, 3)
    clean = torch.ones(*grid, 4)
    clean[9:] *= -1
    guard = TransitionGuard(grid, {})
    ranges = [SimpleNamespace(guard=SimpleNamespace(transition=guard))]
    for target, group in ((6, None), (8, 0), (10, None), (12, 0), (14, None)):
        guard.observe(clean.flatten(0, 2), target, predict=True)
        assert forecast(ranges, target, multi=True) == group
        guard.observe(clean.flatten(0, 2), target, predict=False)
        assert guard.cut == 9 and not guard.predicted(target)


@torch.inference_mode()
@pytest.mark.parametrize("compact", [False, True, None])
def test_transition_replay_preserves_dense_veto_and_restores_bindings(compact):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    from ditjet.attention import ChunkedAttention

    grid = (20, 2, 3)
    info = {"first": 0, "stop": 3}
    clean = torch.ones(*grid, 4)
    clean[9:] *= -1
    gate = MotionGuard(
        SimpleNamespace(previous=clean.flatten(0, 2)), grid, torch.arange(3, 123), info
    )
    gate.transition = TransitionGuard(grid, info)
    stats = {
        "rows": 123,
        "video_rows": 120,
        "query_rows": 0,
        "saved_query_rows": 0,
        "partial_calls": 0,
        "multi_reference": True,
    }
    buf = (
        torch.empty(1, encoded_bytes(120 * 128), dtype=torch.uint8)
        if compact
        else torch.empty(3, 120, 128)
    )
    ctx = TokenContext(buf, 3, stats, compact=compact)
    x = torch.randn(1, 123, 128)
    args = (torch.randn(2, 128), torch.arange(123) % 2, None)
    ranges = []
    for depth in range(3):
        block = MiniMaxH3TransformerBlock(128, 2, 32, 256, 128, 1e-6, 1e-5)
        block.attn.set_processor(ChunkedAttention(0))
        g = ResidualRange(
            [block],
            torch.empty_like(x),
            [torch.arange(123)],
            [9, 11],
            0.12,
            {},
            guard=gate,
            depth=depth,
        )
        g.step = 8
        g.history = ctx if compact is not None else None
        g.offset = 0 if compact else depth
        ranges.append(g)
    model = GuardedRanges(ranges, info)
    for sample in (x, x, x, 3 * x):
        assert torch.isfinite(model(sample, *args)).all()
    assert stats["partial_calls"] == int(compact is not None)
    if compact:
        assert stats["planned_groups"] == {"10": 0, "12": 0}
    first = ranges[0].stats["decisions"]
    assert first["10"]["reason"] == "transition"
    if compact is None:
        assert first["10"]["fallback"] == "missing transition history"
        assert "video_rows" not in first["10"]
    else:
        assert first["10"]["video_rows"] < 120
        assert first["10"]["query_chunk"] == first["10"]["query_rows"]
    assert first["12"]["reason"] == "global" and "query_rows" not in first["12"]
    assert info["skipped_calls"] == 0
    assert all(g.layers[0].attn.processor.context is None for g in ranges)


def test_cut_needs_widespread_sustained_change_not_flashes_or_motion():
    grid = (30, 6, 8)

    def detect(clip):
        return detect_cut(clip.flatten(0, 2), grid)["index"]

    static = torch.ones(*grid, 4)
    assert detect(static) is None
    flash = static.clone()
    flash[15] *= -1
    assert detect(flash) is None
    local = static.clone()
    local[14:, 2:4, 2:4] *= -1
    assert detect(local) is None
    ramp = static * torch.arange(30).view(30, 1, 1, 1)
    assert detect(ramp) is None
    periodic = static.clone()
    periodic[::5] *= -1
    assert detect(periodic) is None
    clean = static.clone()
    clean[15:] *= -1
    assert detect(clean) == 15
    assert detect_cut(torch.ones(4, 4), (4, 1, 1))["index"] is None
    with pytest.raises(ValueError):
        detect_cut(torch.ones(13, 2), grid)
    with pytest.raises(RuntimeError, match="Non-finite"):
        detect(torch.full_like(static, float("nan")))


def test_replay_chunk_caps_queries_only():
    from ditjet.attention import ChunkedAttention

    processor = ChunkedAttention(10)
    query, key = [], []

    def observe(sizes):
        def projection(x):
            sizes.append(x.shape[1])
            return x

        return projection

    attn = SimpleNamespace(
        fused_projections=False,
        heads=1,
        head_dim=4,
        inner_dim=4,
        to_q=observe(query),
        to_k=observe(key),
        to_v=torch.nn.Identity(),
        norm_k=torch.nn.Identity(),
        norm_q=torch.nn.Identity(),
        to_out=[torch.nn.Identity(), torch.nn.Identity()],
    )
    x = torch.randn(1, 18, 4)
    layer = SimpleNamespace(attn=SimpleNamespace(processor=processor))
    ctx = TokenContext(torch.empty(1, 18, 4), 0, {"rows": 18})
    with ctx.bind(layer, 0):
        processor(attn, x)
    selected = torch.arange(13)
    with ctx.bind(layer, 0, selected, query_cap=6):
        actual = processor(attn, x[:, selected])
    expected = processor(attn, x)
    torch.testing.assert_close(actual, expected[:, selected])
    assert key == [10, 8] * 3
    assert query == [10, 8, 6, 6, 1, 10, 8]


def test_stable_edit_requires_neighboring_observations_and_motion_margin():
    grid = (30, 2, 3)
    guard = TransitionGuard(grid, {})

    def observe(start, end, step):
        for cut, predict in ((start, True), (end, False)):
            clean = torch.ones(*grid, 4)
            clean[cut:] *= -1
            guard.observe(clean.flatten(0, 2), step, predict=predict)

    safe = {"limit": 0.1, "local_l1": 0.085}
    observe(12, 12, 10)
    assert not guard.stable(10)
    observe(12, 12, 8)
    observe(12, 12, 10)
    assert not guard.allow_reuse(10, 0, 0.099, safe)
    assert not guard.allow_reuse(10, 0, 0.07, {**safe, "local_l1": 0.099})
    assert not guard.allow_reuse(8, 0, 0.07, safe)
    assert not guard.allow_reuse(10, 1, 0.07, safe)
    assert guard.allow_reuse(10, 0, 0.07, safe)
    assert not guard.allow_reuse(12, 1, 0.07, safe)
    assert not guard.allow_reuse(10, 2, 0.07, safe)
    assert guard.allow_reuse(10, 1, 0.07, safe)
    observe(12, 13, 10)
    assert guard.cut == 12 and not guard.stable(10)
    observe(13, 13, 10)
    assert not guard.stable(10)


def test_conditional_patches_cover_scene_tiles_without_picking_text_or_audio():
    grid = (37, 8, 12)
    guard = TransitionGuard(grid, {}, torch.arange(32, 64))
    guard.cut = 14
    torch.manual_seed(93)
    video = torch.randn(37 * 96, 8)
    packed = torch.randn(1, 120, 512)
    decision = {}
    selected = guard.select(video, video, decision, packed)
    assert decision["coverage_tiles"] == 24
    assert decision["reference_probes"] == 32
    mask = torch.zeros(len(video), dtype=torch.bool)
    mask[selected] = True
    assert mask.view(*grid)[16:].reshape(-1, 4, 2, 6, 2).any((2, 4)).all()
    assert selected.equal(selected.unique())
    packed[:, :32] = float("nan")
    packed[:, 64:] = float("nan")
    assert selected.equal(guard.select(video, video, {}, packed))


@pytest.mark.parametrize("cut", [14, 21])
@pytest.mark.parametrize("place", ["cpu", "cuda", "pinned", "hybrid"])
@torch.inference_mode()
def test_only_copy_history_outside_guaranteed_refresh(cut, place):
    from ditjet.history import ActivationCache, decode, encode

    if place != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    grid = (37, 3, 4)
    rows, width, layers = 37 * 12, 256, 3
    codec_bytes = encoded_bytes(rows * width)
    pinned = place in ("pinned", "hybrid")
    device = "cpu" if place == "cpu" else "cuda"
    buffer = torch.empty(
        layers,
        codec_bytes,
        dtype=torch.uint8,
        device="cpu" if pinned else device,
        pin_memory=pinned,
    )
    report = {"multi_reference": True, "video_rows": rows, "h2d_bytes": 0, "d2h_bytes": 0}
    cache = ActivationCache(buffer, report)
    if place == "hybrid":
        assert cache.promote(codec_bytes) == codec_bytes
    guard = TransitionGuard(grid, {})
    group = SimpleNamespace(guard=SimpleNamespace(transition=guard), layers=range(layers))
    clip = torch.ones(rows, 8)
    clip[cut * 12 :] *= -1
    guard.observe(clip, 8, predict=True)
    cache.plan([group], 8)
    x = torch.randn(layers, rows, width, dtype=torch.bfloat16, device=device)
    reference = torch.empty_like(x)
    for i in range(layers):
        cache.capture(i, x[i])
        buf = torch.empty(codec_bytes, dtype=torch.uint8, device=device)
        encode(x[i], buf)
        decode(buf, reference[i])
    guard.observe(clip, 8, predict=False)
    cache.confirm(guard.cut)
    assert cache.matches(0, 8)
    lo, hi = (cut - 1) * 12, ((cut + 2) * 12 if cut == 14 else rows)
    assert report["omitted_rows"] == {"8": hi - lo}
    result = torch.full_like(x, float("nan"))
    for i in range(layers):
        cache.restore(i, result[i])
    assert torch.equal(reference[:, :lo], result[:, :lo])
    assert torch.equal(reference[:, hi:], result[:, hi:])
    assert torch.isnan(result[:, lo:hi]).all()
    on_host = layers - int(place == "hybrid") if pinned else 0
    moved = encoded_bytes((rows - hi + lo) * width) * on_host
    assert report["h2d_bytes"] == report["d2h_bytes"] == moved
    assert (
        report["omitted_h2d_bytes"] == report["omitted_d2h_bytes"] == codec_bytes * on_host - moved
    )
    cache.confirm(cut - 1)
    assert not cache.matches(0, 8)
    assert report["invalidated_steps"] == [8]


def test_unconfirmed_edit_discards_partial_cache():
    from ditjet.history import ActivationCache

    grid = (20, 2, 3)
    report = {"multi_reference": True, "video_rows": 120}
    cache = ActivationCache(torch.empty(1, encoded_bytes(120 * 128), dtype=torch.uint8), report)
    guard = TransitionGuard(grid, {})
    group = SimpleNamespace(guard=SimpleNamespace(transition=guard), layers=[None])
    clean = torch.ones(120, 3)
    clean[60:] *= -1
    guard.observe(clean, 8, predict=True)
    cache.plan([group], 8)
    assert cache.matches(0, 8)
    guard.observe(torch.ones_like(clean), 8, predict=False)
    cache.confirm(guard.cut)
    assert not cache.matches(0, 8)
