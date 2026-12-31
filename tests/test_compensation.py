"""Motion-aligned reuse on generated H3 video rows only."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ditjet import Options, cli
from ditjet.compensation import check_detector, face_track, image_rows, match


def test_guard_requires_transition_and_parses_local_model(monkeypatch):
    model = Path("local.onnx")
    with pytest.raises(ValueError, match="transition_guard"):
        Options(face_guard=model)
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
            "--face-guard",
            str(model),
        ]
    )
    assert calls[0].face_guard == model


def test_detector_rejects_unverified_weights(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"test")
    with pytest.raises(ValueError, match="checksum"):
        check_detector(path)


def test_reference_bank_uses_packed_indices_skipping_audio_and_clips():
    refs = [
        SimpleNamespace(kind="audio"),
        SimpleNamespace(kind="video"),
        SimpleNamespace(kind="image", image="portrait"),
        SimpleNamespace(kind="image", image="scene"),
    ]
    latents = [torch.zeros(1, 3, n, 8, 8) for n in (2, 1, 1)]
    condition = torch.arange(64) * 2 + 70

    def boxes(name):
        return [(0.25, 0.25, 0.75, 0.75)] if name == "portrait" else [(0, 0, 0.25, 0.25)]

    assert image_rows(refs, latents, (2, 2), condition, boxes).rows.equal(
        condition[[37, 38, 41, 42]]
    )
    assert image_rows(refs, latents, (2, 2), condition, lambda x: []) is None
    with pytest.raises(ValueError, match="geometry"):
        image_rows(refs, latents, (2, 2), condition[:-1], boxes)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_alignment_moves_only_inactive_rows_and_never_wraps(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    h, w = 3, 4
    previous = torch.eye(24, device=device).reshape(2, 12, 24)
    current = previous.clone()
    # A sub-token shift, a protected fresh row, a wrapped row and a new frame.
    for i, j in ((1, 2), (6, 7), (4, 3), (12, 11)):
        current.view(24, 24)[i].lerp_(previous.view(24, 24)[j], 0.18)
    decision = {}
    shift = match(current, previous, h, w, torch.tensor([6 + 12], device=device), 12, decision)
    assert shift.rows.tolist() == [13]
    assert shift.source.tolist() == [14]
    assert 0 < shift.alpha.item() <= 0.25
    video = torch.arange(36, device=device).float().view(-1, 1)
    expected = video.clone()
    expected[13] += shift.alpha
    shift.apply(video)
    torch.testing.assert_close(video, expected)
    assert decision["inactive_post_rows"] == 23
    assert decision["compensated_rows"] == 1
    empty = match(
        previous, previous, h, w, torch.tensor([], device=device, dtype=torch.long), 12, {}
    )
    empty.apply(video)
    torch.testing.assert_close(video, expected)


def test_face_center_metric_excludes_different_missing_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    from guard import center_drift

    origin = [0, 0, 4, 4]
    control = [(1, origin), (2, origin), (3, origin)]
    tracks = [[(1, origin), (3, [3, 4, 7, 8])], [(2, origin), (3, origin)]]
    a, b = center_drift(control, tracks)
    assert a["frames"] == b["frames"] == [3]
    assert a["peak_frame"] == 3 and a["mean_px"] == 5
    assert b["maximum_px"] == 0
    assert center_drift([], tracks)[0]["mean_px"] is None


def test_reference_tracking_moves_with_subject():
    h, w = 9, 16
    clip = torch.zeros(14, h, w, 4)
    clip[:7, 3:6, 1:4, 2] = 3
    clip[7:, 3:6, 12:15, 2] = 3
    mask, peaks = face_track(clip.flatten(1, 2), torch.tensor([[0.0, 0.0, 1.0, 0.0]]), h, w)
    assert peaks[:5].remainder(w).max() < 5
    assert peaks[-5:].remainder(w).min() >= 11
    assert mask.view(-1, h, w)[:5, 4, 2].all() and mask.view(-1, h, w)[-5:, 4, 13].all()


@pytest.mark.parametrize("compact", [False, True])
def test_transport_uses_old_neighbor_before_overwriting_fresh_and_prefix_rows(compact):
    from ditjet.compensation import Transport
    from ditjet.history import encoded_bytes
    from ditjet.tokens import TokenContext

    info = {"rows": 7, "video_rows": 5}
    buffer = (
        torch.empty(1, encoded_bytes(5 * 128), dtype=torch.uint8)
        if compact
        else torch.empty(1, 5, 128, dtype=torch.bfloat16)
    )
    context = TokenContext(buffer, 2, info, compact=compact)
    x = torch.arange(7, dtype=torch.bfloat16)[None, :, None].expand(1, 7, 128).contiguous()
    context.capture(0, x)
    original = buffer.clone()
    context.transport = Transport(torch.tensor([1]), torch.tensor([2]), torch.tensor([0.25]))
    selected = torch.tensor([0, 1, 4])
    new = x[:, selected] + 10
    output = context.restore(0, new, selected)
    assert output[0, :, 0].tolist() == [10, 11, 2, 3.25, 14, 5, 6]
    assert torch.equal(buffer, original)


def test_face_comparison_does_not_relax_motion_or_history(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    from compare import settings

    opts = {
        "denoiser": "h3",
        "sampler": "res20",
        "motion_guard": True,
        "token_recompute": True,
        "transition_guard": True,
        "feature_threshold": 0.12,
        "token_history": "int8",
    }
    base = {
        "options": opts,
        "workflow": "t2va",
        "hardware": {},
        "prompt": "test",
        "revision": "test",
        "stages": {"denoise.denoise": {"plan": {"kv_blocks": 8}, "qkv_chunk": 4096}},
    }
    after = base | {"options": opts | {"face_guard": "model.onnx"}}
    assert settings(base) != settings(after)
    assert settings(base, face=True) == settings(after, face=True)
    for flag in ("adaptive", "transition"):
        with pytest.raises(ValueError, match="independently"):
            settings(base, face=True, **{flag: True})
    for k, v in [("motion_guard", False), ("transition_guard", False)]:
        with pytest.raises(ValueError):
            settings(base | {"options": opts | {k: v}}, face=True)
    other = base | {"options": opts | {"token_history": "bf16"}}
    assert settings(after, face=True) != settings(other, face=True)


def test_motion_protection_is_request_local_and_uses_confirmed_geometry():
    from ditjet.compensation import FaceAnchor
    from ditjet.history import forecast
    from ditjet.transition import TransitionGuard

    grid = (30, 3, 4)
    guard = TransitionGuard(grid, {}, torch.arange(8))
    group = SimpleNamespace(guard=SimpleNamespace(transition=guard))
    calls = []

    def find():
        calls.append(1)
        return FaceAnchor(torch.tensor([1, 2]), (0.4, 0.3))

    guard.find_face = find

    def observe(cut, step, predict):
        clean = torch.ones(30, 12, 4)
        clean[cut:] *= -1
        guard.observe(clean.flatten(0, 1), step, predict=predict)

    for step in (6, 8, 10, 12):
        observe(7, step, True)
        assert forecast([group], step, multi=True) == (0 if step == 12 else None)
        observe(7, step, False)
        guard.assess(step, 0.25)
        assert guard.refresh_layout(step) == (step == 8)
    assert guard.steps["8"]["skipped_layout_history"]
    assert calls == [1]
    assert guard.stable(10)
    assert guard.motion_cut == 7
    observe(7, 14, True)
    observe(17, 14, False)
    assert guard.motion_cut is None
    assert not guard.refresh_layout(8)


@pytest.mark.parametrize("prior", [None, 6])
def test_late_long_shot_requires_independent_motion_evidence(prior):
    from ditjet.compensation import FaceAnchor
    from ditjet.transition import TransitionGuard

    guard = TransitionGuard((30, 3, 4), {})
    guard.find_face = lambda: FaceAnchor(torch.tensor([2, 3]), (0.5, 0.5))
    guard.steps["6"] = {"cut": prior}
    guard.cut = 7
    for step in (8, 10, 12):
        guard.steps[str(step)] = {"prediction": {"index": 7}}
        assert not guard.skip_layout_history(step)
        guard.assess(step, 0.85)
        assert guard.motion_cut is None and guard.face is None
    guard.assess(12, 0.90)
    assert guard.motion_cut == 7 and guard.steps["12"]["face_trigger"] == "high motion"


def test_low_risk_and_missing_faces_do_not_force_a_layout_update():
    from ditjet.transition import TransitionGuard

    guard = TransitionGuard((30, 3, 4), {})
    calls = []
    guard.find_face = lambda: calls.append(1)
    for step, risk in [(8, 0.3), (10, 0.99), (12, 0.91)]:
        guard.steps[str(step)] = {}
        guard.cut = 15
        guard.assess(step, risk)
        assert not guard.refresh_layout(step)
        assert guard.motion_cut is None
        assert len(calls) == int(step >= 10)


def test_small_partial_shot_falls_back_instead_of_dropping_protected_rows():
    from ditjet.compensation import FaceAnchor
    from ditjet.transition import TransitionGuard

    grid = (20, 2, 2)
    guard = TransitionGuard(grid, {}, torch.arange(8))
    guard.face = FaceAnchor(torch.tensor([2, 3, 4]), (0.5, 0.5))
    guard.motion_cut = guard.cut = 7
    video = torch.randn(80, 8)
    packed = torch.randn(1, 88, 512)
    decision = {}
    assert guard.select(video, video, decision, packed) is None
    assert decision["fallback"] == "face coverage exceeds replay budget"
    assert guard.transport is None


def test_history_sampling_leaves_no_holes_in_the_compensation_sources():
    from ditjet.compensation import FaceAnchor
    from ditjet.transition import TransitionGuard

    torch.manual_seed(120)
    grid = (30, 9, 16)
    guard = TransitionGuard(grid, {}, torch.arange(40))
    guard.face = FaceAnchor(torch.tensor([4, 5, 6]), (0.4, 0.35))
    guard.motion_cut = guard.cut = 7
    now = torch.randn(30 * 144, 8)
    previous = now + torch.randn_like(now) * 0.1
    packed = torch.randn(1, 40 + len(now), 512)
    decision = {}
    rows = guard.select(now, previous, decision, packed)
    shift = guard.transport
    assert shift.rows.numel() > 0 and not torch.isin(shift.rows, rows).any()
    assert (shift.source >= (guard.cut + 2) * 144).all()
    assert (shift.rows // 144 == shift.source // 144).all()
    assert rows.numel() <= len(now) * 2 // 3
    assert not rows.diff().le(0).any()
    mask = torch.zeros(len(now), dtype=torch.bool)
    mask[rows] = True
    for field in ("face_track", "context_peaks"):
        assert len(decision[field]) == grid[0] - guard.cut - 2
        for i, index in enumerate(decision[field], guard.cut + 2):
            assert mask[i * 144 + index]


def test_residual_alignment_and_cleanup_on_replay_exception():
    from ditjet.compensation import Transport
    from ditjet.tokens import TokenContext

    proc = SimpleNamespace(cache=None, context=None, chunk=0)

    class Layer:
        attn = SimpleNamespace(processor=proc)
        fail = False

        def __call__(self, x, *args):
            assert proc.context[0].transport is shift
            if self.fail:
                raise RuntimeError("replay failed")
            return x + 10

    stats = {"rows": 6, "partial_calls": 0, "query_rows": 0, "saved_query_rows": 0}
    ctx = TokenContext(torch.empty(1, 4, 1), 2, stats)
    shift = Transport(torch.tensor([1]), torch.tensor([2]), torch.tensor([0.25]))
    x = torch.tensor([0, 1, 2, 3, 4, 5]).float().view(1, 6, 1)
    delta = x * 4
    layer = Layer()
    group = SimpleNamespace(layers=[layer], delta=delta, offset=0)
    args = (None, torch.arange(6), None)

    def run():
        return ctx.recompute(
            group, x, args, torch.tensor([2]), {"reason": "transition"}, transport=shift
        )

    assert run().flatten().tolist() == [10, 11, 10, 16, 14, 25]
    assert torch.equal(x * 4, delta)
    assert ctx.transport is proc.context is None
    layer.fail = True
    with pytest.raises(RuntimeError, match="replay failed"):
        run()
    assert ctx.transport is proc.context is None
