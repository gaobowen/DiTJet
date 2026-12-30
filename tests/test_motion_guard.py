"""Local motion protection, per-range decisions and the no-reuse reference."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ditjet import Options
from ditjet.features import prepare_reuse, reuse_blocks
from ditjet.motion import MotionGuard, dynamic_threshold, motion_map


def test_guard_options_and_comparison():
    with pytest.raises(ValueError, match="threshold"):
        Options(sampler="res20", motion_guard=True)
    with pytest.raises(ValueError, match="RES 20"):
        Options(feature_threshold=0.12, motion_guard=True)
    match = run_path(str(Path(__file__).parents[1] / "benchmarks/compare.py"))["settings"]
    original = {
        "sampler": "res20",
        "feature_threshold": 0.12,
        "fast_ffn": True,
        "fast_attention": True,
    }
    profile = {
        "workflow": "t2va",
        "revision": "x",
        "hardware": {},
        "prompt": "scene",
        "options": original,
    }
    guarded = profile | {"options": original | {"motion_guard": True}}
    assert match(profile) != match(guarded)
    assert match(profile, guard=True) == match(guarded, guard=True)
    for name, value in (
        ("feature_threshold", 0.11),
        ("fast_attention", False),
        ("int8_kernel", "gemm"),
    ):
        updated = {"options": guarded["options"] | {name: value}}
        assert match(profile, guard=True) != match(guarded | updated, guard=True)


def test_detects_local_motion_boundary_and_widespread_changes():
    grid = (8, 8, 8)
    video = torch.ones(*grid, 4)

    def inspect():
        return motion_map(video.flatten(0, 2), grid)

    _, still = inspect()
    assert still["risk"] == 0
    video[3, 4, 5] = -1
    rows, local = inspect()
    assert (3 * 8 + 4) * 8 + 5 in rows
    assert local["boundary"] > 0 and local["local_motion"] > 0
    assert local["risk"] > still["risk"]
    video.fill_(1)
    video[::2] *= -1
    _, broad = inspect()
    assert broad["risk"] > 0 and broad["mean_motion"] == 2
    assert broad["boundary"] == 0
    video.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        inspect()


@pytest.mark.parametrize("grid", [(3, 1, 1), (4, 1, 8), (4, 8, 1)])
def test_small_grids_and_missing_history(grid):
    clean = torch.zeros(*grid, 2).flatten(0, 2)
    _, result = motion_map(clean, grid)
    assert result["risk"] == 0
    for invalid in (clean[:-1], None):
        with pytest.raises(ValueError):
            motion_map(invalid, grid)


def test_thresholds():
    def limit(depth, step=10, risk=0.2):
        return dynamic_threshold(0.12, depth, step, risk)

    assert 0 < limit(2) < limit(1) < limit(0) <= 0.12
    assert limit(1, 6) == limit(1, 14) < limit(1, 10)
    assert limit(0, risk=0.9) < limit(0)


def test_small_contact_can_veto_reuse_despite_stable_global_features():
    grid = (8, 8, 8)
    clean = torch.ones(*grid, 4)
    clean[3, 4, 5] = -1
    clean = clean.flatten(0, 2)
    stats = {}
    rows = torch.arange(10, 522)
    guard = MotionGuard(SimpleNamespace(previous=clean), grid, rows, stats)
    old = torch.ones(1, 522, 128)
    new = old.clone()
    new[:, :10] *= 20  # reference rows
    report = {"decisions": {}}
    assert guard.decide(0, 6, 0.12, 0.0, guard.sample(new), guard.sample(old), report)
    new[:, 10 + (3 * 8 + 4) * 8 + 5] *= 2
    assert not guard.decide(0, 8, 0.12, 0.002, guard.sample(new), guard.sample(old), report)
    assert report["decisions"]["8"]["reason"] == "local"
    assert report["decisions"]["6"]["reason"] == "reuse"


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(64)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x


@torch.inference_mode()
def test_groups_refresh_independently_and_keep_refinement_full():
    model = nn.Module()
    model.config = SimpleNamespace(patch_size=(1, 2, 2))
    original = model.transformer_blocks = nn.ModuleList(Layer() for _ in range(50))
    data = {
        "video_indices": torch.arange(8),
        "audio_indices": torch.arange(8, 10),
        "token_tags": torch.zeros(10),
        "prompt_embeds": torch.ones(1, 2, 64),
        "num_latent_frames": 4,
        "latent_width": 4,
        "latent_height": 2,
        "row_timestep_plan": [
            (torch.ones(1), torch.zeros(10, dtype=torch.long)) for _ in range(20)
        ],
    }
    opts = Options(sampler="res20", motion_guard=True, feature_threshold=0.12)
    stats = {}
    scheduler = SimpleNamespace(previous=torch.ones(8, 4))
    reuse = prepare_reuse(model, data, opts, stats, scheduler=scheduler)
    assert reuse[0] == (8, 20, 34, 46)
    record = stats["features"]
    assert record["bytes"] == 3 * record["input_bytes"]
    with reuse_blocks(model, reuse):
        for i in range(1, 23):
            x = torch.full((1, 10, 64), 1.085 if i == 6 else 1.0)
            for layer in model.transformer_blocks:
                x = layer(x)
    assert record["partial_steps"] == [6]
    assert record["hit_steps"] == [8, 10, 12, 14]
    assert [g["hits"] for g in record["groups"]] == [5, 5, 4]
    assert record["skipped_calls"] == 4 * 38 + 26
    assert model.transformer_blocks is original
    assert [l.calls for l in original] == [22] * 8 + [17] * 26 + [18] * 12 + [22] * 4


def test_focus_metrics_penalize_local_flicker_only_in_the_time_window():
    api = run_path(str(Path(__file__).parents[1] / "benchmarks/guard.py"))
    # Use a broadcast view instead of storing 124 full-resolution frames.
    video = torch.zeros(124, 1, 1, 1).expand(124, 3, 288, 512)
    focus = api["region"](video, "pair")
    assert focus.shape == (72, 3, 118, 124)
    reference = focus[:, :, :2, :2]
    edited = reference.clone()
    edited[8] += 1

    def similarity(a, b, data_range):
        return 1 - (a - b).abs().mean((1, 2, 3)) / data_range

    scores = api["measurements"](edited, reference, similarity)
    assert scores["ssim_per_frame"][8] == 0
    assert scores["temporal_error_per_pair"][7:9] == [255, 255]
    assert len(scores["temporal_error_per_pair"]) == 71


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("prefetch", [False, True])
@torch.inference_mode()
def test_multiple_stream_boundaries(prefetch):
    from ditjet.memory import Plan, block_bytes, stream_blocks

    layers = nn.ModuleList(nn.Linear(16, 16, bias=False) for _ in range(12))
    weights = [layer.weight.detach().clone().cuda() for layer in layers]
    unit = block_bytes(layers[0])
    resident = (0, 2, 6, 11)
    plan = Plan(4, 8, 1 + int(prefetch), unit, unit * 10, resident)
    stats = {}
    schedule = [(), (2, 3, 4, 5, 6, 7, 8, 9), (5, 6, 7), (2, 3, 4), (8, 9), ()]
    with stream_blocks(
        layers,
        torch.device("cuda"),
        Options(prefetch=prefetch),
        stats,
        placement=plan,
        reuse_span=(2, 5, 8, 10),
    ):
        for omitted in schedule:
            x = y = torch.randn(4, 16, device="cuda")
            for i, m in enumerate(layers):
                if i not in omitted:
                    x = m(x)
                    y = torch.nn.functional.linear(y, weights[i])
            torch.testing.assert_close(x, y)
    for i, record in enumerate(stats["layers"]):
        expected = sum(i not in skipped for skipped in schedule)
        assert record["calls"] == expected
        assert record["h2d_bytes"] == (0 if i in resident else expected * unit)


def test_reused_upstream_delta_cannot_mask_drift_at_a_deeper_gate():
    clean = torch.ones(16, 4)
    guard = MotionGuard(SimpleNamespace(previous=clean), (4, 2, 2), torch.arange(16), {})
    report = {"decisions": {}}

    def accept(depth, drift):
        return guard.decide(depth, 10, 0.12, drift, clean, clean, report)

    assert accept(0, 0.11)
    assert accept(1, 0.01)
    assert not accept(2, 0.01)
    assert report["decisions"]["10"]["reason"] == "upstream"
    assert guard.upstream == 0
    assert accept(0, 0.01)
    assert not accept(1, 0.2)
    assert accept(2, 0.01)
    assert report["decisions"]["10"]["upstream_floor"] == 0
