import pytest
import torch


@pytest.fixture
def motion(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import motion

    return motion


def test_known_pan_and_disocclusions(motion):
    torch.manual_seed(4)
    frame = torch.rand(3, 8, 10)
    rgb = torch.stack([frame.roll(i, -1) for i in range(3)])
    flow = torch.zeros(2, 2, 8, 10)
    flow[:, 0] = 1
    out = motion.measure(rgb, flow, -flow)
    torch.testing.assert_close(out["speed_px"], torch.ones(2))
    torch.testing.assert_close(out["global_shift_px"], torch.ones(2))
    torch.testing.assert_close(out["residual_speed_px"], torch.zeros(2))
    torch.testing.assert_close(out["visible_fraction"], torch.full((2,), 0.9))
    assert out["warp_mae_8bit"].max() < 1e-4
    assert out["acceleration_px"].item() == pytest.approx(0, abs=1e-6)
    flow[1, 0] = 2
    changed = motion.measure(rgb, flow, -flow)
    assert changed["acceleration_px"].item() == pytest.approx(1)
    assert changed["warp_mae_8bit"][1] > 1
    with pytest.raises(ValueError, match="consistent"):
        motion.measure(rgb, flow, flow)


def test_flicker(motion):
    rgb = torch.zeros(3, 3, 8, 10)
    rgb[1] = 1
    none = torch.zeros(2, 2, 8, 10)
    out = motion.measure(rgb, none, none)
    assert out["warp_mse"].tolist() == [1.0, 1.0]
    assert out["speed_px"].sum() == 0


def test_judge_abstains_on_order_bias(motion):
    from physics import compare_orders

    assert compare_orders(0.9, 0.1)["winner"] == "left"
    assert compare_orders(0.3, 0.8)["winner"] == "right"
    for a, b in [(0.9, 0.9), (0.01, 0.1), (0.5, 0.4)]:
        assert compare_orders(a, b)["winner"] == "undecided"
    with pytest.raises(ValueError):
        compare_orders(float("nan"), 0.5)


def test_controls_reject_position_biased_vote(motion):
    from physics import check_controls

    control = {"control": True, "gait": {"winner": "undecided"}, "contact": {"winner": "left"}}
    rows = [control, {"control": False, "gait": {"winner": "left"}}]
    results = check_controls(rows)
    assert results["gait"] == {
        "original_preferred_both_orders": 0,
        "controls": 1,
        "all_passed": False,
    }
    assert results["contact"]["all_passed"]
    assert not check_controls([])["contact"]["all_passed"]


def test_reviewed_events_require_explicit_evidence(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    from events import score

    flow = {
        "files": [{"file": "test.mp4", "sha256": "abc"}],
        "by_sha256": {"abc": {"speed_px": {"values": [1, 2]}}},
        "fps": 24,
    }
    frames = {"jump": None, "splash": [1, 3]}
    reviews = {"criteria": {"jump": "Airborne", "splash": "Spray"}, "evidence": {"abc": frames}}
    (item,) = score(flow, reviews)["runs"]
    assert (item["points"], item["possible"]) == (1, 2)
    for span in ([0, 1], [1, 4], [2, 1], [1.0, 3], True):
        frames["jump"] = span
        with pytest.raises(ValueError, match="frame range"):
            score(flow, reviews)
    del frames["jump"]
    with pytest.raises(ValueError, match="Review every event"):
        score(flow, reviews)
