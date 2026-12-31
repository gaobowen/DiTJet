"""Offline tests for the fixed image and multi-image H3 comparison harness."""

from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def benchmark_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))


def test_reference_profiles_require_the_correct_order():
    import reference_cases as cases
    from r2v import parse_args

    base = ["--recipe", "r2v", "--output", "test.mp4"]
    args = parse_args([*base, "--case", "pair"])
    assert [p.name for p in args.reference] == ["person.png", "market.png"]
    profile = {
        "prompt": args.prompt,
        "options": {"seed": args.seed},
        "input_sha256": [
            {"kind": "image", "sha256": cases.CHECKSUMS[p.name]} for p in args.reference
        ],
    }
    cases.check_profile("pair", profile)
    profile["input_sha256"].reverse()
    with pytest.raises(ValueError, match="order"):
        cases.check_profile("pair", profile)
    profile["input_sha256"].reverse()
    profile["options"]["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        cases.check_profile("pair", profile)
    with pytest.raises(SystemExit):
        parse_args([*base, "--case", "person", "--seed", "1"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--case", "market", "--reference", "a.png"])
    custom = parse_args([*base, "--reference", "a.png", "--reference", "b.png"])
    assert custom.reference == [Path("a.png"), Path("b.png")] and custom.seed == 42


def test_face_coverage_and_missing_scores():
    import regions

    assert regions.largest_face(None) is None
    candidates = np.array(
        [
            [100, 80, 16, 16, 0.98],
            [12, 30, 80, 90, 0.77],
            [466, 241, 46, 47, 0.93],
            [20, 25, 34, 32, 0.95],
        ]
    )
    assert regions.largest_face(candidates[:2]) is None
    assert regions.largest_face(candidates) == (446, 222, 512, 288)
    scores = regions.summary([None, 0.4, 0.8, None, None, 0.6])
    assert scores["mean"] == pytest.approx(0.6)
    assert scores["observed"] == 3 and scores["longest_gap"] == 2
    assert regions.summary([None, None])["mean"] is None
    with pytest.raises(ValueError):
        regions.summary([float("nan")])


def test_layout_uses_different_sides_of_the_frame():
    from reference_cases import images
    from regions import RegionScorer

    def encode(rgb):
        return torch.nn.functional.normalize(rgb.float().mean((-1, -2)), dim=1)

    scorer = RegionScorer(images("market"), encode, "cpu", None)
    frames = torch.zeros((2, 3, 288, 512), dtype=torch.uint8)
    frames[:, 1] = 200
    frames[1, :, 140:240, :120] = torch.tensor([255, 0, 0])[:, None, None]
    scores = scorer(frames)
    assert scores["arch"][0] == scores["arch"][1]
    assert scores["flowers"][0] == scores["flowers"][1]
    assert scores["fruit"][0] != scores["fruit"][1]


def test_region_scores_do_not_drop_missing_frames(tmp_path):
    from fractions import Fraction

    import av
    import quality

    video = tmp_path / "test.mp4"
    with av.open(str(video), "w") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.height = stream.width = 32
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), i, dtype=np.uint8), format="rgb24"
            )
            frame.pts = i
            frame.time_base = Fraction(1, 24)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())

    def regions(pixels):
        return {
            "face": [None] * len(pixels),
            "face_boxes": [None] * len(pixels),
            "market": [0.8] * len(pixels),
        }

    runs = quality.score(
        [video, video],
        lambda x: torch.ones(len(x)),
        "cpu",
        2,
        lambda x, *a, **kw: torch.ones(len(x)),
        regions=regions,
    )
    assert runs[1]["frames"] == 5
    assert runs[0]["reference_scores"]["face"]["observed"] == 0
    assert runs[0]["reference_scores"]["market"]["mean"] == pytest.approx(0.8)
    assert runs[1]["face_boxes"] == [None] * 5


def test_two_references_keep_face_and_background_separate(monkeypatch, tmp_path):
    import hashlib
    import sys
    from types import SimpleNamespace

    import regions
    from reference_cases import images

    class Detector:
        detections = iter(
            [np.array([[200, 40, 100, 100, 0.95]]), None, np.array([[180, 60, 110, 110, 0.95]])]
        )

        def detect(self, frame):
            assert frame.shape == (288, 512, 3)
            return None, next(self.detections)

    detector = SimpleNamespace(create=lambda *args: Detector())
    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(FaceDetectorYN=detector, __version__="test")
    )
    path = tmp_path / "detector"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(regions, "YUNET_SHA256", hashlib.sha256(b"fixture").hexdigest())

    def encode(rgb):
        return torch.nn.functional.normalize(rgb.float().mean((-1, -2)), dim=1)

    scorer = regions.RegionScorer(images("pair"), encode, "cpu", path)
    scored = scorer(torch.ones((2, 3, 288, 512), dtype=torch.uint8))
    assert scored.keys() == {"person", "market", "face", "fruit", "arch", "flowers", "face_boxes"}
    assert scored["face"][0] is None and scored["face"][1] is not None
    assert scored["person"] != scored["market"]
    assert scored["face_boxes"][1] == (158, 38, 312, 192)


def test_shared_frames_exclude_unmatched_detections():
    from regions import shared_faces

    def run(values):
        return {"reference_scores": {"face": {"per_frame": values}}}

    base = run([0.85, None, 0.89, 0.77])
    candidate = run([None, 0.8, 0.87, 0.75])
    shared = shared_faces([base, candidate])
    assert shared["frames"] == [3, 4]
    assert shared["means"] == pytest.approx([0.83, 0.81])
    assert shared_faces([base, run([None] * 4)]) == {"frames": [], "means": [None, None]}
    with pytest.raises(ValueError):
        shared_faces([base, run([0.7])])


def test_cut_requires_two_stable_shots_and_keeps_missing_faces():
    import transition

    rgb = torch.zeros((40, 3, 8, 8), dtype=torch.uint8)
    for invalid in (
        rgb,
        rgb.clone().index_fill_(0, torch.tensor([16]), 200),
        rgb.clone().index_fill_(0, torch.arange(5), 180),
    ):
        assert transition.detect(invalid)["first_post_frame"] is None
        with pytest.raises(ValueError, match="hard cut"):
            transition.require_cut(invalid)
    rgb[15:] = 150
    assert transition.require_cut(rgb) == 15
    scores = {
        k: {"per_frame": [0.1] * 15 + [0.8] * 25}
        for k in ("person", "market", "flowers", "arch", "fruit")
    }
    scores["face"] = {"per_frame": [0.9] * 15 + [None] * 12 + [0.7] * 13}
    run = {"file": "test.mp4", "frames": 40, "reference_scores": scores}
    result = transition.evaluate(run, transition.detect(rgb))
    assert result["post"]["frames"] == [16, 40]
    assert result["post_first_half_second"]["face"]["mean"] is None
    assert result["post"]["face"]["observed"] == 13
    assert result["post"]["face"]["longest_gap"] == 12
    assert result["face_delta"] == pytest.approx(-0.2)
    assert result["market_delta"] == pytest.approx(0.7)
    assert transition.evaluate(run, transition.detect(rgb[:25]))["post"] is None


def test_cut_motion_excludes_discontinuity_and_preserves_frame_indices():
    import motion
    from guard import measurements

    def model(a, b, **kwargs):
        return [torch.zeros_like(a[:, :2])]

    rgb = torch.zeros((28, 3, 128, 128), dtype=torch.uint8)
    rgb[13:] = 160
    result = motion.analyze(model, rgb, "cpu", 4, cut=13)
    assert result["warp_mae_8bit"]["mean"] < 1e-4
    assert result["speed_px"]["start_frames"] == [i for i in range(27) if i != 12]
    assert result["acceleration_px"]["start_frames"] == [i for i in range(26) if i not in (11, 12)]
    metrics = measurements(
        rgb.float() / 255,
        torch.zeros_like(rgb),
        lambda a, b, **kw: torch.ones(len(a)),
        exclude={12},
    )
    assert metrics["temporal_mae_8bit"] == 0
    assert len(metrics["temporal_error_per_pair"]) == 26


def test_post_comparison_uses_shared_detections_and_later_cut(monkeypatch, tmp_path):
    import motion
    import transition

    files, runs = [], []
    for i in (0, 1):
        f = tmp_path / f"{i}.mp4"
        f.write_bytes(bytes([i]))
        files.append(f)
        scores = {
            k: {"per_frame": [0.5] * 30}
            for k in ("person", "market", "flowers", "arch", "fruit", "face")
        }
        scores["face"]["per_frame"][20 + i] = None
        runs.append({"file": f.name, "frames": 30, "reference_scores": scores})

    def decode(f):
        rgb = torch.zeros((30, 3, 2, 2), dtype=torch.uint8)
        rgb[12 + int(f.stem) :] = 128
        return rgb

    monkeypatch.setattr(motion, "decode", decode)
    assert transition.compare(files, runs)["common_post"]["frames"] == [
        i for i in range(14, 31) if i not in (21, 22)
    ]
    monkeypatch.setattr(motion, "decode", lambda p: torch.zeros((30, 3, 2, 2), dtype=torch.uint8))
    assert transition.compare(files, runs)["common_post"] is None


def test_matched_transition_control_checks_profile_and_optimization_policy():
    import guard
    from reference_cases import CASES, CHECKSUMS

    case = CASES["transition"]

    def profile(enabled):
        return {
            "prompt": case["prompt"],
            "input_sha256": [{"kind": "image", "sha256": CHECKSUMS[k]} for k in case["images"]],
            "hardware": {"uuid": "test"},
            "revision": "model",
            "stages": {"denoise.denoise": {"reference_kv": {"blocks": 8}}},
            "options": {
                "sampler": "res20",
                "denoiser": "h3",
                "width": 512,
                "height": 288,
                "seed": case["seed"],
                "vram_profile": "7g",
                "compact_weights": True,
                "feature_threshold": 0.12 if enabled else 0,
                "detail_guard": enabled,
                "token_recompute": enabled,
                "motion_guard": enabled,
                "token_history": "int8" if enabled else None,
            },
        }

    profiles = [profile(False), profile(True), profile(True)]
    guard.check_inputs(profiles, "transition", "test")
    for key, value in (
        ("vram_profile", "14g"),
        ("detail_guard", False),
        ("token_history", "bf16"),
        ("feature_threshold", 0.14),
    ):
        invalid = profile(True)
        invalid["options"][key] = value
        with pytest.raises(ValueError):
            guard.check_inputs([profiles[0], invalid, profiles[2]], "transition", "test")


def test_no_reuse_face_boxes_exclude_missing_detections_and_stale_inputs():
    import guard

    ref = {"file": "full.mp4", "sha256": "control"}
    rectangles = [[0, 0, 22, 12], [2, 2, 6, 6], None, [0, 0, 4, 4]]
    quality = {
        "case": "transition",
        "runs": [{"file": ref["file"], "frames": 4, "face_boxes": rectangles}],
        "transition": {"runs": [ref]},
    }
    track = guard.control_track(quality, ref, (2, 4))
    assert track == [(2, rectangles[1]), (4, rectangles[3])]
    frames = torch.zeros(4, 3, 12, 22)
    frames[1, :, 2:6, 2:6] = 1
    frames[3, :, :4, :4] = 2
    crops = guard.face_crops(frames, track)
    assert crops.shape == (2, 3, 64, 64)
    assert crops.mean((1, 2, 3)).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="matching"):
        guard.control_track(quality, ref | {"sha256": "different"}, (2, 4))
    rectangles[1] = [-1, 0, 12, 14]
    with pytest.raises(ValueError, match="face box"):
        guard.control_track(quality, ref, (2, 4))


def test_new_transition_seeds_change_only_noise():
    import guard
    from reference_cases import CASES, TRANSITIONS

    assert [CASES[k]["seed"] for k in TRANSITIONS] == [48, 49, 50, 52]
    for k in TRANSITIONS:
        assert {**CASES[k], "seed": 48} == CASES["transition"]
    with pytest.raises(ValueError, match="quality report"):
        guard.control_track({"case": "cut49"}, {}, (1, 2), "cut50")


def test_fight_compares_the_two_roles_and_never_substitutes_the_opponent():
    import regions

    left = [100, 20, 40, 40, 0.98]
    right = [350, 25, 80, 80, 0.98]
    assert regions.largest_face([right], left_only=True) is None
    assert regions.largest_face([left, right], left_only=True) == regions.largest_face([left])
    anchors = torch.eye(2)
    swapped = anchors.flip(0)
    mixed = torch.stack((anchors[0], anchors[0]))
    features = torch.stack((anchors, swapped, mixed))
    result = regions.sparring_scores(features, anchors)
    assert result["roles_preserved"] == [1, 0, 0]
    assert result["fighter_left"] == [1, 0, 1]
    assert result["fighter_right"] == [1, 0, 0]
    assert result["role_margin"] == [1, -1, -1]


def test_trimmed_history_accounts_for_discarded_predictions():
    from r2v import check_history_traffic

    # Two captures, one replay, first layer resident on each pass.
    info = {
        "saved_layers": 6,
        "partial_calls": 3,
        "prefix_captures": 2,
        "prefix_replays": 1,
        "d2h_bytes": 400,
        "h2d_bytes": 200,
    }
    check_history_traffic(info, 100)
    info.update(d2h_bytes=280, omitted_d2h_bytes=120, h2d_bytes=160, omitted_h2d_bytes=40)
    check_history_traffic(info, 100)
    with pytest.raises(AssertionError):
        check_history_traffic({**info, "d2h_bytes": 279, "h2d_bytes": 161}, 100)
