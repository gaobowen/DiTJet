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
