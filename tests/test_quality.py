import json
from pathlib import Path
from runpy import run_path

import pytest
import torch

quality = run_path(str(Path(__file__).parents[1] / "benchmarks" / "quality.py"))


def test_frame_score_summarizes_all_frames():
    row = quality["summarize"](Path("fox.mp4"), [50.0, 70.0], [1.0, 0.9], [0, 4])
    assert row["musiq_mean"] == 60.0
    assert row["ssim_rgb_mean"] == pytest.approx(0.95)
    assert row["matched_frames"] == 1
    assert row["max_rgb_error_8bit"] == 4
    with pytest.raises(ValueError, match="non-finite"):
        quality["summarize"](Path("bad.mp4"), [float("nan")], [0], [0])


def test_quality_rejects_misaligned_video(monkeypatch):
    from contextlib import nullcontext
    from fractions import Fraction

    import av

    class Clip:
        def __init__(self, source):
            self.source = source

        def decode(self, video):
            frame = av.VideoFrame(16, 16, format="rgb24")
            frame.pts = int(self.source)
            frame.time_base = Fraction(1, 24)
            yield frame

    monkeypatch.setattr(av, "open", lambda source: nullcontext(Clip(source)))
    with pytest.raises(ValueError, match="timestamps"):
        quality["score"](
            [Path("0"), Path("1")],
            lambda x: torch.ones(1),
            "cpu",
            1,
            lambda *args, **kw: torch.ones(1),
        )


def test_reference_score_is_separate_from_baseline_similarity():
    row = quality["summarize"](Path("x.mp4"), [65, 65], [1, 1], [0, 0], [0.8, 0.6])
    assert row["ssim_rgb_mean"] == 1
    assert row["reference_cosine"]["mean"] == pytest.approx(0.7)
    assert row["reference_cosine"]["last"] == 0.6
    with pytest.raises(ValueError, match="reference"):
        quality["summarize"](Path("x.mp4"), [65, 65], [1, 1], [0, 0], [0.5])


def test_reference_digest_checks_each_conditioning_image(tmp_path):
    reference = tmp_path / "subject.png"
    reference.write_bytes(b"one")
    clips = [tmp_path / "before.mp4", tmp_path / "after.mp4"]
    check = quality["reference_digest"]
    digest = check(reference, clips)
    profile = {"input_sha256": [{"kind": "image", "sha256": digest}]}
    clips[1].with_suffix(".json").write_text(json.dumps(profile))
    assert check(reference, clips) == digest
    reference.write_bytes(b"two")
    with pytest.raises(ValueError, match="Reference image differs"):
        check(reference, clips)
