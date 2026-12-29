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
