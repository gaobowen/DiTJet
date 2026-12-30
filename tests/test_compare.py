import json
from pathlib import Path
from runpy import run_path

import pytest

compare = run_path(str(Path(__file__).parents[1] / "benchmarks" / "compare.py"))["compare"]


def test_compare_checks_inputs_counts_refiner_and_decouples_verification(tmp_path):
    paths = [tmp_path / name for name in ("before.json", "after.json")]
    layer = {"h2d_bytes": 2**30, "h2d_ms": 1000}
    denoise = {
        "seconds": 10,
        "prepare_seconds": 4,
        "peak_allocated_mib": 100,
        "peak_reserved_mib": 120,
        "plan": {"swapped": 2},
        "layers": [layer] * 4,
    }
    verify = {"seconds": 5, "peak_allocated_mib": 0}
    report = {
        "workflow": "t2va",
        "revision": "same",
        "hardware": {"uuid": "device"},
        "options": {"seed": 42},
        "prompt": "test",
        "elapsed_s": 20,
        "stages": {"verify": verify, "denoise.denoise": denoise},
    }
    for path in paths:
        path.with_suffix(".mp4").write_bytes(b"matching")
    paths[0].write_text(json.dumps(report))
    report["options"]["full_verify"] = False
    report["options"].update(int8_cache="cache", int8_kernel="auto")
    denoise["prepare_seconds"] = 1
    report["elapsed_s"] = 15
    verify["seconds"] = 0
    denoise["layers"] = [layer]
    denoise["refiner"] = {"layers": [layer]}
    paths[1].write_text(json.dumps(report))
    result = compare(paths)
    assert result["identical_mp4"]
    assert result["runs"][1]["peak_reserved_mib"] == 120
    delta = result["runs"][1]["reduction_percent"]
    assert delta["prepare_s"] == 75
    assert delta["verify_s"] == 100
    assert delta["swap_h2d_gib"] == delta["swap_h2d_s"] == 50
    assert delta["excluding_verify_s"] == 0
    report["options"]["seed"] = 43
    paths[1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)
    report["workflow"] = "ref2va"
    paths[0].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="media hashes"):
        compare(paths)
    for i, path in enumerate(paths):
        report["input_sha256"] = [{"kind": "image", "sha256": str(i) * 64}]
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)
