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
    report["options"].update(text_quantization="int4", ref_kv_blocks=8, qkv_chunk=4096)
    paths[1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)
    result = compare(paths, p0=True)
    assert result["runs"][1]["text_quantization"] == "int4"
    assert result["runs"][1]["ref_kv_blocks"] == 8
    assert "qkv_chunk" not in result["options"]
    report["options"]["seed"] = 43
    paths[1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths, p0=True)
    report["workflow"] = "ref2va"
    paths[0].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="media hashes"):
        compare(paths)
    for i, path in enumerate(paths):
        report["input_sha256"] = [{"kind": "image", "sha256": str(i) * 64}]
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)


def test_compare_convrot_receipts_count_extra_verification_once(tmp_path):
    paths = [tmp_path / "old.json", tmp_path / "new.json"]
    old = {
        "revision": "h3",
        "workflow": "ref2va",
        "recipe": "omniref",
        "hardware": {"uuid": "4"},
        "input_sha256": [{"kind": "image", "sha256": "abc"}],
        "prompt": "fox",
        "assets": {"omni": ["hub", "rev", "data", "def"]},
        "options": {"quantization": "bf16", "steps": 9},
        "stages": {
            "verify": {"seconds": 1, "peak_allocated_mib": 0},
            "denoise.denoise": {
                "seconds": 8,
                "layers": [],
                "peak_allocated_mib": 20,
                "plan": {"swapped": 0},
            },
        },
        "elapsed_s": 10,
        "extra_weights_sha256_s": 50,
        "with_extra_sha256_s": 60,
    }
    for p in paths:
        p.with_suffix(".mp4").write_bytes(b"same")
    paths[0].write_text(json.dumps(old))
    new = old.copy()
    del new["assets"]
    new.update(
        denoiser_weights={
            "repo": "hub",
            "revision": "rev",
            "filename": "data",
            "sha256": "def",
            "size": 10,
        },
        extra_weights_sha256_s=0.5,
        with_extra_sha256_s=10.5,
    )
    new["stages"]["verify"].update(seconds=1.5, denoiser={"cache_hits": 1})
    new["options"].update(denoiser="fasth3-omniref-r2v", sampler="pdd8", quantization="int8")
    paths[1].write_text(json.dumps(new))
    a, b = compare(paths)["runs"]
    assert a["total_s"] == 60 and b["total_s"] == 10.5
    assert a["excluding_verify_s"] == b["excluding_verify_s"] == 9
    new["denoiser_weights"]["sha256"] = "differs"
    paths[1].write_text(json.dumps(new))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)


def test_mixed_comparison_keeps_text_and_kv_settings(tmp_path):
    paths = [tmp_path / name for name in ("before.json", "after.json")]
    profile = {
        "workflow": "ref2va",
        "revision": "same",
        "hardware": {"uuid": "device"},
        "input_sha256": [{"kind": "image", "sha256": "content"}],
        "options": {"quantization": "int8", "ref_kv_blocks": 8, "text_quantization": "int4"},
        "prompt": "test",
        "elapsed_s": 2,
        "stages": {
            "verify": {"seconds": 0, "peak_allocated_mib": 0},
            "denoise.denoise": {
                "seconds": 1,
                "peak_allocated_mib": 10,
                "plan": {"swapped": 3},
                "layers": [],
            },
        },
    }
    for path in paths:
        path.with_suffix(".mp4").write_bytes(b"test")
    paths[0].write_text(json.dumps(profile))
    profile["options"].update(quantization="mixed-int4", int4_edge_blocks=4, joint_kv=True)
    paths[1].write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="settings differ"):
        compare(paths)
    result = compare(paths, mixed=True)
    assert result["runs"][1]["quantization"] == "mixed-int4"
    assert result["runs"][1]["joint_kv"]
    for field, value in (("ref_kv_blocks", 6), ("text_quantization", "bf16")):
        changed = profile | {"options": profile["options"] | {field: value}}
        paths[1].write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="settings differ"):
            compare(paths, mixed=True)


def test_feature_comparison_keeps_precision_and_inputs():
    settings = run_path(str(Path(__file__).parents[1] / "benchmarks" / "compare.py"))["settings"]
    profile = {
        "revision": "h3",
        "workflow": "ref2va",
        "hardware": {"uuid": "gpu"},
        "prompt": "A bicycle moves.",
        "input_sha256": [{"kind": "image", "sha256": "same"}],
        "options": {"quantization": "mixed-int4", "sampler": "res20", "seed": 42},
    }
    candidate = profile | {
        "options": profile["options"]
        | {"feature_threshold": 0.12, "fast_attention": True, "fast_ffn": True}
    }
    assert settings(candidate) != settings(profile)
    assert settings(candidate, features=True) == settings(profile, features=True)
    candidate["options"]["quantization"] = "int8"
    assert settings(candidate, features=True) != settings(profile, features=True)
