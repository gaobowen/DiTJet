"""Compare matching video benchmark profiles, including pre-cache builds."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def settings(report):
    inputs = report.get("input_sha256", [])
    if report["workflow"] != "t2va" and not inputs:
        raise ValueError("Missing conditioning media hashes")
    options = dict(report["options"])
    for key in ("full_verify", "int8_cache", "int8_kernel"):
        options.pop(key, None)
    # Older profiles predate the optional reference-image setting.
    options.setdefault("reference_image_short_edge", None)
    return {k: report[k] for k in ("revision", "prompt", "hardware", "workflow")} | {
        "options": options,
        "input_sha256": inputs,
    }


def summarize(path, report):
    stages = report["stages"]
    denoise = stages["denoise.denoise"]
    verify = stages["verify"]
    # Older builds streamed the refiner as the first two denoising blocks.
    layers = denoise.get("refiner", {}).get("layers", []) + denoise["layers"]
    with path.with_suffix(".mp4").open("rb") as video:
        digest = hashlib.file_digest(video, "sha256").hexdigest()
    result = {
        "file": path.name,
        "mp4_sha256": digest,
        "cache_hits": verify.get("cache_hits", 0),
        "int8_cache": denoise.get("int8_cache"),
        "int8_calls": denoise.get("int8_calls"),
        "prepare_s": denoise.get("prepare_seconds"),
        "int8_kernel": report["options"].get("int8_kernel", "torch"),
        "verify_s": verify["seconds"],
        "denoise_s": denoise["seconds"],
        "swap_h2d_gib": sum(layer["h2d_bytes"] for layer in layers) / 2**30,
        "swap_h2d_s": sum(layer["h2d_ms"] for layer in layers) / 1000,
        "swapped_layers": denoise["plan"]["swapped"],
        "peak_allocated_mib": max(s["peak_allocated_mib"] for s in stages.values()),
        "peak_reserved_mib": max(
            (s["peak_reserved_mib"] for s in stages.values() if "peak_reserved_mib" in s),
            default=None,
        ),
        "excluding_verify_s": report["elapsed_s"] - verify["seconds"],
        "total_s": report["elapsed_s"],
    }
    # Optional external samples recorded with nvidia-smi --query-gpu=timestamp,
    # index,memory.used,utilization.gpu,power.draw --format=csv,nounits.
    samples = path.with_suffix(".gpu.csv")
    if samples.is_file():
        with samples.open() as stream:
            rows = csv.reader(stream)
            next(rows)
            result["device_sample_peak_mib"] = max(int(row[2]) for row in rows)
    return result


def compare(paths):
    reports = [json.loads(p.read_text()) for p in paths]
    common = settings(reports[0])
    if any(settings(r) != common for r in reports[1:]):
        raise ValueError("Model, hardware, prompt or inference settings differ")
    runs = [summarize(p, r) for p, r in zip(paths, reports)]
    for run in runs[1:]:
        run["reduction_percent"] = {
            key: 100 * (1 - run[key] / runs[0][key])
            for key in (
                "verify_s",
                "prepare_s",
                "denoise_s",
                "swap_h2d_gib",
                "swap_h2d_s",
                "excluding_verify_s",
                "total_s",
            )
            if runs[0][key] and run[key] is not None
        }
    return {
        **common,
        "identical_mp4": len({r["mp4_sha256"] for r in runs}) == 1,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare([args.baseline, *args.candidates]), indent=2))
