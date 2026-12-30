"""Single-device H3 smoke benchmark. Select exactly one GPU with CUDA_VISIBLE_DEVICES."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import av
import numpy as np
import torch

from ditjet import Options, generate
from ditjet.config import INT8_KERNELS

PROMPT = (
    "A cinematic wildlife shot of a red fox walking slowly from left to right "
    "across a shallow forest stream. Its paws splash gently and send out small "
    "ripples. The camera tracks smoothly at the animal's eye level. Morning "
    "sunlight filters through pine trees. Only natural sounds of running water, "
    "soft splashes and birds in the distance."
)


def check_media(path, options):
    levels, changes, timestamps = [], [], []
    last = None
    with av.open(str(path)) as clip:
        assert len(clip.streams.video) == 1 and len(clip.streams.audio) == 1
        video, audio = clip.streams.video[0], clip.streams.audio[0]
        assert video.average_rate == 24
        assert (video.codec_context.width, video.codec_context.height) == (
            options.width,
            options.height,
        )
        assert audio.codec_context.sample_rate == 32000 and audio.codec_context.channels == 2
        for frame in clip.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24").astype(np.float32)
            levels.append(float(rgb.std()))
            timestamps.append(frame.time)
            if last is not None:
                changes.append(float(np.abs(rgb - last).mean()))
            last = rgb
    with av.open(str(path)) as clip:
        samples = np.concatenate([frame.to_ndarray() for frame in clip.decode(audio=0)], axis=-1)
    assert len(timestamps) == options.aligned_frames
    assert np.allclose(np.diff(timestamps), 1 / 24, atol=0.001)
    assert abs(samples.shape[-1] / 32000 - len(timestamps) / 24) < 0.1
    assert np.isfinite(samples).all()
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 0 and np.mean(levels) > 1 and np.mean(changes) > 0.01
    return {
        "frames": len(timestamps),
        "fps": 24,
        "seconds": len(timestamps) / 24,
        "channels": 2,
        "sample_rate": 32000,
        "audio_rms": rms,
        "mean_pixel_std": float(np.mean(levels)),
        "mean_frame_change": float(np.mean(changes)),
        "file_bytes": path.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/MiniMax-H3"))
    parser.add_argument("--output", type=Path, default=Path("outputs/h3.mp4"))
    parser.add_argument("--image", type=Path, help="Use a first frame for the keyframe workflow")
    parser.add_argument("--reference", action="append", default=[], metavar="TYPE=FILE")
    parser.add_argument("--reference-image-short-edge", type=int)
    parser.add_argument(
        "--allocator-mib", type=int, help="Limit the PyTorch CUDA allocator for this test"
    )
    parser.add_argument("--vram-mib", type=int, default=7168)
    parser.add_argument("--reserve-mib", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--quantization", default=Options.quantization)
    parser.add_argument("--text-quantization", default=Options.text_quantization)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--full-verify", action="store_true")
    parser.add_argument("--int8-cache", type=Path)
    parser.add_argument("--int8-kernel", choices=INT8_KERNELS, default=Options.int8_kernel)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    root, output = args.pop("model_dir"), args.pop("output")
    image, refs = args.pop("image"), args.pop("reference")
    inputs = [("first", image)] if image else []
    inputs.extend(entry.split("=", 1) for entry in refs)
    digests = []
    for kind, path in inputs:
        with Path(path).open("rb") as stream:
            digests.append(
                {"kind": kind, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
            )
    limit = args.pop("allocator_mib")
    options = Options(**args)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU via CUDA_VISIBLE_DEVICES")
    profile = output.with_suffix(".json")
    if profile.exists():
        raise FileExistsError(profile)
    props = torch.cuda.get_device_properties(0)
    if limit is not None:
        fraction = limit * 2**20 / props.total_memory
        if not 0 < fraction <= 1:
            parser.error("--allocator-mib must be positive and fit the visible GPU")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    env = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": props.name,
        "uuid": str(props.uuid),
        "allocator_limit_mib": limit,
    }
    print(json.dumps(env), options, flush=True)
    start = time.perf_counter()
    report = generate(root, PROMPT, output, options=options, image=image, references=refs)
    report.update(
        elapsed_s=time.perf_counter() - start, hardware=env, prompt=PROMPT, input_sha256=digests
    )
    profile.write_text(json.dumps(report, indent=2) + "\n")
    report["media"] = check_media(output, options)
    profile.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_s": report["elapsed_s"],
                "media": report["media"],
                "peak_mib": max(s["peak_allocated_mib"] for s in report["stages"].values()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
