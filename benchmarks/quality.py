"""Score every decoded frame with MUSIQ and compare aligned RGB frames to a baseline."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import av
import numpy as np
import torch

MUSIQ_SHA256 = "e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa"


def load_model(weights, device):
    from pyiqa.archs.musiq_arch import MUSIQ

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MUSIQ_SHA256:
            raise ValueError("Expected the pinned MUSIQ KonIQ-10k checkpoint")
        stream.seek(0)
        tensors = torch.load(stream, map_location="cpu", weights_only=True)
    model = MUSIQ(pretrained=False, num_class=1)
    model.load_state_dict(tensors, strict=True)
    return model.to(device).eval()


def batches(clip, batch_size, device):
    frames = clip.decode(video=0)
    while batch := list(islice(frames, batch_size)):
        if any(frame.pts is None for frame in batch):
            raise ValueError("Missing frame timestamp")
        timestamps = [frame.pts * frame.time_base for frame in batch]
        rgb = np.stack([frame.to_ndarray(format="rgb24") for frame in batch])
        yield timestamps, torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)


def summarize(path, scores, similarities, errors):
    if not scores or not np.isfinite(scores).all() or not np.isfinite(similarities).all():
        raise ValueError(f"Empty or non-finite scores for {path}")
    return {
        "file": path.name,
        "frames": len(scores),
        "musiq_mean": float(np.mean(scores)),
        "musiq_p05": float(np.percentile(scores, 5)),
        "musiq_p95": float(np.percentile(scores, 95)),
        "musiq_per_frame": scores,
        "ssim_rgb_mean": float(np.mean(similarities)),
        "ssim_rgb_min": min(similarities),
        "matched_frames": errors.count(0),
        "max_rgb_error_8bit": max(errors),
    }


@torch.inference_mode()
def score(paths, model, device, batch_size, ssim):
    measurements = [([], [], []) for _ in paths]
    with ExitStack() as stack:
        clips = [stack.enter_context(av.open(str(path))) for path in paths]
        readers = [batches(clip, batch_size, device) for clip in clips]
        for batch in zip(*readers, strict=True):
            timestamps, ref = batch[0]
            baseline = ref.float().div_(255)
            for (times, pixels), (scores, similarities, errors) in zip(batch, measurements):
                if times != timestamps or ref.shape != pixels.shape:
                    raise ValueError("Frame timestamps or dimensions differ")
                rgb = pixels.float().div_(255)
                scores.extend(model(rgb).reshape(-1).tolist())
                similarities.extend(ssim(rgb, baseline, data_range=1.0).reshape(-1).tolist())
                errors.extend((pixels.short() - ref.short()).abs().amax((1, 2, 3)).tolist())
    return [summarize(path, *data) for path, data in zip(paths, measurements)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=Path("models/quality/musiq_koniq_ckpt-e95806b9.pth")
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or torch.cuda.device_count() != 1:
        parser.error("Use a positive batch size and expose exactly one GPU")
    if args.output.exists():
        raise FileExistsError(args.output)

    from pyiqa.archs.ssim_arch import ssim
    from pyiqa.version import __version__

    device = torch.device("cuda", 0)
    model = load_model(args.weights, device)
    runs = score([args.baseline, *args.candidates], model, device, args.batch_size, ssim)
    result = {
        "model": "MUSIQ KonIQ-10k",
        "sha256": MUSIQ_SHA256,
        "pyiqa": __version__,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "reference": args.baseline.name,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    for run in runs:
        print({k: v for k, v in run.items() if k != "musiq_per_frame"})


if __name__ == "__main__":
    main()
