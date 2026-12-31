"""Score frame quality, RGB fidelity to a baseline and similarity to a reference image."""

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
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_FILES = {
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}


def reference_digest(reference, videos):
    """Check the conditioning image when a benchmark profile accompanies the video."""
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    for video in videos:
        profile = video.with_suffix(".json")
        if profile.is_file():
            inputs = json.loads(profile.read_text()).get("input_sha256", [])
            images = {item["sha256"] for item in inputs if item["kind"] == "image"}
            if images and digest not in images:
                raise ValueError(f"Reference image differs from the input recorded in {profile}")
    return digest


@torch.inference_mode()
def dino_encoder(root, device):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as tv
    from transformers import Dinov2Model

    for name, expected in DINO_FILES.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected DINOv2 file: {name}")
    model = Dinov2Model.from_pretrained(root, local_files_only=True, use_safetensors=True)
    model.to(device).eval()

    @torch.inference_mode()
    def encode(rgb):
        # Use the same 256px short edge and 224px center crop for both inputs.
        resized = tv.resize(rgb, 256, InterpolationMode.BICUBIC, antialias=True)
        pixels = tv.center_crop(resized, 224).float().div_(255)
        pixels = tv.normalize(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        cls = model(pixel_values=pixels).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=-1)

    return encode


def reference_scorer(root, reference, device):
    from PIL import Image
    from torchvision.transforms import functional as tv

    encode = dino_encoder(root, device)
    with Image.open(reference) as image:
        target = encode(tv.pil_to_tensor(image.convert("RGB"))[None].to(device))

    def similarity(rgb):
        return (encode(rgb) * target).sum(-1).clamp(-1, 1)

    return similarity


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


def summarize(path, scores, similarities, errors, reference=None):
    if not scores or not np.isfinite(scores).all() or not np.isfinite(similarities).all():
        raise ValueError(f"Empty or non-finite scores for {path}")
    result = {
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
    if reference:
        if len(reference) != len(scores) or not np.isfinite(reference).all():
            raise ValueError(f"Invalid reference scores for {path}")
        result["reference_cosine"] = {
            "mean": float(np.mean(reference)),
            "p05": float(np.percentile(reference, 5)),
            "first": reference[0],
            "last": reference[-1],
            "per_frame": reference,
        }
    return result


@torch.inference_mode()
def score(paths, model, device, batch_size, ssim, reference=None, regions=None):
    measurements = [([], [], [], []) for _ in paths]
    regional = [{} for _ in paths]
    with ExitStack() as stack:
        clips = [stack.enter_context(av.open(str(path))) for path in paths]
        readers = [batches(clip, batch_size, device) for clip in clips]
        for batch in zip(*readers, strict=True):
            timestamps, ref = batch[0]
            baseline = ref.float().div_(255)
            for (times, pixels), (scores, similarities, errors, cosines), series in zip(
                batch, measurements, regional, strict=True
            ):
                if times != timestamps or ref.shape != pixels.shape:
                    raise ValueError("Frame timestamps or dimensions differ")
                rgb = pixels.float().div_(255)
                scores.extend(model(rgb).reshape(-1).tolist())
                similarities.extend(ssim(rgb, baseline, data_range=1.0).reshape(-1).tolist())
                errors.extend((pixels.short() - ref.short()).abs().amax((1, 2, 3)).tolist())
                if reference is not None:
                    cosines.extend(reference(pixels).tolist())
                if regions is not None:
                    for name, values in regions(pixels).items():
                        series.setdefault(name, []).extend(values)
    runs = [summarize(path, *data) for path, data in zip(paths, measurements, strict=True)]
    if regions is not None:
        from regions import summary

        for run, series in zip(runs, regional, strict=True):
            if any(len(values) != run["frames"] for values in series.values()):
                raise ValueError("Region measurement count differs from frame count")
            if "face_boxes" in series:
                run["face_boxes"] = series.pop("face_boxes")
            run["reference_scores"] = {k: summary(v) for k, v in series.items()}
    return runs


def main():
    from reference_cases import CASES, TRANSITIONS, check_profile, images
    from regions import YUNET, RegionScorer, shared_faces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=Path("models/quality/musiq_koniq_ckpt-e95806b9.pth")
    )
    parser.add_argument("--batch-size", type=int, default=4)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reference-image", type=Path)
    reference.add_argument("--case", choices=CASES)
    parser.add_argument("--yunet", type=Path, default=Path("models/quality") / YUNET)
    parser.add_argument("--dino-dir", type=Path, default=Path("models/quality/dinov2-base"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or torch.cuda.device_count() != 1:
        parser.error("Use a positive batch size and expose exactly one GPU")
    if args.output.exists():
        raise FileExistsError(args.output)

    from pyiqa.archs.ssim_arch import ssim
    from pyiqa.version import __version__

    device = torch.device("cuda", 0)
    paths = [args.baseline, *args.candidates]
    regions = None
    if args.case:
        for path in paths:
            check_profile(args.case, json.loads(path.with_suffix(".json").read_text()))
        regions = RegionScorer(
            images(args.case),
            dino_encoder(args.dino_dir, device),
            device,
            args.yunet,
            sparring=args.case == "fight",
        )
    digest = reference_digest(args.reference_image, paths) if args.reference_image else None
    model = load_model(args.weights, device)
    scorer = None
    if args.reference_image:
        scorer = reference_scorer(args.dino_dir, args.reference_image, device)
    runs = score(paths, model, device, args.batch_size, ssim, scorer, regions)
    result = {
        "model": "MUSIQ KonIQ-10k",
        "sha256": MUSIQ_SHA256,
        "pyiqa": __version__,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "reference": args.baseline.name,
        "runs": runs,
    }
    if args.reference_image:
        result["reference_image"] = {
            "file": args.reference_image.name,
            "sha256": digest,
            "encoder": "facebook/dinov2-base",
            "revision": DINO_REVISION,
        }
    if regions is not None:
        result["case"] = args.case
        result["references"] = {
            **regions.meta,
            "encoder": "facebook/dinov2-base",
            "revision": DINO_REVISION,
        }
        if "face" in regions.meta:
            result["shared_faces"] = shared_faces(runs)
        if args.case in TRANSITIONS:
            from transition import compare

            result["transition"] = compare(paths, runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    for run in runs:
        if regions is not None:
            print(
                run["file"],
                "MUSIQ",
                run["musiq_mean"],
                {
                    name: (stats["mean"], stats["observed"])
                    for name, stats in run["reference_scores"].items()
                },
            )
            continue
        print(
            {k: v for k, v in run.items() if k not in ("musiq_per_frame", "reference_cosine")},
            "reference cosine",
            run.get("reference_cosine", {}).get("mean"),
        )


if __name__ == "__main__":
    main()
