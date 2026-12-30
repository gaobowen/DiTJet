"""Reference appearance and fixed-layout diagnostics for the H3 benchmark cases."""

import hashlib
import itertools

import numpy as np
import torch

# Half-open boxes in 512 x 288 coordinates, selected from the market reference.
LANDMARKS = {
    "fruit": (0, 122, 128, 250),
    "arch": (192, 24, 320, 152),
    "flowers": (384, 104, 512, 232),
}
YUNET = "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
THRESHOLD = 0.8


def summary(values):
    valid = [v for v in values if v is not None]
    if not values or not np.isfinite(valid).all():
        raise ValueError("Expected a nonempty sequence of finite values or missing detections")
    gaps = (
        len(list(group))
        for missing, group in itertools.groupby(values, lambda x: x is None)
        if missing
    )
    return {
        "mean": float(np.mean(valid)) if valid else None,
        "p05": float(np.percentile(valid, 5)) if valid else None,
        "observed": len(valid),
        "longest_gap": max(gaps, default=0),
        "per_frame": values,
    }


def shared_faces(runs):
    """Compare face appearance on exactly the same frame indices across all clips."""
    traces = [run["reference_scores"]["face"]["per_frame"] for run in runs]
    shared = [
        i
        for i, values in enumerate(zip(*traces, strict=True))
        if all(v is not None for v in values)
    ]
    return {
        "frames": [i + 1 for i in shared],
        "means": [
            float(np.mean([trace[i] for i in shared])) if shared else None for trace in traces
        ],
    }


def largest_face(detections):
    """Return a padded, square crop around the largest qualifying face."""
    if detections is None:
        return None
    keep = [row for row in detections if row[-1] >= THRESHOLD and min(row[2:4]) >= 32]
    if not keep:
        return None
    x, y, w, h = max(keep, key=lambda row: row[2] * row[3])[:4]
    size = min(288, round(1.4 * max(w, h)))
    left = max(0, min(512 - size, round(x + (w - size) / 2)))
    top = max(0, min(288 - size, round(y + (h - size) / 2)))
    return left, top, left + size, top + size


def crop(rgb, box):
    x, y, right, bottom = box
    return rgb[..., y:bottom, x:right]


class RegionScorer:
    """Use one DINOv2 model for full references, face crops and scene landmarks."""

    def __init__(self, paths, encode, device, yunet):
        from PIL import Image
        from torchvision.transforms import functional as tv

        self.encode = encode
        self.targets = {}
        self.meta = {"images": [], "landmarks": {}}
        self.detector = None
        for path in paths:
            with Image.open(path) as image:
                rgb = tv.pil_to_tensor(image.convert("RGB"))[None].to(device)
            self.targets[path.stem] = encode(rgb)
            self.meta["images"].append(
                {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
            # Fixed-size regional comparisons use the same pixel grid on both sides.
            rgb = tv.resize(rgb, [288, 512], antialias=True)
            if path.stem == "market":
                self.meta["landmarks"] = LANDMARKS
                for key, box in LANDMARKS.items():
                    self.targets[key] = encode(crop(rgb, box))
            if path.stem == "person":
                import cv2

                if hashlib.sha256(yunet.read_bytes()).hexdigest() != YUNET_SHA256:
                    raise ValueError("YuNet detector checksum mismatch")
                self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (512, 288), THRESHOLD)
                boxes = self.faces(rgb)
                if boxes[0] is None:
                    raise ValueError("No face detected in the reference")
                self.meta["face"] = {
                    "file": yunet.name,
                    "sha256": YUNET_SHA256,
                    "threshold": THRESHOLD,
                    "min_side": 32,
                    "reference_box": boxes[0],
                    "opencv": cv2.__version__,
                }
                self.targets["face"] = encode(crop(rgb, boxes[0]))

    def faces(self, rgb):
        bgr = rgb.permute(0, 2, 3, 1).flip(-1).contiguous().cpu().numpy()
        return [largest_face(self.detector.detect(frame)[1]) for frame in bgr]

    def __call__(self, rgb):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as tv

        if rgb.shape[-2:] != (288, 512):
            raise ValueError("Reference cases require 512 x 288 frames")

        def cosine(features, key):
            return (features * self.targets[key]).sum(-1).clamp(-1, 1).tolist()

        full = self.encode(rgb)
        scores = {key: cosine(full, key) for key in ("person", "market") if key in self.targets}
        for key, box in self.meta["landmarks"].items():
            scores[key] = cosine(self.encode(crop(rgb, box)), key)
        if self.detector is not None:
            boxes = self.faces(rgb)
            face_frames = [
                tv.resize(crop(frame, box), [256, 256], InterpolationMode.BICUBIC, antialias=True)
                for frame, box in zip(rgb, boxes, strict=True)
                if box is not None
            ]
            values = iter(
                cosine(self.encode(torch.stack(face_frames)), "face") if face_frames else []
            )
            scores["face"] = [next(values) if box is not None else None for box in boxes]
            scores["face_boxes"] = boxes
        return scores
