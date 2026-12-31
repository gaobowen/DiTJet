"""Spatial transport between adjacent RES passes on the same latent frame."""

import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


@dataclass
class FaceAnchor:
    rows: torch.Tensor
    center: tuple[float, float]


def image_rows(refs, latents, patch, condition, detect):
    """Map a detected reference face to its original packed visual token indices."""
    ph, pw = patch
    offset = 0
    bank = None
    best = 0
    visual = (r for r in refs if r.kind != "audio")
    for ref, latent in zip(visual, latents, strict=True):
        frames, height, width = latent.shape[-3:]
        h, w = height // ph, width // pw
        n = frames * h * w
        if ref.kind == "image":
            for x, y, right, bottom in detect(ref.image):
                score = (right - x) * (bottom - y)
                if score > best:
                    rows = condition[offset : offset + h * w].reshape(h, w)
                    roi = rows[
                        int(y * h) : max(int(y * h) + 1, round(bottom * h)),
                        int(x * w) : max(int(x * w) + 1, round(right * w)),
                    ].flatten()
                    bank = FaceAnchor(roi, (float((x + right) / 2), float((y + bottom) / 2)))
                    best = score
        offset += n
    if offset != condition.numel():
        raise ValueError("Reference token geometry does not match the packed video")
    return bank


def check_detector(path):
    """Reject missing dependencies or incorrect weights before loading H3."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != YUNET_SHA256:
        raise ValueError("YuNet detector checksum mismatch")
    if importlib.util.find_spec("cv2") is None:
        raise RuntimeError("Face protection needs OpenCV. Install the DiTJet face extra.")


def reference_face(state, patch, condition, path):
    """Run YuNet on input images only. No detector is used on generated frames."""
    import cv2
    import numpy as np

    detector = cv2.FaceDetectorYN.create(str(path), "", (512, 512), 0.8)

    def detect(image):
        rgb = np.asarray(image)
        h, w = rgb.shape[:2]
        detector.setInputSize((w, h))
        boxes = detector.detect(np.ascontiguousarray(rgb[..., ::-1]))[1]
        if boxes is not None:
            for x, y, width, height, *_ in boxes:
                if min(width, height) >= 32:
                    yield (
                        max(0, x / w),
                        max(0, y / h),
                        min(1, (x + width) / w),
                        min(1, (y + height) / h),
                    )

    return image_rows(
        state.get("normalized_references") or (),
        state.get("condition_latents") or (),
        patch,
        condition,
        detect,
    )


def face_track(current, reference, h, w, center=None):
    """Locate the reference subject in the second shot without a fixed screen position."""
    # Average the reference tokens after removing the image-wide common feature.
    post = F.normalize(current - current.mean(1, keepdim=True), dim=-1)
    proto = F.normalize(reference.mean(0), dim=0)
    similarity = (post @ proto).view(1, 1, -1, h, w)
    # Smooth across one five-frame VAE period to suppress phase-dependent peaks.
    padding = tuple(
        min(limit, (size - 1) // 2)
        for size, limit in zip(similarity.shape[-3:], (2, 1, 1), strict=True)
    )
    kernel = tuple(2 * k + 1 for k in padding)
    heat = F.avg_pool3d(similarity, kernel, 1, padding, count_include_pad=False).view(-1, h * w)
    if center is not None:
        # A weak positional prior resolves ambiguous background matches.
        # Keep the same reference across all frames of this shot.
        pos = torch.arange(h * w, device=current.device)
        x = (pos % w + 0.5) / w
        y = (pos // w + 0.5) / h
        distance = (x - center[0]).square() + (y - center[1]).square()
        heat = heat + heat.mean(0) - 1.5 * distance
    tracks = heat.argmax(1)
    mask = torch.zeros_like(similarity).view(-1, h * w)
    mask.scatter_(1, tracks[:, None], 1)
    return F.max_pool2d(mask.view(-1, 1, h, w), 5, 1, 2).view(-1, h * w).bool(), tracks


@dataclass
class Transport:
    rows: torch.Tensor
    source: torch.Tensor
    alpha: torch.Tensor

    def apply(self, video):
        """Interpolate only the rows reused in this step. Never mutate a saved snapshot."""
        if not self.rows.numel():
            return
        video.index_copy_(0, self.rows, self.interpolate(video))

    def interpolate(self, video):
        dst = video.index_select(0, self.rows).float()
        src = video.index_select(0, self.source).float()
        return torch.lerp(dst, src, self.alpha[:, None]).to(video.dtype)


def match(current, previous, h, w, active, offset, decision):
    """Fit a fractional backward shift along a local spatial edge.

    For each unused token, minimize the feature error to a linear mixture
    of its previous value and one of four adjacent tokens. Reject weak
    matches. All offsets stay inside the same frame.
    """
    n, area, _ = current.shape
    base = torch.arange(n * area, device=current.device)
    keep = torch.ones_like(base, dtype=torch.bool)
    keep[active.flatten() - offset] = False
    rows = base[keep]
    old = F.normalize(previous.flatten(0, 1), dim=1)
    center = old[rows]
    delta = F.normalize(current.flatten(0, 1)[rows], dim=1) - center
    x, y = rows % w, rows % area // w
    gain = torch.zeros_like(rows, dtype=torch.float32)
    source, alpha = rows, gain
    for shift, valid in ((-1, x > 0), (1, x + 1 < w), (-w, y > 0), (w, y + 1 < h)):
        neighbor = torch.where(valid, rows + shift, rows)
        diff = old[neighbor] - center
        norm = diff.square().sum(-1).clamp_min_(1e-8)
        dot = (diff * delta).sum(-1)
        weight = (dot / norm).clamp(0, 0.25)
        improvement = weight * (2 * dot - weight * norm)
        better = improvement > gain
        source = torch.where(better, neighbor, source)
        alpha = torch.where(better, weight, alpha)
        gain = torch.maximum(gain, improvement)
    accepted = gain > 0.05 * delta.square().sum(-1)
    result = Transport(rows[accepted] + offset, source[accepted] + offset, alpha[accepted])
    decision.update(compensated_rows=result.rows.numel(), inactive_post_rows=rows.numel())
    return result
