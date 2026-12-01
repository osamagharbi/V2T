"""Frozen Torchvision RAFT-Small flow from consecutive RGB frames."""

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_small


def load_raft(checkpoint, *, device="cpu", expected_sha256=None):
    """Load a local checkpoint; callers must verify its provenance and terms."""
    path = Path(checkpoint)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError("RAFT checkpoint hash does not match")
    model = raft_small(weights=None, progress=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, sha256


def preprocess_rgb(image, *, height=192, width=320):
    """Aspect-preserving resize and centered zero padding to a RAFT-valid size."""
    if image.ndim != 4 or image.shape[1] != 3 or image.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB tensor of shape batch, 3, height, width")
    if height < 128 or width < 128 or height % 8 or width % 8:
        raise ValueError("RAFT dimensions must be at least 128 and divisible by 8")
    h, w = image.shape[-2:]
    ratio = min(height / h, width / w)
    resized_h, resized_w = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = F.interpolate(image.float() / 255.0, size=(resized_h, resized_w), mode="bilinear", align_corners=False, antialias=True)
    top, left = (height - resized_h) // 2, (width - resized_w) // 2
    padded = F.pad(resized, (left, width - resized_w - left, top, height - resized_h - top))
    return padded * 2.0 - 1.0


@torch.inference_mode()
def flow_per_second(model, first_rgb, second_rgb, elapsed_s, *, height=192, width=320):
    """Return Bx2xHxW displacement per second in preprocessed pixel coordinates."""
    if first_rgb.shape != second_rgb.shape:
        raise ValueError("Consecutive frames must have identical shapes")
    interval = torch.as_tensor(elapsed_s, device=first_rgb.device, dtype=torch.float32)
    if interval.ndim == 0:
        interval = interval.expand(first_rgb.shape[0])
    if interval.shape != (first_rgb.shape[0],) or not torch.isfinite(interval).all() or (interval <= 0).any():
        raise ValueError("Frame intervals must be finite and positive")
    a = preprocess_rgb(first_rgb, height=height, width=width)
    b = preprocess_rgb(second_rgb, height=height, width=width)
    return model(a, b)[-1] / interval[:, None, None, None]
