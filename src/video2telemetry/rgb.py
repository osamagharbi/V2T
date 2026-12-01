"""Bounded RGB frame caching and causal RGB window prediction."""

from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F


RGB_PREPROCESS = "aspect-preserving bilinear antialias, centered zero pad, RGB uint8"


def preprocess(frame, height, width):
    if frame.dtype != torch.uint8 or frame.ndim != 4 or frame.shape[:2] != (1, 3) or height < 1 or width < 1:
        raise ValueError("Expected one BCHW uint8 RGB frame and positive dimensions")
    h, w = frame.shape[-2:]
    ratio = min(height / h, width / w)
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = F.interpolate(frame.float(), size=(rh, rw), mode="bilinear", align_corners=False, antialias=True)
    top, left = (height - rh) // 2, (width - rw) // 2
    return F.pad(resized, (left, width-rw-left, top, height-rh-top)).round().clamp(0, 255).to(torch.uint8)


def cache_rgb(frames, output, frame_count, *, height, width, video_sha256, max_interval_s=.15):
    if frame_count < 2 or height < 1 or width < 1 or not math.isfinite(max_interval_s) or max_interval_s <= 0 or not video_sha256:
        raise ValueError("Invalid RGB cache configuration")
    target = Path(output)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing cache")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < frame_count * 3 * height * width * 2:
        raise OSError("Insufficient space for RGB cache")
    with tempfile.TemporaryDirectory(prefix="v2t-rgb-", dir=target.parent) as temp:
        root = Path(temp) / "cache"
        root.mkdir()
        data = np.lib.format.open_memmap(root / "rgb.npy", mode="w+", dtype="uint8", shape=(frame_count, 3, height, width))
        ids = np.empty(frame_count, dtype=np.int64)
        times = np.empty(frame_count, dtype=np.float64)
        valid = np.zeros(frame_count-1, dtype=bool)
        count = 0
        previous_shape = None
        try:
            for frame_id, timestamp, rgb in frames:
                if count >= frame_count or not isinstance(frame_id, (int, np.integer)) or frame_id < 0:
                    raise ValueError("Unexpected frame count or invalid frame ID")
                rgb = np.asarray(rgb)
                timestamp = float(timestamp)
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not math.isfinite(timestamp):
                    raise ValueError("Invalid RGB frame or timestamp")
                if count and (frame_id <= ids[count-1] or timestamp <= times[count-1]):
                    raise ValueError("Frame IDs and timestamps must be strictly increasing")
                frame = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).unsqueeze(0)
                data[count] = preprocess(frame, height, width)[0].numpy()
                ids[count], times[count] = frame_id, timestamp
                if count:
                    valid[count-1] = frame_id == ids[count-1]+1 and timestamp-times[count-1] <= max_interval_s and rgb.shape == previous_shape
                previous_shape = rgb.shape
                count += 1
            if count != frame_count:
                raise ValueError(f"Expected {frame_count} frames but received {count}")
            data.flush()
        finally:
            data._mmap.close()
            del data
        np.save(root / "frame_ids.npy", ids, allow_pickle=False)
        np.save(root / "timestamps.npy", times, allow_pickle=False)
        np.save(root / "valid.npy", valid, allow_pickle=False)
        metadata = {"video_sha256": video_sha256, "input_kind": "rgb", "preprocessing": RGB_PREPROCESS,
                    "height": height, "width": width, "frame_count": frame_count, "max_interval_s": max_interval_s}
        (root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.rename(root, target)
    return target


class RGBPredictor:
    """Windowed video-only prediction with identical cached RGB preprocessing."""

    def __init__(self, model, mean, scale, *, sequence_length, height, width, max_interval_s=.15, device="cpu"):
        if sequence_length < 2 or not math.isfinite(max_interval_s) or max_interval_s <= 0 or height < 1 or width < 1:
            raise ValueError("Invalid RGB predictor settings")
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
        if self.mean.shape != (7,) or self.scale.shape != (7,) or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid target normalization")
        self.model = model.to(device).eval()
        self.height, self.width, self.max_interval_s = height, width, max_interval_s
        self.frames = deque(maxlen=sequence_length)
        self.previous_time, self.previous_shape = None, None

    def reset(self):
        self.frames.clear()
        self.previous_time, self.previous_shape = None, None

    @torch.inference_mode()
    def push(self, rgb, timestamp_s):
        t = float(timestamp_s)
        # Match the CPU-produced uint8 cache exactly on every inference device.
        rgb = torch.as_tensor(rgb, device="cpu")
        if not math.isfinite(t) or rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[:2] != (1, 3):
            raise ValueError("Expected a finite timestamp and BCHW RGB frame")
        if self.previous_time is not None:
            if t <= self.previous_time:
                raise ValueError("Frame times must be strictly increasing")
            if t - self.previous_time > self.max_interval_s or rgb.shape != self.previous_shape:
                self.frames.clear()
        self.frames.append(preprocess(rgb, self.height, self.width).to(self.device, dtype=torch.float32) / 255.)
        self.previous_time, self.previous_shape = t, rgb.shape
        if len(self.frames) < self.frames.maxlen:
            return None
        value = self.model(torch.stack(tuple(self.frames), dim=1))
        if value.shape != (1, 7) or not torch.isfinite(value).all():
            raise ValueError("Model returned invalid telemetry")
        return (value[0] * self.scale + self.mean).cpu().numpy()
