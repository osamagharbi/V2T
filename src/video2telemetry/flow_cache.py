"""Bounded-memory cache of frozen optical-flow transitions for one segment."""

import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch


def _fill(flow, frames, frame_count, flow_function, height, width, max_interval_s, dtype, device):
    valid = np.zeros(frame_count - 1, dtype=bool)
    ids = np.empty(frame_count, dtype=np.int64)
    times = np.empty(frame_count, dtype=np.float64)
    previous_frame = None
    count = 0
    for frame_id, timestamp, rgb in frames:
        if count >= frame_count or not isinstance(frame_id, (int, np.integer)) or frame_id < 0:
            raise ValueError("Unexpected frame count or invalid frame ID")
        time = float(timestamp)
        if not math.isfinite(time) or (count and (frame_id <= ids[count - 1] or time <= times[count - 1])):
            raise ValueError("Frame IDs and timestamps must be strictly increasing")
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HWC uint8 RGB frames")
        frame = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).unsqueeze(0).to(device)
        ids[count], times[count] = frame_id, time
        if count:
            delta = time - times[count - 1]
            usable = frame_id == ids[count - 1] + 1 and delta <= max_interval_s and frame.shape == previous_frame.shape
            if usable:
                with torch.inference_mode():
                    result = flow_function(previous_frame, frame, delta)
                if tuple(result.shape) != (1, 2, height, width) or not torch.isfinite(result).all():
                    raise ValueError("Flow function returned invalid dimensions or values")
                converted = result[0].detach().cpu().numpy().astype(dtype)
                if not np.isfinite(converted).all():
                    raise ValueError("Flow storage precision overflowed")
                flow[count - 1] = converted
                valid[count - 1] = True
            else:
                flow[count - 1] = 0
        previous_frame = frame
        count += 1
    if count != frame_count:
        raise ValueError(f"Expected {frame_count} frames but received {count}")
    flow.flush()
    return valid, ids, times


def cache_flows(frames, output, frame_count, flow_function, *, height, width,
                metadata, max_interval_s=0.15, dtype="float32", device="cpu"):
    """Store N-1 flow fields and their validity, along with N IDs and times.

    Frames are `(frame_id, timestamp_s, HWC RGB uint8)` and flow_function takes
    two BCHW tensors plus elapsed seconds. Output represents pixels per second
    only if the supplied flow function follows that convention. Missing IDs,
    large gaps and changed image shapes invalidate the intervening transition.
    The caller must provide verified weight and preprocessing provenance.
    """
    if frame_count < 2 or height < 1 or width < 1 or dtype not in ("float16", "float32") or not math.isfinite(max_interval_s) or max_interval_s <= 0:
        raise ValueError("Invalid cache configuration")
    required = {"weight_sha256", "preprocessing", "flow_units"}
    if not required.issubset(metadata):
        raise ValueError("Missing flow provenance")
    target = Path(output)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing flow cache")
    target.parent.mkdir(parents=True, exist_ok=True)
    estimated = (frame_count - 1) * 2 * height * width * np.dtype(dtype).itemsize
    if shutil.disk_usage(target.parent).free < estimated * 2:
        raise OSError("Insufficient space for flow cache")
    with tempfile.TemporaryDirectory(prefix="v2t-flow-", dir=target.parent) as temp:
        root = Path(temp) / "cache"
        root.mkdir()
        flow = np.lib.format.open_memmap(root / "flow.npy", mode="w+", dtype=dtype,
                                         shape=(frame_count - 1, 2, height, width))
        try:
            valid, ids, times = _fill(flow, frames, frame_count, flow_function, height, width,
                                      max_interval_s, dtype, device)
        finally:
            # Release the memory map before staging cleanup or rename on Windows.
            flow._mmap.close()
            del flow
        np.save(root / "valid.npy", valid, allow_pickle=False)
        np.save(root / "frame_ids.npy", ids, allow_pickle=False)
        np.save(root / "timestamps.npy", times, allow_pickle=False)
        manifest = dict(metadata, frame_count=frame_count, valid_transitions=int(valid.sum()),
                        height=height, width=width, dtype=dtype, max_interval_s=max_interval_s,
                        estimated_flow_bytes=estimated)
        (root / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(root, target)
    return target
