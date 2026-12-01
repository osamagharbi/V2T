"""Read raw comma2k19 sample signals and decode video with frame timestamps."""

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class Signal:
    timestamps: np.ndarray
    values: np.ndarray


def load_signal(segment, category, name):
    """Return original samples without interpolation, coordinate changes or unit claims."""
    if (category, name) not in {("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro"),
                               ("IMU", "gyro_uncalibrated"), ("IMU", "gyro_bias")}:
        raise ValueError("Unsupported signal")
    root = Path(segment) / "processed_log" / category / name
    t = np.load(root / "t", allow_pickle=False)
    values = np.load(root / "value", allow_pickle=False)
    if t.ndim != 1 or values.ndim != 2 or values.shape[0] != t.shape[0] or values.shape[1] != (1 if category == "CAN" else 3):
        raise ValueError(f"Invalid signal dimensions for {category}/{name}")
    return Signal(t, values)


def load_frame_times(segment):
    t = np.load(Path(segment) / "global_pose" / "frame_times", allow_pickle=False)
    if t.ndim != 1 or len(t) == 0 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Frame timestamps must be finite and strictly increasing")
    return t


def decode_frames(video_path, timestamps):
    """Yield (frame index, dataset timestamp, RGB array); raise on count mismatch.

    Raw HEVC does not carry the dataset boot-time clock. Supplied dataset times
    are indexed by decoded frame order, never synthesized from frame rate. The
    iterator must be exhausted to confirm frame count agreement.
    """
    timestamps = np.asarray(timestamps)
    if timestamps.ndim != 1 or len(timestamps) == 0 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Frame timestamps must be finite and strictly increasing")
    count = 0
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            if count >= len(timestamps):
                raise ValueError("More decoded frames than dataset timestamps")
            if frame.is_corrupt:
                raise ValueError(f"Corrupt video frame {count}")
            yield count, float(timestamps[count]), frame.to_ndarray(format="rgb24")
            count += 1
    if count != len(timestamps):
        raise ValueError(f"Decoded {count} frames, expected {len(timestamps)}")
