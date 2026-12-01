"""Decode video or image sequences with explicit, non-synthetic timing."""

from pathlib import Path

import av
import numpy as np

from .segment import decode_frames


def video_frames(path, timestamps=None):
    """Yield index, seconds and RGB using provided times or container PTS.

    Raw HEVC often lacks presentation timestamps; provide the dataset frame
    timestamps in that case. Never infer timing solely from nominal frame rate.
    """
    if timestamps is not None:
        yield from decode_frames(path, timestamps)
        return
    previous = None
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if frame.is_corrupt:
                raise ValueError(f"Frame {index} is corrupt")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Frame {index} has no presentation timestamp; supply explicit frame times")
            time = float(frame.pts * frame.time_base)
            if not np.isfinite(time) or (previous is not None and time <= previous):
                raise ValueError("Video presentation timestamps must be finite and strictly increasing")
            previous = time
            yield index, time, frame.to_ndarray(format="rgb24")
    if previous is None:
        raise ValueError("Video contains no decodable frames")


def image_frames(paths, timestamps):
    """Yield ordered image files with matching explicitly supplied seconds."""
    paths = [Path(p) for p in paths]
    times = np.asarray(timestamps, dtype=float)
    if not paths or times.ndim != 1 or len(paths) != len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Image sequence requires one strictly increasing timestamp per image")
    for index, (path, timestamp) in enumerate(zip(paths, times)):
        with av.open(str(path)) as container:
            frames = iter(container.decode(video=0))
            frame = next(frames, None)
            if frame is None or frame.is_corrupt or next(frames, None) is not None:
                raise ValueError(f"Expected a single valid image: {path}")
            yield index, float(timestamp), frame.to_ndarray(format="rgb24")
