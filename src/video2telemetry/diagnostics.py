"""Auditable plots and statistics for provisional sensor-frame alignment."""

import html
import json
from pathlib import Path

import numpy as np

from .segment import load_frame_times, load_signal
from .synchronization import align_signal


def _runs(times, values, max_gap_s):
    finite = np.isfinite(times) & np.isfinite(values)
    indices = np.flatnonzero(finite)
    if not len(indices):
        return []
    breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(times[indices]) > max_gap_s)) + 1
    return [part for part in np.split(indices, breaks) if len(part)]


def _polyline(times, values, *, t0, t1, low, high, top, max_gap_s, color, limit=2000):
    parts = []
    for run in _runs(times, values, max_gap_s):
        # Downsampling affects only display; gaps are identified before sampling.
        if len(run) > limit:
            run = run[np.linspace(0, len(run) - 1, limit, dtype=int)]
        x = 120 + 1000 * (times[run] - t0) / (t1 - t0)
        y = top + 110 - 100 * (values[run] - low) / (high - low)
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1"/>')
    return "\n".join(parts)


def create_diagnostic(segment, svg_path, *, max_gap_s=0.1):
    """Plot raw and offline-filtered measurements without assigning physical units.

    The figure is illustrative, not proof of clock alignment, sensor mounting,
    accelerometer convention, or dynamic accuracy. No model is used.
    """
    root = Path(segment)
    svg_path = Path(svg_path)
    json_path = svg_path.with_suffix(".json")
    if svg_path.suffix.lower() != ".svg" or svg_path.exists() or json_path.exists():
        raise ValueError("Output must be a new .svg file without an existing sidecar")
    frames = load_frame_times(root)
    if len(frames) < 2:
        raise ValueError("At least two frame timestamps are required")
    sensor_names = (("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro"))
    sources = [load_signal(root, *name) for name in sensor_names]
    aligned = [align_signal(frames, item.timestamps, item.values, max_gap_s=max_gap_s) for item in sources]
    valid = np.logical_and.reduce([item[1] for item in aligned])
    if not valid.any():
        raise ValueError("No frame has valid aligned references")
    report = {"frames": len(frames), "valid_frames": int(valid.sum()),
              "duration_s": float(frames[-1] - frames[0]),
              "frame_interval_median_s": float(np.median(np.diff(frames))),
              "frame_interval_max_s": float(np.max(np.diff(frames))),
              "sensor_frame_only": True, "verified_vehicle_labels": False,
              "filter": {"taps": 101, "cutoff_hz": 5.0, "output_rate_hz": 20.0,
                         "max_gap_s": max_gap_s, "centered": True, "uses_future_sensor_samples": True},
              "signals": {}}
    for (_, name), signal in zip(sensor_names, sources):
        dt = np.diff(signal.timestamps)
        report["signals"][name] = {"samples": len(signal.timestamps), "median_interval_s": float(np.median(dt)),
                                    "max_interval_s": float(np.max(dt)), "gaps_over_limit": int(np.count_nonzero(dt > max_gap_s)),
                                    "mean": np.nanmean(signal.values, axis=0).tolist(),
                                    "std": np.nanstd(signal.values, axis=0).tolist()}
    mag = np.linalg.norm(sources[1].values, axis=1)
    report["accelerometer_magnitude_median_raw_units"] = float(np.nanmedian(mag))
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1220" viewBox="0 0 1200 1220">',
              '<rect width="1200" height="1220" fill="white"/>',
              '<g font-family="sans-serif" font-size="14" fill="#182033">',
              '<text x="30" y="30" font-size="20">Provisional sensor-frame alignment</text>',
              f'<text x="30" y="54">{len(frames)} frames; {valid.sum()} valid. Gray: raw samples; blue: filtered at frame times.</text>',
              '<text x="30" y="76">Filtered labels use future sensor samples. Units, mounting and clock offsets remain unverified.</text>']
    channels = [(0, 0, "Speed"), (1, 0, "Accelerometer X"), (1, 1, "Accelerometer Y"), (1, 2, "Accelerometer Z"),
                (2, 0, "Gyro X"), (2, 1, "Gyro Y"), (2, 2, "Gyro Z")]
    for n, (source_index, axis, name) in enumerate(channels):
        top = 100 + n * 150
        source = sources[source_index]
        keep = (source.timestamps >= frames[0]) & (source.timestamps <= frames[-1])
        raw_t, raw_y = source.timestamps[keep], source.values[keep, axis]
        output_y = aligned[source_index][0][:, axis].copy()
        output_y[~valid] = np.nan
        combined = np.r_[raw_y[np.isfinite(raw_y)], output_y[np.isfinite(output_y)]]
        if not len(combined):
            raise ValueError("A plotted channel has no finite samples")
        low, high = float(np.min(combined)), float(np.max(combined))
        pad = max((high - low) * .05, 1e-6)
        low, high = low - pad, high + pad
        pieces.extend([f'<text x="15" y="{top + 20}">{html.escape(name)}</text>',
                       f'<text x="15" y="{top + 42}" font-size="11">{high:.3g}</text>',
                       f'<text x="15" y="{top + 110}" font-size="11">{low:.3g}</text>',
                       f'<rect x="120" y="{top + 10}" width="1000" height="100" fill="none" stroke="#d5dae2"/>',
                       _polyline(raw_t, raw_y, t0=frames[0], t1=frames[-1], low=low, high=high, top=top, max_gap_s=max_gap_s, color="#a3abb8"),
                       _polyline(frames, output_y, t0=frames[0], t1=frames[-1], low=low, high=high, top=top, max_gap_s=max_gap_s, color="#1c64c8")])
    pieces.extend([f'<text x="120" y="1190">0 s</text><text x="1060" y="1190">{report["duration_s"]:.2f} s</text>', '</g></svg>'])
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    with svg_path.open("x", encoding="utf-8") as f:
        f.write("\n".join(pieces))
    try:
        with json_path.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except Exception:
        svg_path.unlink()
        raise
    return report
