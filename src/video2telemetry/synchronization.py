"""Offline, gap-aware synchronization of timestamped measurements.

The symmetric FIR uses future reference measurements and is for labels only;
its centered output has zero nominal time shift, but needs half a kernel of
future data. It must never be used to preprocess video-only inference inputs.
"""

import numpy as np
from scipy.signal import firwin, convolve


def align_signal(frame_times, sample_times, values, *, cutoff_hz=5.0,
                 output_rate_hz=20.0, max_gap_s=0.1, taps=101):
    """Return aligned values and validity mask without crossing invalid gaps.

    Each uninterrupted run is interpolated to its median sample interval,
    low-pass filtered, then interpolated to frame timestamps. Boundary values
    requiring padded filter samples are invalid. The cutoff must be below both
    input and intended output Nyquist rates. Measurements remain in raw units.
    """
    frames = np.asarray(frame_times, dtype=np.float64)
    times = np.asarray(sample_times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if frames.ndim != 1 or not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0):
        raise ValueError("Frame timestamps must be finite and strictly increasing")
    if times.ndim != 1 or values.ndim != 2 or len(times) != len(values):
        raise ValueError("Invalid measurement dimensions")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Measurement timestamps must be finite and strictly increasing")
    if taps < 3 or taps % 2 != 1 or max_gap_s <= 0 or cutoff_hz <= 0 or output_rate_hz <= 0 or cutoff_hz >= output_rate_hz / 2:
        raise ValueError("Invalid filter configuration")
    aligned = np.full((len(frames), values.shape[1]), np.nan)
    valid = np.zeros(len(frames), dtype=bool)
    finite = np.isfinite(values).all(axis=1)
    # Break runs at missing values and long gaps; never smooth across them.
    starts = np.flatnonzero(finite & np.r_[True, (~finite[:-1]) | (np.diff(times) > max_gap_s)])
    ends = np.flatnonzero(finite & np.r_[(~finite[1:]) | (np.diff(times) > max_gap_s), True]) + 1
    for start, end in zip(starts, ends):
        t, x = times[start:end], values[start:end]
        if len(t) < taps:
            continue
        dt = float(np.median(np.diff(t)))
        if cutoff_hz >= 0.5 / dt:
            raise ValueError("Filter cutoff exceeds sensor Nyquist frequency")
        grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / dt)) + 1) * dt
        if len(grid) < taps:
            continue
        uniform = np.column_stack([np.interp(grid, t, x[:, k]) for k in range(x.shape[1])])
        kernel = firwin(taps, cutoff_hz, fs=1.0 / dt)
        filtered = convolve(uniform, kernel[:, None], mode="valid", method="direct")
        half = taps // 2
        centered = grid[half:len(grid) - half]
        use = (frames >= centered[0]) & (frames <= centered[-1])
        for k in range(x.shape[1]):
            aligned[use, k] = np.interp(frames[use], centered, filtered[:, k])
        valid[use] = True
    return aligned, valid
