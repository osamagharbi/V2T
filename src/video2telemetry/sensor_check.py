"""Diagnostic comparison of sensor acceleration with the derivative of speed."""

import numpy as np


def compare_speed_derivative(times, speed, acceleration, valid, *, max_lag_s=1., step_s=.05, max_gap_s=.15):
    """Compare dv/dt(t) to sensor acceleration(t + lag), without bridging gaps.

    Correlation does not prove sensor sign, mounting, timing or physical units.
    Slopes, turns, vehicle motion, noise and filtering can bias the peak.
    """
    t = np.asarray(times, dtype=float)
    s = np.asarray(speed, dtype=float)
    a = np.asarray(acceleration, dtype=float)
    valid = np.asarray(valid, dtype=bool).copy()
    if (t.ndim != 1 or len(t) < 5 or s.shape != t.shape or a.shape != (len(t), 3) or valid.shape != t.shape
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite([max_lag_s, step_s, max_gap_s]).all() or max_lag_s < 0 or step_s <= 0 or max_gap_s <= 0):
        raise ValueError("Invalid diagnostic data or lag configuration")
    valid &= np.isfinite(s) & np.isfinite(a).all(axis=1)
    indices = np.flatnonzero(valid)
    breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(t[indices]) > max_gap_s)) + 1
    runs = [r for r in np.split(indices, breaks) if len(r) >= 5]
    lags = np.arange(-int(max_lag_s / step_s), int(max_lag_s / step_s) + 1) * step_s
    results = []
    for axis in range(3):
        scores = []
        for lag in lags:
            xs, ys = [], []
            for run in runs:
                tt = t[run]
                derivative = np.gradient(s[run], tt)
                target = tt + lag
                inside = (target >= tt[0]) & (target <= tt[-1])
                if inside.any():
                    xs.extend(derivative[inside])
                    ys.extend(np.interp(target[inside], tt, a[run, axis]))
            x, y = np.asarray(xs), np.asarray(ys)
            corr = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 5 and np.std(x) > 1e-12 and np.std(y) > 1e-12 else None
            scores.append({"lag_s": float(lag), "correlation": corr, "samples": len(x)})
        defined = [x for x in scores if x["correlation"] is not None]
        results.append({"axis": "xyz"[axis], "zero_lag": scores[len(scores) // 2],
                        "largest_absolute_correlation": max(defined, key=lambda x: abs(x["correlation"])) if defined else None})
    return {"axes": results, "valid_frames": int(valid.sum()), "contiguous_runs": len(runs),
            "lag_definition": "acceleration(t + lag) compared with speed derivative(t)",
            "caution": "Exploratory correlation is not proof of calibration, sign, clock offset, or physical convention."}
