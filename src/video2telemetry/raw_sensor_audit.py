"""Compare timestamped raw Android accelerometer samples with processed data."""

import itertools
import numpy as np


def compare_accelerometers(raw_times, raw_values, processed_times, processed_values, *, tolerance_s=1e-6):
    raw_t = np.asarray(raw_times, dtype=np.float64)
    raw_v = np.asarray(raw_values, dtype=np.float64)
    out_t = np.asarray(processed_times, dtype=np.float64)
    out_v = np.asarray(processed_values, dtype=np.float64)
    if (raw_t.ndim != 1 or out_t.ndim != 1 or not len(raw_t) or not len(out_t)
            or raw_v.shape != (len(raw_t), 3) or out_v.shape != (len(out_t), 3)
            or not np.isfinite(raw_t).all() or not np.isfinite(out_t).all()
            or not np.isfinite(raw_v).all() or not np.isfinite(out_v).all()
            or np.any(np.diff(raw_t) <= 0) or np.any(np.diff(out_t) <= 0)
            or not np.isfinite(tolerance_s) or tolerance_s <= 0):
        raise ValueError("Expected finite, strictly ordered three-axis raw and processed records")
    right = np.clip(np.searchsorted(raw_t, out_t), 0, len(raw_t)-1)
    left = np.maximum(right-1, 0)
    idx = np.where(np.abs(raw_t[left]-out_t) < np.abs(raw_t[right]-out_t), left, right)
    matched = np.abs(raw_t[idx] - out_t) <= tolerance_s
    if matched.sum() < 3 or len(np.unique(idx[matched])) != matched.sum():
        raise ValueError("Insufficient unique timestamp matches")
    x, y = raw_v[idx[matched]], out_v[matched]
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            transformed = x[:, perm] * signs
            rmse = float(np.sqrt(np.mean((transformed-y)**2)))
            if best is None or rmse < best[0]:
                best = (rmse, perm, signs, float(np.max(np.abs(transformed-y))))
    return {"raw_samples": len(raw_t), "processed_samples": len(out_t), "matched_samples": int(matched.sum()),
            "max_timestamp_difference_s": float(np.max(np.abs(raw_t[idx[matched]]-out_t[matched]))),
            "output_axis_from_raw_axis": list(best[1]), "output_signs": list(best[2]),
            "rmse": best[0], "max_abs_difference": best[3],
            "limitations": "Signed permutation fit only; sensor mounting, timestamp latency, and video alignment are not established."}
