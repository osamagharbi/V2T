"""Per-channel regression metrics, in the supplied physical units."""

import numpy as np
from scipy.signal import welch


def metrics(reference, prediction, *, sample_rate_hz, peak_quantile=0.95, max_lag_s=1.0):
    """Evaluate equally spaced series; positive lag means prediction is late."""
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if reference.ndim != 1 or reference.shape != prediction.shape or len(reference) < 3:
        raise ValueError("Expected equally sized one-dimensional series of at least three samples")
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all() or sample_rate_hz <= 0 or max_lag_s < 0 or not 0 < peak_quantile < 1:
        raise ValueError("Expected finite series, positive sample rate and valid quantile")
    error = prediction - reference
    centered_ref, centered_pred = reference - reference.mean(), prediction - prediction.mean()
    correlation = float(np.corrcoef(reference, prediction)[0, 1]) if np.std(reference) > 0 and np.std(prediction) > 0 else None
    threshold = np.quantile(np.abs(reference), peak_quantile)
    peak_error = float(np.mean(np.abs(error)[np.abs(reference) >= threshold]))
    maximum = min(int(max_lag_s * sample_rate_hz), len(reference) - 2)
    best_lag = None
    if np.std(reference) > 0 and np.std(prediction) > 0:
        scores = []
        for lag in range(-maximum, maximum + 1):
            a, b = (centered_ref[:-lag], centered_pred[lag:]) if lag > 0 else ((centered_ref[-lag:], centered_pred[:lag]) if lag < 0 else (centered_ref, centered_pred))
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            scores.append(float(a @ b / denom) if denom else -np.inf)
        best_lag = (int(np.argmax(scores)) - maximum) / sample_rate_hz
    _, psd_ref = welch(reference, fs=sample_rate_hz, nperseg=min(256, len(reference)))
    _, psd_pred = welch(prediction, fs=sample_rate_hz, nperseg=min(256, len(reference)))
    spectral_error = float(np.mean(np.abs(psd_pred - psd_ref)))
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(np.mean(error)), "correlation": correlation, "peak_mae": peak_error,
            "abs_error_p95": float(np.quantile(np.abs(error), .95)), "lag_seconds": best_lag,
            "mean_psd_absolute_error": spectral_error, "samples": len(reference)}
