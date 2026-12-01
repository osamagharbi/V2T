"""Write portable, timestamped seven-channel model predictions."""

import csv
import json
from pathlib import Path

import numpy as np

CHANNELS = ("speed_mps", "specific_force_x_mps2", "specific_force_y_mps2", "specific_force_z_mps2",
            "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps")


def _validate(path, timestamps, predictions, valid, metadata, frame_ids):
    path = Path(path)
    timestamps = np.asarray(timestamps, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    ids = np.arange(len(timestamps)) if frame_ids is None else np.asarray(frame_ids)
    if timestamps.ndim != 1 or predictions.shape != (len(timestamps), 7) or valid.shape != timestamps.shape:
        raise ValueError("Prediction, timestamp and validity dimensions do not match")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0) or not np.isfinite(predictions[valid]).all():
        raise ValueError("Expected increasing finite timestamps and finite valid predictions")
    if ids.shape != timestamps.shape or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or np.any(np.diff(ids) <= 0):
        raise ValueError("Frame IDs must be strictly increasing nonnegative integers")
    required = {"model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing"}
    if not required.issubset(metadata):
        raise ValueError("Missing required provenance metadata")
    meta_path = path.with_suffix(path.suffix + ".json")
    if path.exists() or meta_path.exists():
        raise FileExistsError("Output or metadata already exists")
    return path, meta_path, timestamps, predictions, valid, ids


def export_csv(path, timestamps, predictions, valid, metadata, *, frame_ids=None):
    path, meta_path, timestamps, predictions, valid, ids = _validate(path, timestamps, predictions, valid, metadata, frame_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("frame_id", "timestamp_s", *CHANNELS, "valid_prediction"))
        for i, t in enumerate(timestamps):
            writer.writerow((int(ids[i]), float(t), *(predictions[i].tolist() if valid[i] else [""] * 7), int(valid[i])))
    meta_path.write_text(json.dumps({"schema_version": 1, **metadata}, indent=2) + "\n", encoding="utf-8")


def export_parquet(path, timestamps, predictions, valid, metadata, *, frame_ids=None):
    """Export nullable predictions with a standalone JSON provenance sidecar."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Parquet export requires the optional pyarrow package") from exc
    path, meta_path, timestamps, predictions, valid, ids = _validate(path, timestamps, predictions, valid, metadata, frame_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"frame_id": pa.array(ids, type=pa.int64()), "timestamp_s": pa.array(timestamps, type=pa.float64())}
    for i, channel in enumerate(CHANNELS):
        columns[channel] = pa.array(predictions[:, i], mask=~valid, type=pa.float64())
    columns["valid_prediction"] = pa.array(valid, type=pa.bool_())
    # Exclusive creation prevents accidental replacement of existing results.
    with path.open("xb") as f:
        pq.write_table(pa.table(columns), f)
    try:
        with meta_path.open("x", encoding="utf-8") as f:
            json.dump({"schema_version": 1, **metadata}, f, indent=2, allow_nan=False)
            f.write("\n")
    except Exception:
        path.unlink()
        raise
