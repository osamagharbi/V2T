"""Prepare aligned seven-channel references from explicitly calibrated sensors."""

import json
import hashlib
import math
from pathlib import Path

import numpy as np

from .coordinates import rotate_vectors
from .export import CHANNELS
from .segment import load_frame_times, load_signal
from .synchronization import align_signal


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_labels(segment, output, config):
    """Align raw data after an operator has verified its units and mounting.

    Clock offsets are added to sensor timestamps to put them on the frame clock.
    The operator's assertion is recorded; this function cannot verify it.
    """
    segment, output = Path(segment), Path(output)
    if output.suffix.lower() != ".npz":
        raise ValueError("Label output must have a .npz extension")
    sidecar = output.with_suffix(".json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("Labels or their metadata already exist")
    if config.get("verified_by_operator") is not True:
        raise ValueError("An operator must verify sensor units, calibration and timing")
    for key in ("coordinate_convention", "acceleration_convention", "timing"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"Missing verified {key}")
    rotation = np.asarray(config["sensor_to_vehicle_rotation"], dtype=float)
    # Validate calibration before reading or writing outputs.
    rotate_vectors(np.zeros((1, 3)), rotation)
    factors = config["unit_scales"]
    offsets = config["clock_offsets_s"]
    for name in ("speed", "accelerometer", "gyro"):
        if not math.isfinite(float(factors[name])) or float(factors[name]) == 0 or not math.isfinite(float(offsets[name])):
            raise ValueError("Unit scales must be nonzero and clock offsets finite")
    filter_config = config["filter"]
    times = load_frame_times(segment)
    columns, masks = [], []
    for category, name in (("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro")):
        signal = load_signal(segment, category, name)
        values, mask = align_signal(times, signal.timestamps + float(offsets[name]),
                                    signal.values * float(factors[name]), **filter_config)
        if name != "speed":
            values[mask] = rotate_vectors(values[mask], rotation)
        columns.append(values)
        masks.append(mask)
    valid = np.logical_and.reduce(masks)
    values = np.column_stack(columns)
    values[~valid] = np.nan
    source_path = segment / "v2t-source.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    files = [source_path, segment / "video.hevc", segment / "global_pose" / "frame_times"]
    for category, name in (("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro")):
        files.extend(segment / "processed_log" / category / name / part for part in ("t", "value"))
    metadata = {"source": source, "video_sha256": _sha256(segment / "video.hevc"),
                "inputs_sha256": {str(p.relative_to(segment)).replace("\\", "/"): _sha256(p) for p in files},
                "configuration": config, "channels": list(CHANNELS), "frames": len(times),
                "valid_frames": int(valid.sum()), "filter_uses_future_sensor_samples": True,
                "note": "Operator attestation is not independent verification."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez(f, frame_ids=np.arange(len(times), dtype=np.int64), timestamps=times,
                 values=values, valid=valid)
    try:
        metadata["labels_sha256"] = _sha256(output)
        with sidecar.open("x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, allow_nan=False)
            f.write("\n")
    except Exception:
        output.unlink()
        raise
    return metadata
