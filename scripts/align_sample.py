"""Produce provisional sensor-frame, timestamp-aligned sample records.

These are reference measurements, not validated vehicle-frame telemetry labels.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.segment import load_frame_times, load_signal
from video2telemetry.synchronization import align_signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Output or metadata already exists")
    source = json.loads((args.segment / "v2t-source.json").read_text(encoding="utf-8"))
    frames = load_frame_times(args.segment)
    results = []
    for category, name in (("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro")):
        signal = load_signal(args.segment, category, name)
        results.append(align_signal(frames, signal.timestamps, signal.values))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["route_id", "segment_id", "frame_id", "timestamp_s", "speed_filtered", "accel_sensor_filtered_x", "accel_sensor_filtered_y", "accel_sensor_filtered_z", "gyro_sensor_filtered_x", "gyro_sensor_filtered_y", "gyro_sensor_filtered_z", "valid"])
        for i, t in enumerate(frames):
            valid = all(mask[i] for _, mask in results)
            values = [float(x) for aligned, _ in results for x in aligned[i]] if valid else [""] * 7
            writer.writerow([source["original_route_id"], source["segment_id"], i, float(t), *values, int(valid)])
    meta = {"source": source, "reference_only": True, "physical_convention": "unverified sensor-frame acceleration and gyro; no axis transformation", "clock": "dataset device boot seconds", "filter": {"type": "centered Hamming FIR", "taps": 101, "cutoff_hz": 5.0, "assumed_output_rate_hz": 20.0, "max_gap_s": 0.1, "time_shift_s": 0, "future_measurements_required": True}, "valid_frames": sum(all(mask[i] for _, mask in results) for i in range(len(frames))), "frames": len(frames)}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(frames)} rows, {meta['valid_frames']} valid")


if __name__ == "__main__":
    main()
