"""Compare provisional sensor acceleration to the derivative of recorded speed."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.segment import load_frame_times, load_signal
from video2telemetry.sensor_check import compare_speed_derivative
from video2telemetry.synchronization import align_signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output exists")
    frames = load_frame_times(args.segment)
    speed = load_signal(args.segment, "CAN", "speed")
    accel = load_signal(args.segment, "IMU", "accelerometer")
    sv, sm = align_signal(frames, speed.timestamps, speed.values)
    av, am = align_signal(frames, accel.timestamps, accel.values)
    report = compare_speed_derivative(frames, sv[:, 0], av, sm & am)
    report["filter"] = "101-tap centered 5 Hz Hamming FIR, offline reference only"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Wrote exploratory consistency report: {args.output}")


if __name__ == "__main__":
    main()
