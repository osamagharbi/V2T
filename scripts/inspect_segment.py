"""Inspect raw sensor arrays and verify video/frame timestamp counts."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.segment import decode_frames, load_frame_times, load_signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    args = parser.parse_args()
    times = load_frame_times(args.segment)
    count = 0
    shape = None
    for _, _, rgb in decode_frames(args.segment / "video.hevc", times):
        count += 1
        shape = rgb.shape
    print(f"Video: {count} RGB frames, shape {shape}, {len(times)} frame timestamps")
    for category, name in (("CAN", "speed"), ("IMU", "accelerometer"), ("IMU", "gyro")):
        signal = load_signal(args.segment, category, name)
        print(f"{category}/{name}: times {signal.timestamps.shape}, values {signal.values.shape}, "
              f"finite times={np.isfinite(signal.timestamps).all()}, "
              f"increasing times={(np.diff(signal.timestamps) > 0).all()}, "
              f"finite values={np.isfinite(signal.values).all()}")
    try:
        gyro = load_signal(args.segment, "IMU", "gyro")
        raw = load_signal(args.segment, "IMU", "gyro_uncalibrated")
        bias = load_signal(args.segment, "IMU", "gyro_bias")
    except FileNotFoundError:
        print("Gyro bias comparison unavailable: one or more arrays are absent")
    else:
        if len(gyro.timestamps) and np.array_equal(gyro.timestamps, raw.timestamps) and np.array_equal(gyro.timestamps, bias.timestamps):
            delta = gyro.values - (raw.values - bias.values)
            print(f"Gyro versus (uncalibrated minus bias): max absolute difference {np.max(np.abs(delta))}")
        else:
            print("Gyro bias comparison unavailable: timestamps differ or arrays are empty")


if __name__ == "__main__":
    main()
