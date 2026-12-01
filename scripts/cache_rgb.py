"""Create a bounded RGB frame cache from timestamped video."""

import argparse
import os
from pathlib import Path
import sys

runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if os.name == "nt" and runtime.is_dir():
    runtime_handle = os.add_dll_directory(str(runtime))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from video2telemetry.inputs import video_frames
from video2telemetry.rgb import cache_rgb
from video2telemetry.workflow import _sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--timestamps", type=Path)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max-interval", type=float, default=.15)
    args = parser.parse_args()
    times = np.load(args.timestamps, allow_pickle=False) if args.timestamps else None
    cache_rgb(video_frames(args.video, times), args.output, args.frame_count, height=args.height,
              width=args.width, video_sha256=_sha256(args.video), max_interval_s=args.max_interval)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
