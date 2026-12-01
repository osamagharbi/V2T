"""Cache RAFT flow for a video using a separately obtained local checkpoint."""

import argparse
from functools import partial
import hashlib
import os
from pathlib import Path
import sys

runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if os.name == "nt" and runtime.is_dir():
    runtime_handle = os.add_dll_directory(str(runtime))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from video2telemetry.device import select_device
from video2telemetry.flow_cache import cache_flows
from video2telemetry.inputs import video_frames
from video2telemetry.optical_flow import load_raft, flow_per_second


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--timestamps", type=Path, help="Optional .npy array of explicit seconds")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max-interval", type=float, default=0.15)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--expected-sha256", required=True, help="Verified local checkpoint SHA-256")
    args = parser.parse_args()
    device = select_device(args.device)
    model, weight_hash = load_raft(args.checkpoint, device=device, expected_sha256=args.expected_sha256)
    times = np.load(args.timestamps, allow_pickle=False) if args.timestamps else None
    metadata = {"weight_sha256": weight_hash, "preprocessing": "aspect-preserving bilinear antialias, centered zero pad, RGB [-1,1]",
                "flow_units": "pixels_per_second", "video_sha256": sha256(args.video),
                "timing": "explicit timestamps" if args.timestamps else "container PTS",
                "timestamps_sha256": sha256(args.timestamps) if args.timestamps else None}
    flow = partial(flow_per_second, model, height=args.height, width=args.width)
    print(f"Using {device}; computing flow into {args.output}", flush=True)
    cache_flows(video_frames(args.video, times), args.output, args.frame_count, flow,
                height=args.height, width=args.width, metadata=metadata,
                max_interval_s=args.max_interval, dtype=args.dtype, device=device)
    print("Flow cache complete")


if __name__ == "__main__":
    main()
