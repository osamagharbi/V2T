"""Prepare aligned labels using explicitly verified calibration and timing."""

import argparse
import json
from pathlib import Path
import sys

runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if sys.platform == "win32" and runtime.is_dir():
    import os
    runtime_handle = os.add_dll_directory(str(runtime))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video2telemetry.prepare_labels import prepare_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.configuration.read_text(encoding="utf-8"))
    metadata = prepare_labels(args.segment, args.output, config)
    print(f"Prepared {metadata['valid_frames']} valid labels from {metadata['frames']} frames")


if __name__ == "__main__":
    main()
