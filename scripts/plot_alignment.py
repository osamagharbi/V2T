"""Plot provisional, unverified sensor-frame alignment for a segment."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.diagnostics import create_diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("output", type=Path, help="New SVG file; a JSON summary is saved alongside")
    parser.add_argument("--max-gap", type=float, default=.1)
    args = parser.parse_args()
    report = create_diagnostic(args.segment, args.output, max_gap_s=args.max_gap)
    print(f"{report['valid_frames']}/{report['frames']} valid frames; wrote {args.output}")


if __name__ == "__main__":
    main()
