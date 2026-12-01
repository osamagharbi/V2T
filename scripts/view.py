"""Open a local synchronized video and telemetry viewer."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.viewer import launch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("video", type=Path)
parser.add_argument("predictions", type=Path)
parser.add_argument("--reference", type=Path, help="Optional aligned CSV/Parquet using the same schema")
args = parser.parse_args()
launch(args.video, args.predictions, args.reference)
