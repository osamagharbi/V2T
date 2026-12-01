"""Compare a saved model and baseline predictions on the held-out test routes."""

import argparse
import json
import os
from pathlib import Path
import sys

runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if os.name == "nt" and runtime.is_dir():
    runtime_handle = os.add_dll_directory(str(runtime))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video2telemetry.comparison import compare
from video2telemetry.device import select_device
from video2telemetry.workflow import _sha256
from video2telemetry.model_registry import load_plugin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stationary-force", nargs=3, type=float, required=True, metavar=("FX", "FY", "FZ"),
                        help="Verified stationary specific force in the label coordinate frame")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ridge-regularization", type=float, default=1.0)
    parser.add_argument("--plugin", help="Explicit trusted Python module registering the checkpoint model")
    args = parser.parse_args()
    plugin_identity = load_plugin(args.plugin)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing report")
    device = select_device(args.device)
    print(f"Using {device}; evaluating the held-out routes", flush=True)
    report = compare(args.manifest, args.checkpoint, stationary_force=args.stationary_force,
                     device=device, batch_size=args.batch_size, regularization=args.ridge_regularization,
                     plugin_identity=plugin_identity)
    report["checkpoint_sha256"] = _sha256(args.checkpoint)
    report["manifest_sha256"] = _sha256(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
