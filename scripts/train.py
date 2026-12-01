"""Train from explicitly verified, aligned labels and cached optical flow."""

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

from video2telemetry.device import select_device
from video2telemetry.workflow import train
from video2telemetry.model_registry import load_plugin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--model", default="flow_gru", help="Registered flow-window model ID")
    parser.add_argument("--model-config", type=Path, help="JSON object passed to the model factory")
    parser.add_argument("--plugin", help="Explicit trusted Python module registering a model")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plugin_identity = load_plugin(args.plugin)
    model_config = json.loads(args.model_config.read_text(encoding="utf-8")) if args.model_config else None
    device = select_device(args.device)
    print(f"Using {device}; preparing route-isolated training data.", flush=True)
    history = train(args.manifest, args.output, sequence_length=args.sequence_length,
                    batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.learning_rate,
                    patience=args.patience, seed=args.seed, device=device, resume=args.resume,
                    hidden_size=args.hidden_size, layers=args.layers, workers=args.workers,
                    model_id=args.model, model_config=model_config, plugin_identity=plugin_identity)
    print(f"Completed {len(history)} epochs; best and latest checkpoints: {args.output}")


if __name__ == "__main__":
    main()
