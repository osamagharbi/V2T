"""Run video-only inference using a trained checkpoint and matching RAFT weights."""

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
import torch
from video2telemetry.device import select_device
from video2telemetry.inference import StreamingPredictor, predict_to_csv
from video2telemetry.inputs import image_frames, video_frames
from video2telemetry.model_registry import load_plugin, model_from_checkpoint, verify_plugin
from video2telemetry.optical_flow import load_raft, flow_per_second
from video2telemetry.rgb import RGBPredictor, RGB_PREPROCESS
from video2telemetry.model_registry import model_input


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
    parser.add_argument("weights_or_output", type=Path, help="RAFT weights for flow models; output CSV for RGB models")
    parser.add_argument("output", type=Path, nargs="?", help="Output CSV for flow models")
    parser.add_argument("--timestamps", type=Path, help="Optional .npy array of explicit seconds")
    parser.add_argument("--images", action="store_true", help="Treat VIDEO as a directory of lexically ordered image files")
    parser.add_argument("--plugin", help="Explicit trusted Python module registering the checkpoint model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--camera-assumptions", required=True, help="Camera placement and assumptions for this recording")
    args = parser.parse_args()
    if args.images and not args.timestamps:
        parser.error("--images requires --timestamps")
    device = select_device(args.device)
    plugin_identity = load_plugin(args.plugin)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    verify_plugin(state, plugin_identity)
    config = state["config"]
    provenance = config["provenance"]
    kind = provenance.get("input_kind", "flow")
    if model_input(config.get("model_id", "flow_gru")) != kind:
        raise ValueError("Registered model input does not match checkpoint adapter")
    conventions = provenance["label_conventions"]
    if conventions.get("verified_by_operator") is not True:
        raise ValueError("Checkpoint lacks verified label conventions")
    flow_settings = provenance["flow"]
    model = model_from_checkpoint(state)
    norm = state["normalization"]
    if kind == "flow":
        if args.output is None:
            parser.error("Flow models require RAFT weights followed by output CSV")
        if flow_settings["flow_units"] != "pixels_per_second" or flow_settings["preprocessing"] != "aspect-preserving bilinear antialias, centered zero pad, RGB [-1,1]":
            raise ValueError("Checkpoint flow preprocessing is not supported")
        raft, raft_hash = load_raft(args.weights_or_output, device=device, expected_sha256=flow_settings["weight_sha256"])
        flow = partial(flow_per_second, raft, height=flow_settings["height"], width=flow_settings["width"])
        predictor = StreamingPredictor(model, flow, norm["mean"], norm["scale"],
                                       sequence_length=provenance["sequence_length"],
                                       max_interval_s=flow_settings["max_interval_s"], device=device)
        output = args.output
    elif kind == "rgb":
        if args.output is not None:
            parser.error("RGB models require only the output CSV after the checkpoint")
        if flow_settings["preprocessing"] != RGB_PREPROCESS:
            raise ValueError("Unsupported RGB preprocessing")
        raft_hash = None
        predictor = RGBPredictor(model, norm["mean"], norm["scale"], sequence_length=provenance["sequence_length"],
                                 height=flow_settings["height"], width=flow_settings["width"],
                                 max_interval_s=flow_settings["max_interval_s"], device=device)
        output = args.weights_or_output
    else:
        raise ValueError("Unsupported checkpoint input adapter")
    times = np.load(args.timestamps, allow_pickle=False) if args.timestamps else None
    if args.images:
        paths = sorted(p for p in args.video.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        if not paths:
            raise ValueError("Image directory contains no supported images")
        sequence_hash = hashlib.sha256()
        for path in paths:
            name = path.name.encode("utf-8")
            sequence_hash.update(len(name).to_bytes(8, "big"))
            sequence_hash.update(name)
            sequence_hash.update(bytes.fromhex(sha256(path)))
        frames = image_frames(paths, times)
    else:
        sequence_hash = None
        frames = video_frames(args.video, times)
    metadata = {"model_version": config.get("model_id", "flow_gru"), "checkpoint_id": sha256(args.checkpoint),
                "coordinate_convention": conventions["coordinate_convention"],
                "acceleration_convention": conventions["acceleration_convention"],
                "camera_assumptions": args.camera_assumptions,
                "timing": "explicit timestamps" if args.timestamps else "container PTS",
                "raft_sha256": raft_hash, "video_sha256": sha256(args.video) if not args.images else None,
                "image_sequence_sha256": sequence_hash.hexdigest() if sequence_hash else None,
                "timestamps_sha256": sha256(args.timestamps) if args.timestamps else None}
    print(f"Using {device}; predicting {args.video}", flush=True)
    predict_to_csv(frames, predictor, output, metadata)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
