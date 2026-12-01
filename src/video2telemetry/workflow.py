"""Assemble auditable, route-disjoint training inputs from prepared segments."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .dataset import FlowWindowDataset, RGBWindowDataset
from .export import CHANNELS
from .model_registry import create_model, model_input
from .rgb import RGB_PREPROCESS
from .splits import fit_normalization, route_windows
from .training import fit_model


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_training(manifest_path, sequence_length, input_kind="flow"):
    """Load a manifest and enforce route, frame, time, flow and label isolation.

    Label files contain frame_ids, timestamps, values (N x 7), and valid.
    A convention declaration is an operator assertion, not independent proof.
    """
    if input_kind not in ("flow", "rgb"):
        raise ValueError("Unsupported input adapter")
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    split = manifest["split"]
    groups = {name: set(split[name]) for name in ("train", "validation", "test")}
    if any(not g for g in groups.values()) or any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Training, validation and test routes must be nonempty and disjoint")
    conventions = manifest["label_conventions"]
    if conventions.get("verified_by_operator") is not True or conventions.get("channels") != list(CHANNELS) or not all(isinstance(conventions.get(k), str) and conventions[k].strip() for k in ("coordinate_convention", "acceleration_convention", "timing")):
        raise ValueError("Operator must document and verify label coordinate, acceleration and timing conventions")
    datasets = {name: [] for name in groups}
    targets, signatures, seen_segments, observed_routes = [], [], set(), set()
    flow_settings = None
    for entry in manifest["segments"]:
        route, segment = entry["route_id"], entry["segment_id"]
        if not isinstance(route, str) or not route or not isinstance(segment, str) or not segment or (route, segment) in seen_segments:
            raise ValueError("Every route/segment pair must be unique and nonempty")
        seen_segments.add((route, segment))
        names = [name for name, routes in groups.items() if route in routes]
        if len(names) != 1:
            raise ValueError("Every segment route must belong to exactly one split")
        name = names[0]
        observed_routes.add(route)
        cache = (path.parent / entry["flow_cache" if input_kind == "flow" else "rgb_cache"]).resolve()
        labels_path = (path.parent / entry["labels"]).resolve()
        label_metadata_path = labels_path.with_suffix(".json")
        metadata_path = cache / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata.get("video_sha256"), str) or metadata["video_sha256"] != entry.get("video_sha256"):
            raise ValueError("Label source video hash must match flow cache")
        label_metadata = None
        if label_metadata_path.exists():
            label_metadata = json.loads(label_metadata_path.read_text(encoding="utf-8"))
            calibration = label_metadata["configuration"]
            if (label_metadata["labels_sha256"] != _sha256(labels_path)
                    or label_metadata["video_sha256"] != metadata["video_sha256"]
                    or label_metadata["source"]["original_route_id"] != route
                    or str(label_metadata["source"]["segment_id"]) != segment
                    or label_metadata["channels"] != list(CHANNELS)
                    or calibration.get("verified_by_operator") is not True
                    or any(calibration[k] != conventions[k] for k in ("coordinate_convention", "acceleration_convention", "timing"))):
                raise ValueError("Label metadata does not match the manifest or flow cache")
        settings_keys = (("weight_sha256", "preprocessing", "flow_units", "height", "width", "max_interval_s")
                         if input_kind == "flow" else ("preprocessing", "height", "width", "max_interval_s"))
        settings = {k: metadata[k] for k in settings_keys}
        if ((input_kind == "flow" and settings["flow_units"] != "pixels_per_second")
                or (input_kind == "rgb" and (metadata.get("input_kind") != "rgb" or settings["preprocessing"] != RGB_PREPROCESS))
                or flow_settings is not None and settings != flow_settings):
            raise ValueError("Input cache settings must match the selected adapter")
        flow_settings = settings
        data_name = "flow.npy" if input_kind == "flow" else "rgb.npy"
        flow = np.load(cache / data_name, mmap_mode="r", allow_pickle=False)
        flow_valid = np.load(cache / "valid.npy", allow_pickle=False)
        ids = np.load(cache / "frame_ids.npy", allow_pickle=False)
        timestamps = np.load(cache / "timestamps.npy", allow_pickle=False)
        with np.load(labels_path, allow_pickle=False) as data:
            label_ids, label_times, values, valid = (data[key] for key in ("frame_ids", "timestamps", "values", "valid"))
        if (ids.ndim != 1 or len(ids) < sequence_length or timestamps.shape != ids.shape or label_ids.shape != ids.shape
                or label_times.shape != ids.shape or not np.array_equal(ids, label_ids)
                or not np.isfinite(timestamps).all() or not np.isfinite(label_times).all()
                or np.any(np.diff(timestamps) <= 0) or not np.allclose(timestamps, label_times, rtol=0, atol=1e-6)):
            raise ValueError("Flow and label frame IDs and timestamps must match")
        expected_shape = ((len(ids)-1, 2, settings["height"], settings["width"]) if input_kind == "flow"
                          else (len(ids), 3, settings["height"], settings["width"]))
        if (flow.shape != expected_shape or input_kind == "rgb" and flow.dtype != np.uint8
                or flow_valid.shape != (len(ids) - 1,) or flow_valid.dtype != np.bool_
                or valid.shape != ids.shape or valid.dtype != np.bool_):
            raise ValueError("Flow cache dimensions do not match metadata")
        if (not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any()
                or np.any(np.diff(ids) <= 0) or not np.isfinite(settings["max_interval_s"])
                or settings["max_interval_s"] <= 0
                or np.any(flow_valid & ((np.diff(ids) != 1) | (np.diff(timestamps) > settings["max_interval_s"])))):
            raise ValueError("Flow validity conflicts with frame IDs or timing gaps")
        candidates = route_windows([route] * len(ids), [segment] * len(ids), ids, valid, split, sequence_length)[name]
        windows = [(start, stop) for start, stop in candidates if flow_valid[start:stop - 1].all()]
        if windows:
            dataset = (FlowWindowDataset(flow, values, valid, windows, flow_valid=flow_valid) if input_kind == "flow"
                       else RGBWindowDataset(flow, values, valid, windows, transition_valid=flow_valid))
            datasets[name].append(dataset)
            if name == "train":
                targets.extend(values[stop - 1] for _, stop in windows)
        files = {"labels": labels_path, "flow_metadata": metadata_path, "flow": cache / data_name,
                 "flow_valid": cache / "valid.npy", "frame_ids": cache / "frame_ids.npy",
                 "timestamps": cache / "timestamps.npy"}
        if label_metadata is not None:
            files["label_metadata"] = label_metadata_path
        signatures.append({"route_id": route, "segment_id": segment,
                           "files": {key: _sha256(file) for key, file in files.items()}})
    if observed_routes != set.union(*groups.values()):
        raise ValueError("Every route in the split must have a segment")
    if any(not datasets[name] for name in groups):
        raise ValueError("Each split needs at least one valid window")
    mean, scale = fit_normalization(targets)
    provenance = {
        "label_conventions": conventions, "flow": flow_settings, "segments": signatures,
        "sequence_length": sequence_length}
    if input_kind != "flow":
        provenance["input_kind"] = input_kind
    return {name: ConcatDataset(items) for name, items in datasets.items()}, mean, scale, split, provenance


def train(manifest_path, output, *, sequence_length=16, batch_size=4, epochs=10,
          learning_rate=0.001, patience=3, seed=0, device="cpu", resume=False,
          hidden_size=128, layers=2, workers=0, model_id="flow_gru", model_config=None, plugin_identity=None):
    if sequence_length < 2 or batch_size < 1 or workers < 0 or hidden_size < 1 or layers < 1:
        raise ValueError("Invalid training dimensions")
    kind = model_input(model_id)
    datasets, mean, scale, split, provenance = prepare_training(manifest_path, sequence_length, kind)
    torch.manual_seed(seed)
    architecture = ({"hidden_size": hidden_size, "layers": layers, "dropout": 0.1}
                    if model_config is None and model_id == "flow_gru" else
                    {} if model_config is None else model_config)
    model = create_model(model_id, architecture)
    # The global PyTorch RNG is checkpointed by fit_model, including sampler order.
    train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(datasets["validation"], batch_size=batch_size, shuffle=False, num_workers=workers)
    config = {"model_id": model_id, "architecture": architecture,
              "batch_size": batch_size, "workers": workers, "provenance": provenance}
    if plugin_identity is not None:
        config["plugin"] = plugin_identity
    return fit_model(model, train_loader, val_loader, mean=mean, scale=scale, split=split,
                     output_dir=output, config=config, seed=seed, epochs=epochs,
                     learning_rate=learning_rate, patience=patience, device=device, resume=resume)
