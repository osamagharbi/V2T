"""Compare a saved model and train-only baselines on identical held-out windows."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baselines import fit_ridge, flow_statistics, predict_ridge, stationary_baseline
from .export import CHANNELS
from .model_registry import model_from_checkpoint, model_input, verify_plugin
from .workflow import prepare_training


def point_metrics(reference, prediction):
    """Pointwise metrics; no assumption that windows form a continuous series."""
    y = np.asarray(reference, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if y.ndim != 2 or y.shape[1] != 7 or y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected finite, aligned seven-channel predictions")
    result = {}
    for i, channel in enumerate(CHANNELS):
        a, b = y[:, i], p[:, i]
        err = b - a
        peak = np.abs(a) >= np.quantile(np.abs(a), .95)
        correlation = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else None
        result[channel] = {"samples": len(a), "mae": float(np.mean(np.abs(err))),
                           "rmse": float(np.sqrt(np.mean(err ** 2))), "bias": float(np.mean(err)),
                           "correlation": correlation, "peak_mae": float(np.mean(np.abs(err[peak]))),
                           "abs_error_p95": float(np.quantile(np.abs(err), .95))}
    return result


def compare(manifest, checkpoint, *, stationary_force, device="cpu", batch_size=4, regularization=1.0, plugin_identity=None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    verify_plugin(state, plugin_identity)
    config = state["config"]
    kind = config["provenance"].get("input_kind", "flow")
    if model_input(config.get("model_id", "flow_gru")) != kind:
        raise ValueError("Registered model input does not match checkpoint adapter")
    datasets, mean, scale, split, provenance = prepare_training(manifest, config["provenance"]["sequence_length"], kind)
    if (provenance != config["provenance"] or split != state["split"]
            or list(map(float, mean)) != state["normalization"]["mean"]
            or list(map(float, scale)) != state["normalization"]["scale"]):
        raise ValueError("Manifest, data or normalization differs from the training checkpoint")
    model = model_from_checkpoint(state)
    model.to(device).eval()
    features, targets = [], []
    for flow, label in DataLoader(datasets["train"], batch_size=batch_size, shuffle=False):
        if kind == "flow":
            features.append(flow_statistics(flow.numpy()))
        targets.append(label.numpy())
    train_targets = np.concatenate(targets)
    ridge = fit_ridge(np.concatenate(features), train_targets, regularization=regularization) if kind == "flow" else None
    references, predictions, ridge_predictions = [], [], []
    with torch.inference_mode():
        for flow, label in DataLoader(datasets["test"], batch_size=batch_size, shuffle=False):
            outputs = model(flow.to(device)).cpu().numpy() * scale + mean
            predictions.append(outputs)
            references.append(label.numpy())
            if ridge is not None:
                ridge_predictions.append(predict_ridge(ridge, flow_statistics(flow.numpy())))
    reference = np.concatenate(references)
    options = {"model": np.concatenate(predictions),
               "training_mean": np.broadcast_to(np.mean(train_targets, axis=0), reference.shape),
               "stationary": stationary_baseline(len(reference), specific_force=stationary_force)}
    if ridge is not None:
        options["flow_ridge"] = np.concatenate(ridge_predictions)
    return {"split": split, "train_windows": len(train_targets), "test_windows": len(reference),
            "regularization": regularization, "stationary_force": list(map(float, stationary_force)),
            "metrics": {name: point_metrics(reference, values) for name, values in options.items()},
            "limitations": ["No lag or spectral metrics: windows may be irregular or discontinuous.",
                            "Route-disjoint recordings can still share road scenery.",
                            "Do not tune parameters against this final test report."]}
