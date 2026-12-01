"""Simple train-only reference models for comparison with the neural model."""

import numpy as np


def mean_baseline(train_labels, count):
    labels = np.asarray(train_labels, dtype=float)
    if labels.ndim != 2 or labels.shape[1] != 7 or len(labels) == 0 or count < 0 or not np.isfinite(labels).all():
        raise ValueError("Expected finite training labels with seven channels")
    return np.broadcast_to(labels.mean(axis=0), (count, 7)).copy()


def stationary_baseline(count, *, specific_force, speed=0.0):
    """Use a caller-supplied, verified stationary specific-force reference."""
    force = np.asarray(specific_force, dtype=float)
    if force.shape != (3,) or not np.isfinite(force).all() or not np.isfinite(speed) or count < 0:
        raise ValueError("Expected finite speed and three-channel stationary specific force")
    return np.tile(np.r_[speed, force, np.zeros(3)], (count, 1))


def flow_statistics(flow):
    """Summarize BxTx2xHxW flow in its documented input units."""
    x = np.asarray(flow, dtype=float)
    if x.ndim != 5 or x.shape[2] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite flow shaped batch, time, 2, height, width")
    return np.column_stack((x.mean(axis=(1, 3, 4)), x.std(axis=(1, 3, 4)),
                            np.abs(x).mean(axis=(1, 3, 4))))


def fit_ridge(features, labels, *, regularization=1.0):
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or y.shape != (len(x), 7) or len(x) == 0 or regularization <= 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite training features and seven-channel labels")
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    centered = x - mean_x
    weights = np.linalg.solve(centered.T @ centered + regularization * np.eye(x.shape[1]), centered.T @ (y - mean_y))
    return {"mean_x": mean_x, "mean_y": mean_y, "weights": weights}


def predict_ridge(model, features):
    return (np.asarray(features, dtype=float) - model["mean_x"]) @ model["weights"] + model["mean_y"]
