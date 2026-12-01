"""Route-disjoint split manifests and training-only channel normalization."""

import json
from pathlib import Path

import numpy as np


def make_splits(route_ids, *, seed=0, validation_routes=1, test_routes=1):
    routes = sorted(set(route_ids))
    if not all(isinstance(route, str) and route for route in routes):
        raise ValueError("Route IDs must be nonempty strings")
    if validation_routes < 1 or test_routes < 1 or len(routes) <= validation_routes + test_routes:
        raise ValueError("Need at least one route per split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(routes).tolist()
    return {"train": order[validation_routes + test_routes:],
            "validation": order[:validation_routes],
            "test": order[validation_routes:validation_routes + test_routes], "seed": seed}


def save_splits(path, split):
    """Persist a route-level manifest without replacing an earlier split."""
    groups = [set(split[name]) for name in ("train", "validation", "test")]
    if any(not group for group in groups) or any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Split routes must be nonempty and disjoint")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
        f.write("\n")


def fit_normalization(training_values):
    values = np.asarray(training_values, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite training rows by channel")
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    # Constant channels remain representable without division by zero.
    return mean, np.where(std > 1e-12, std, 1.0)


def route_windows(route_ids, segment_ids, frame_ids, valid, split, sequence_length):
    """Return contiguous windows without crossing route, segment or invalid frames."""
    routes = np.asarray(route_ids)
    segments = np.asarray(segment_ids)
    frames = np.asarray(frame_ids)
    valid = np.asarray(valid, dtype=bool)
    if routes.ndim != 1 or routes.shape != valid.shape or routes.shape != segments.shape or routes.shape != frames.shape or sequence_length < 2:
        raise ValueError("Invalid route, validity or sequence inputs")
    if not np.issubdtype(frames.dtype, np.integer) or (frames < 0).any():
        raise ValueError("Frame IDs must be nonnegative integers")
    keys = list(zip(routes.tolist(), segments.tolist(), frames.tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate frame IDs in a route and segment")
    groups = {name: set(split[name]) for name in ("train", "validation", "test")}
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Routes appear in multiple splits")
    if set(routes) - set.union(*groups.values()):
        raise ValueError("A route is missing from the split manifest")
    windows = {name: [] for name in groups}
    for stop in range(sequence_length, len(routes) + 1):
        start = stop - sequence_length
        route = routes[start]
        if (valid[start:stop].all() and (routes[start:stop] == route).all()
                and (segments[start:stop] == segments[start]).all()
                and (np.diff(frames[start:stop]) == 1).all()):
            name = next(name for name, members in groups.items() if route in members)
            windows[name].append((start, stop))
    return windows
