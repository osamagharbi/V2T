"""Rotation helpers; calibration must be established separately from axes."""

import numpy as np

FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])


def rotate_vectors(values, rotation):
    """Apply a proper 3D rotation to row vectors without changing their units."""
    x = np.asarray(values, dtype=float)
    r = np.asarray(rotation, dtype=float)
    if x.ndim < 1 or x.shape[-1] != 3 or r.shape != (3, 3) or not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("Expected finite three-axis vectors and a 3x3 rotation")
    if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6) or not np.isclose(np.linalg.det(r), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Rotation must be orthonormal and right-handed")
    return x @ r.T
