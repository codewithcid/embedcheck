"""Vector comparisons shared by the probes."""

from __future__ import annotations

import numpy as np


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of matching rows. NaN where either row is zero or non-finite."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("ij,ij->i", a, b) / (na * nb)


def row_norm(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(a, dtype=np.float64), axis=1)


def health(v: np.ndarray) -> list[str]:
    """Problems with a single vector that need no reference to see."""
    out = []
    if not np.all(np.isfinite(v)):
        out.append("non-finite values")
    elif not np.any(v):
        out.append("all-zero vector")
    return out


def summarize(values: np.ndarray) -> dict:
    """min / p01 / p50 of a set of similarities, ignoring NaN (reported separately as a count)."""
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return {"n": int(v.size), "nan": int(v.size), "min": None, "p01": None, "p50": None}
    return {
        "n": int(v.size),
        "nan": int(v.size - finite.size),
        "min": float(finite.min()),
        "p01": float(np.quantile(finite, 0.01)),
        "p50": float(np.median(finite)),
    }
