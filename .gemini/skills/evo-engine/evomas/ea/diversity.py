"""Population diversity / stagnation metrics (skill: diversity-metrics)."""
from __future__ import annotations

import numpy as np


def diversity(Xn: np.ndarray) -> float:
    """Mean per-dimension std in normalised [0,1] space (0 = collapsed, ~0.29 = uniform)."""
    return float(np.mean(np.std(Xn, axis=0)))


def mean_pairwise(Xn: np.ndarray) -> float:
    d = np.linalg.norm(Xn[:, None, :] - Xn[None, :, :], axis=-1)
    n = len(Xn)
    return float(d.sum() / (n * (n - 1) + 1e-12))
