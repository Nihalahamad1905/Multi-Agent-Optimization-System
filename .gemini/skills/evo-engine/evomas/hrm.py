"""Rule-based Hallucination-Resilient Mechanism (HRM) baseline.

Reconstructed from the description of LHO (Huang et al., 2026): it only detects *mechanical*
failures - duplicates, boundary clustering and excessive similarity. It cannot judge
reasoning quality; that is the gap the Critic agent is designed to fill.
(the rule-based baseline for the Critic agent)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def hrm_filter(cands: np.ndarray, pop_norm: np.ndarray, dup_tol: float = 1e-4, sim_tol: float = 5e-3,
               boundary_frac: float = 0.5, boundary_eps: float = 1e-9) -> Tuple[np.ndarray, List[str]]:
    """cands: (m,D) in [0,1]; pop_norm: (NP,D). Returns (keep_mask, reasons)."""
    m = len(cands)
    keep = np.ones(m, dtype=bool)
    reasons = [""] * m
    D = cands.shape[1]
    for i in range(m):
        c = cands[i]
        at_bound = np.mean((c <= boundary_eps) | (c >= 1 - boundary_eps))
        if at_bound > boundary_frac:
            keep[i], reasons[i] = False, "boundary_clustering"
            continue
        d_pop = np.max(np.abs(pop_norm - c), axis=1).min() if len(pop_norm) else 1.0
        if d_pop < dup_tol:
            keep[i], reasons[i] = False, "duplicate_of_population"
            continue
        rms = np.sqrt(np.mean((pop_norm - c) ** 2, axis=1)).min() if len(pop_norm) else 1.0
        if rms < sim_tol:
            keep[i], reasons[i] = False, "too_similar_to_population"
            continue
        for j in range(i):
            if keep[j] and np.max(np.abs(cands[j] - c)) < dup_tol:
                keep[i], reasons[i] = False, "duplicate_in_batch"
                break
    return keep, reasons
