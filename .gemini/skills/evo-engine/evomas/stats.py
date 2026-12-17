"""Statistics (skill: statistical-testing): Wilcoxon rank-sum (exact for small n), A12, Friedman, Holm."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as st


def ranksum_p(a: Sequence[float], b: Sequence[float]) -> Dict:
    """Two-sided Mann-Whitney U / Wilcoxon rank-sum. Exact permutation p when n1,n2 <= 10 else asymptotic."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return {"p": float("nan"), "U": float("nan"), "method": "n/a", "min_attainable_p": float("nan")}
    exact_ok = n1 <= 10 and n2 <= 10
    try:
        r = st.mannwhitneyu(a, b, alternative="two-sided", method="exact" if exact_ok else "asymptotic")
        p, U = float(r.pvalue), float(r.statistic)
    except Exception:
        p, U = float("nan"), float("nan")
    min_p = 2.0 / math.comb(n1 + n2, n1)
    return {"p": p, "U": U, "method": "exact" if exact_ok else "asymptotic", "min_attainable_p": min_p}


def a12(a: Sequence[float], b: Sequence[float]) -> float:
    """Vargha-Delaney A12 = P(a < b) + 0.5 P(a == b): >0.5 means `a` (lower error) tends to be better."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((x < y) + 0.5 * (x == y) for x in a for y in b)
    return float(gt / (len(a) * len(b)))


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = max(prev, min(1.0, (m - i) * p))
        out[k], prev = adj, adj
    return out


def friedman(table: np.ndarray) -> Dict:
    """table: (n_problems, n_methods) of mean errors (lower is better)."""
    ranks = np.apply_along_axis(st.rankdata, 1, table)
    if table.shape[0] < 2 or table.shape[1] < 3:
        return {"mean_ranks": ranks.mean(0).tolist(), "chi2": None, "p": None}
    chi2, p = st.friedmanchisquare(*[table[:, j] for j in range(table.shape[1])])
    return {"mean_ranks": ranks.mean(0).tolist(), "chi2": float(chi2), "p": float(p)}
