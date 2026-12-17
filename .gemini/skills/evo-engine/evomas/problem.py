"""Problem + evaluator with strict function-evaluation (FE) accounting.

Every method (EA, LHO, single-agent, multi-agent, ablations) goes through the
same Evaluator, so budgets are equal by construction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

FEAS_TOL = 1e-8


class BudgetExhausted(Exception):
    """Raised when the FE budget is used up."""


@dataclass
class Problem:
    name: str
    suite: str                       # cec2017 | cec2019 | engineering | custom
    dim: int
    lb: np.ndarray
    ub: np.ndarray
    func: Callable[[np.ndarray], Tuple[float, float]]   # x -> (f, total_violation)
    f_opt: float                     # best-known / bias value (error = f - f_opt)
    category: str = ""               # unimodal | multimodal | hybrid | composition | constrained ...
    constrained: bool = False
    description: str = ""
    meta: Dict = field(default_factory=dict)

    def norm(self, x: np.ndarray) -> np.ndarray:
        return (x - self.lb) / (self.ub - self.lb)

    def denorm(self, u: np.ndarray) -> np.ndarray:
        return self.lb + np.clip(u, 0.0, 1.0) * (self.ub - self.lb)


def rank_key(f: float, v: float) -> Tuple[int, float]:
    """Deb's feasibility rules as a sortable key (smaller is better)."""
    if v <= FEAS_TOL:
        return (0, f)
    return (1, v)


class Evaluator:
    """Counts FEs, tracks best-so-far, supports un-counted 'audit' evaluation."""

    def __init__(self, problem: Problem, max_fes: int):
        self.p = problem
        self.max_fes = int(max_fes)
        self.fes = 0
        self.best_x: Optional[np.ndarray] = None
        self.best_f = math.inf
        self.best_v = math.inf
        self.best_key = (2, math.inf)
        self.history: List[Tuple[int, float, float]] = []   # (fes, best_f, best_v)
        self.audit_calls = 0

    @property
    def remaining(self) -> int:
        return self.max_fes - self.fes

    def __call__(self, x: np.ndarray) -> Tuple[float, float]:
        if self.fes >= self.max_fes:
            raise BudgetExhausted()
        x = np.clip(np.asarray(x, dtype=float), self.p.lb, self.p.ub)
        f, v = self.p.func(x)
        f = float(f)
        v = float(v)
        if not math.isfinite(f):
            f = 1e30
        if not math.isfinite(v):
            v = 1e30
        self.fes += 1
        k = rank_key(f, v)
        if k < self.best_key:
            self.best_key, self.best_f, self.best_v, self.best_x = k, f, v, x.copy()
        self.history.append((self.fes, self.best_f, self.best_v))
        return f, v

    def audit(self, x: np.ndarray) -> Tuple[float, float]:
        """Evaluate WITHOUT consuming budget (used only to measure Critic precision/recall)."""
        self.audit_calls += 1
        x = np.clip(np.asarray(x, dtype=float), self.p.lb, self.p.ub)
        f, v = self.p.func(x)
        return float(f), float(v)

    def error(self) -> float:
        return self.best_f - self.p.f_opt

    def error_at(self, checkpoints: List[int]) -> List[float]:
        out, j, last = [], 0, math.inf
        for c in sorted(checkpoints):
            while j < len(self.history) and self.history[j][0] <= c:
                last = self.history[j][1]
                j += 1
            out.append(last - self.p.f_opt)
        return out
