"""Traditional EA operator: DE/current-to-pbest/1/bin with jDE-style parameter self-adaptation
and Deb feasibility rules. This is the stability anchor that runs EVERY generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..problem import BudgetExhausted, Evaluator, rank_key


@dataclass
class Population:
    X: np.ndarray
    F: np.ndarray
    V: np.ndarray
    Fi: np.ndarray        # per-individual DE scale factor
    CRi: np.ndarray       # per-individual crossover rate

    @property
    def n(self) -> int:
        return len(self.F)

    def order(self) -> np.ndarray:
        keys = [rank_key(f, v) for f, v in zip(self.F, self.V)]
        return np.array(sorted(range(self.n), key=lambda i: keys[i]))

    def worst(self) -> int:
        return int(self.order()[-1])

    def best(self) -> int:
        return int(self.order()[0])


def init_population(ev: Evaluator, NP: int, rng: np.random.Generator, seed_X: Optional[np.ndarray] = None) -> Population:
    p = ev.p
    X = p.lb + rng.random((NP, p.dim)) * (p.ub - p.lb)
    if seed_X is not None:
        X[: len(seed_X)] = seed_X
    F = np.empty(NP)
    V = np.empty(NP)
    for i in range(NP):
        F[i], V[i] = ev(X[i])
    return Population(X, F, V, np.full(NP, 0.5), np.full(NP, 0.9))


def de_generation(pop: Population, ev: Evaluator, rng: np.random.Generator, pbest: float = 0.1) -> int:
    """One DE generation. Returns number of successful trials. May raise BudgetExhausted."""
    p = ev.p
    NP, D = pop.X.shape
    order = pop.order()
    n_p = max(2, int(round(pbest * NP)))
    success = 0
    for i in range(NP):
        # jDE parameter adaptation
        Fi = rng.uniform(0.1, 1.0) if rng.random() < 0.1 else pop.Fi[i]
        CRi = rng.random() if rng.random() < 0.1 else pop.CRi[i]
        pb = pop.X[order[rng.integers(n_p)]]
        r1, r2 = rng.choice([j for j in range(NP) if j != i], 2, replace=False)
        mutant = pop.X[i] + Fi * (pb - pop.X[i]) + Fi * (pop.X[r1] - pop.X[r2])
        # bound repair: midpoint rule
        lo, hi = mutant < p.lb, mutant > p.ub
        mutant = np.where(lo, (p.lb + pop.X[i]) / 2, mutant)
        mutant = np.where(hi, (p.ub + pop.X[i]) / 2, mutant)
        mask = rng.random(D) < CRi
        mask[rng.integers(D)] = True
        trial = np.where(mask, mutant, pop.X[i])
        ft, vt = ev(trial)
        if rank_key(ft, vt) <= rank_key(pop.F[i], pop.V[i]):
            pop.X[i], pop.F[i], pop.V[i], pop.Fi[i], pop.CRi[i] = trial, ft, vt, Fi, CRi
            success += 1
    return success
