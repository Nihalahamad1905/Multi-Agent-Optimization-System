"""Re-derive best-known values with scipy differential evolution (sanity check of every formula)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / ".gemini" / "skills" / "evo-engine"))

import numpy as np
from scipy.optimize import differential_evolution
from evomas.benchmarks.engineering import ENGINEERING

for n, p in ENGINEERING.items():
    best = None
    for s in range(3):
        r = differential_evolution(lambda x: p.func(x)[0] + 1e7 * p.func(x)[1], list(zip(p.lb, p.ub)),
                                   seed=s, maxiter=3000, popsize=40, tol=1e-12)
        f, v = p.func(r.x)
        if v < 1e-6 and (best is None or f < best):
            best = f
    print(f"{n:18s} found={best:.6f} stored={p.f_opt:.6f} diff={abs(best - p.f_opt):.2e}")
