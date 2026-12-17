"""Median + IQR convergence curves per method for one problem."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / ".gemini" / "skills" / "evo-engine"))

import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = {"ea": "#6b7280", "lho": "#d97706", "single_agent": "#7c3aed", "mas": "#0f766e"}
ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--problem", required=True); a = ap.parse_args()
exp = Path(a.exp); fig, ax = plt.subplots(figsize=(6.4, 4.2))
for mdir in sorted((exp / a.problem).glob("*")):
    curves, fopt = [], None
    for f in mdir.glob("run_*.json"):
        r = json.loads(f.read_text()); fopt = r["f_opt"]; h = np.array(r["history"])
        grid = np.linspace(h[0, 0], r["max_fes"], 200)
        curves.append(np.interp(grid, h[:, 0], h[:, 1]) - fopt)
    if not curves: continue
    c = np.maximum(np.array(curves), 1e-12)
    ax.plot(grid, np.median(c, 0), label=f"{mdir.name} (n={len(c)})", color=PAL.get(mdir.name))
    ax.fill_between(grid, np.percentile(c, 25, 0), np.percentile(c, 75, 0), alpha=0.15, color=PAL.get(mdir.name))
ax.set_yscale("log"); ax.set_xlabel("function evaluations"); ax.set_ylabel("error  f - f*"); ax.set_title(a.problem)
ax.legend(frameon=False); ax.grid(alpha=0.25); out = ROOT / "outputs" / "reports" / exp.name / "figures"; out.mkdir(parents=True, exist_ok=True)
fn = out / f"{exp.name}_{a.problem}_convergence.png"; fig.tight_layout(); fig.savefig(fn, dpi=200); print("wrote", fn)
