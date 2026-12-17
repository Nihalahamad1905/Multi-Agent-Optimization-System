"""Final-error box+strip plot per problem."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / ".gemini" / "skills" / "evo-engine"))

import argparse, json
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("exp"); a = ap.parse_args(); exp = Path(a.exp)
probs = sorted(d.name for d in exp.iterdir() if d.is_dir())
fig, axes = plt.subplots(1, len(probs), figsize=(3.2 * len(probs), 3.8), squeeze=False)
for ax, pr in zip(axes[0], probs):
    data = defaultdict(list)
    for f in (exp / pr).glob("*/run_*.json"):
        r = json.loads(f.read_text()); data[r["method"]].append(max(r["final_error"], 1e-12))
    ms = sorted(data); bp = ax.boxplot([data[m] for m in ms], showfliers=False); ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels(ms)
    for i, m in enumerate(ms, 1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(data[m])), data[m], s=8, alpha=0.6)
    ax.set_yscale("log"); ax.set_title(pr, fontsize=8); ax.tick_params(axis="x", rotation=45, labelsize=7)
out = ROOT / "outputs" / "reports" / exp.name / "figures"; out.mkdir(parents=True, exist_ok=True)
fn = out / f"{exp.name}_boxplots.png"; fig.tight_layout(); fig.savefig(fn, dpi=200); print("wrote", fn)
