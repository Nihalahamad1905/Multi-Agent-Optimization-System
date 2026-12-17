"""Estimate LLM calls / tokens / wall time of a config."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / ".gemini" / "skills" / "evo-engine"))

import argparse, yaml
from evomas.benchmarks.registry import expand
from evomas.methods import METHODS

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--sec-per-call", type=float, default=6.0)
ap.add_argument("--tok-in", type=int, default=2500); ap.add_argument("--tok-out", type=int, default=600); a = ap.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
NP, runs = cfg.get("NP", 20), cfg.get("runs", 10)
N_PROB = sum(len(expand(p, ROOT)) for p in cfg["problems"])
per_gen_prop = cfg.get("n_explore", 3) + cfg.get("n_exploit", 3)
tot_calls = 0
print(f"{'method':18s} {'problems':>8} {'runs':>5} {'calls/run':>10} {'total calls':>12}")
for m in cfg["methods"]:
    mc = METHODS[m]; calls = 0
    for _ in range(N_PROB):
        fes = cfg.get("max_fes", 2000)
        gens = max(1, (fes - NP) // (NP + (per_gen_prop * 0.4 if (mc.single_call or mc.use_explorer or mc.use_exploiter) else 0)))
        per_gen = (1 if mc.single_call else (int(mc.use_explorer) + int(mc.use_exploiter))) + (1 if mc.critic in ("llm", "hrm+llm") else 0) + (1 if mc.controller == "llm" else 0)
        calls += gens * per_gen * runs
    tot_calls += calls
    print(f"{m:18s} {N_PROB:8d} {runs:5d} {calls / max(1, runs * N_PROB):10.0f} {calls:12.0f}")
jobs = cfg.get("jobs", 1)
print(f"\nTOTAL calls ~ {tot_calls:,.0f} | tokens in ~ {tot_calls * a.tok_in / 1e6:.1f}M, out ~ {tot_calls * a.tok_out / 1e6:.1f}M")
print(f"wall time ~ {tot_calls * a.sec_per_call / max(1, jobs) / 3600:.1f} h with {jobs} parallel jobs @ {a.sec_per_call}s/call")
lim = cfg.get("max_llm_calls")
if lim and tot_calls > lim:
    print(f"WARNING: estimate exceeds max_llm_calls={lim}")
