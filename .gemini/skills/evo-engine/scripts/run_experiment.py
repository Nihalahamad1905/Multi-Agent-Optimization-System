#!/usr/bin/env python
"""Headless experiment driver: problems x methods x seeds, equal FE budget, resumable.
usage: python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/pilot_cec2017.yaml [--smoke] [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evomas.benchmarks.registry import expand, load_problem          # noqa: E402
from evomas.llm.backend import make_backend                   # noqa: E402
from evomas.loop import run_method                            # noqa: E402
from evomas.methods import METHODS                            # noqa: E402


def one_run(job):
    prob_spec, method, seed, cfg, out_path = job
    out_path = Path(out_path)
    if out_path.exists():
        return str(out_path), "skipped"
    problem = load_problem(prob_spec)
    m = METHODS[method]
    llm_cfg = dict(cfg.get("llm", {}))
    backend = make_backend(llm_cfg, seed) if method != "ea" else None
    res = run_method(problem, m, backend, seed=seed, NP=cfg.get("NP", 20),
                     max_fes=cfg.get("max_fes_factor", 0) * problem.dim or cfg.get("max_fes", 2000),
                     n_explore=cfg.get("n_explore", 3), n_exploit=cfg.get("n_exploit", 3),
                     audit_critic=cfg.get("audit_critic", False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res))
    return str(out_path), f"err={res['final_error']:.4e} fes={res['fes_used']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 200 FEs, mock backend")
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.smoke:
        cfg.update({"runs": 1, "max_fes": 200, "max_fes_factor": 0, "NP": 10})
        cfg["llm"] = {"backend": "mock"}
        cfg["experiment_id"] = cfg.get("experiment_id", "exp") + "_smoke"
    exp = cfg.get("experiment_id", Path(a.config).stem)
    out_root = ROOT / "outputs" / "runs" / exp
    (out_root).mkdir(parents=True, exist_ok=True)
    (out_root / "config.snapshot.yaml").write_text(yaml.safe_dump(cfg))

    problems = [spec for p in cfg["problems"] for spec in expand(p, ROOT)]
    jobs = []
    for spec in problems:
        pname = load_problem(spec).name
        for method in cfg["methods"]:
            for r in range(cfg.get("runs", 10)):
                seed = cfg.get("seed0", 1000) + r
                jobs.append((spec, method, seed, cfg, out_root / pname / method / f"run_{seed}.json"))
    n_jobs = a.jobs or cfg.get("jobs", 1)
    print(f"[{exp}] {len(jobs)} runs, backend={cfg.get('llm', {}).get('backend', 'mock')}, jobs={n_jobs}")
    t0 = time.time()
    if n_jobs <= 1:
        for j in jobs:
            print(*one_run(j), sep="  ", flush=True)
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            for fut in as_completed([ex.submit(one_run, j) for j in jobs]):
                print(*fut.result(), sep="  ", flush=True)
    print(f"done in {time.time() - t0:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
