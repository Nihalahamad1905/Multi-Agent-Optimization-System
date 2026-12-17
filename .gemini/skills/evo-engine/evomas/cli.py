"""python .gemini/skills/evo-engine/scripts/cli.py describe|validate|analyze|list ..."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .benchmarks.registry import expand, list_all, load_problem
from .methods import METHODS
from . import stats as S

ROOT = Path(__file__).resolve().parents[4]


def describe(path):
    print(f"{'problem':22s} {'D':>3} {'class':20s} {'f*':>14}  description")
    for spec in expand(path, ROOT):
        p = load_problem(spec)
        print(f"{p.name:22s} {p.dim:3d} {p.category:20s} {p.f_opt:14.6g}  {p.description}")


def validate(path):
    cfg = yaml.safe_load(Path(path).read_text())
    errs = []
    for m in cfg["methods"]:
        if m not in METHODS:
            errs.append(f"unknown method {m}")
    n_prob = 0
    for pr in cfg["problems"]:
        try:
            for spec in expand(pr, ROOT):
                load_problem(spec); n_prob += 1
        except Exception as e:
            errs.append(f"problem {pr}: {e}")
    llm = cfg.get("llm", {}).get("backend", "mock")
    print("backend:", llm, "| problems:", n_prob, "| methods:", cfg["methods"], "| runs:", cfg.get("runs"))
    print("OK" if not errs else "ERRORS:\n" + "\n".join(errs))
    sys.exit(1 if errs else 0)


def analyze(exp_dir, baseline="ea", proposed="mas"):
    from .report import build
    out = build(exp_dir, baseline, proposed)
    print(f"analysis written to {out}")
    for f in sorted(out.iterdir()):
        print("  ", f.name)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "list":
        print("\n".join(list_all()))
    elif cmd == "describe":
        describe(sys.argv[2])
    elif cmd == "validate":
        validate(sys.argv[2])
    elif cmd == "analyze":
        analyze(sys.argv[2], *(sys.argv[3:5]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
