"""Run: python -W ignore .gemini/skills/evo-engine/tests/test_all.py"""
import json, os, stat, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))  # engine dir
from evomas.benchmarks.cec import make_cec2017, make_cec2019, CEC17_OFFICIAL_IDS
from evomas.benchmarks.engineering import ENGINEERING
from evomas.benchmarks.registry import load_problem
from evomas.llm.backend import GeminiCLIBackend, MockBackend
from evomas.llm.parse import extract_json, parse_candidates
from evomas.loop import run_method
from evomas.methods import METHODS
from evomas.problem import Evaluator, BudgetExhausted
from evomas.hrm import hrm_filter
from evomas import stats as S


def test_cec2017_optimum_value():
    for k in CEC17_OFFICIAL_IDS:
        p = make_cec2017(k, 10)
        assert p.dim == 10 and np.isfinite(p.f_opt)
    p = make_cec2017(1, 10); f = p.func(np.zeros(10))[0]; assert f > p.f_opt


def test_cec2019_x_star():
    from opfunu.cec_based import cec2019
    for k in range(1, 11):
        f = getattr(cec2019, f"F{k}2019")(); assert abs(f.evaluate(f.x_global) - f.f_global) < 1e-5


def test_engineering_known_optima():
    x = {"three_bar_truss": [0.78867513, 0.40824829], "process_synthesis": [0.5, 1.0]}
    for n, v in x.items():
        f, g = ENGINEERING[n].func(np.array(v)); assert g < 1e-6 and abs(f - ENGINEERING[n].f_opt) < 1e-2


def test_budget_exact():
    p = load_problem({"suite": "cec2017", "func": 4, "dim": 10})
    for m in ["ea", "mas", "lho"]:
        r = run_method(p, METHODS[m], MockBackend(0), seed=1, NP=10, max_fes=300)
        assert r["fes_used"] == 300


def test_parse_and_hrm():
    obj = extract_json('text ```json\n{"candidates":[{"x":[0.1,0.2],"rationale":"r"},{"x":[1,2,3]},{"x":[0.0,0.0]}]}\n``` end')
    cs = parse_candidates(obj, "candidates", 2)
    assert cs[0]["x"] is not None and cs[1]["x"] is None
    keep, why = hrm_filter(np.array([[0.0, 0.0], [0.3, 0.4]]), np.array([[0.9, 0.9]]))
    assert (not keep[0]) and keep[1]


def test_stats_small_n():
    r = S.ranksum_p([1, 2, 3], [4, 5, 6]); assert abs(r["p"] - 0.1) < 1e-9 and abs(r["min_attainable_p"] - 0.1) < 1e-9


def test_gemini_cli_stub():
    """Fake `gemini` binary: checks the stdin/JSON plumbing of GeminiCLIBackend."""
    d = tempfile.mkdtemp(); b = Path(d) / "gemini"
    b.write_text('#!/usr/bin/env python3\nimport sys,json\nsys.stdin.read()\n'
                 'print(json.dumps({"response":"```json\\n{\\"candidates\\":[{\\"x\\":[0.5,0.5]}]}\\n```","stats":{"models":{"m":{"tokens":{"prompt":10,"candidates":5}}}}}))\n')
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    be = GeminiCLIBackend(binary=str(b)); r = be.complete("sys", "user", "explorer")
    assert not r.error and r.tokens_in == 10 and extract_json(r.text)["candidates"][0]["x"] == [0.5, 0.5]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
