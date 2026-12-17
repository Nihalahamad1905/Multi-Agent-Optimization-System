"""Detailed analysis of an experiment folder -> outputs/reports/<exp>/ (every calculation is written out).

Files
  report.md                     human-readable analysis with every table + the formulas used
  per_run.csv                   one row per run (error, FEs, feasibility, time, LLM calls/tokens, counters, best design vector)
  summary.csv                   per problem x method: n, mean, std, median, Q1, Q3, best, worst, feasible %
  tests_vs_<baseline>.csv       per problem x method: U, p, p-method, min attainable p, A12, +/=/- (alpha 0.05)
  ranks.csv                     per-problem ranks (1 = lowest mean error), mean ranks, Friedman chi2/p, Holm vs proposed
  checkpoints.csv               median error at 10%...100% of the FE budget
  llm_cost.csv                  calls, tokens, LLM seconds, wall seconds, acceptance / insertion / rejection counters
  critic_audit.csv              TP/FP/FN/TN, precision, recall (only when audit_critic was on) + category counts
  figures/                      convergence + box plots
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from scipy import stats as st

from . import stats as S

ROOT = Path(__file__).resolve().parents[4]
FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _fmt(x, p=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{p}e}" if (abs(x) >= 1e5 or (0 < abs(x) < 1e-3)) else f"{x:.{p}g}"


def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _md_table(rows: List[Dict], cols: List[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c)) if isinstance(r.get(c), (float, np.floating)) else ("" if r.get(c) is None else str(r.get(c))) for c in cols) + " |")
    return "\n".join(out)


def build(exp_dir, baseline="ea", proposed="mas", figures=True) -> Path:
    exp = Path(exp_dir)
    cfg = {}
    if (exp / "config.snapshot.yaml").exists():
        cfg = yaml.safe_load((exp / "config.snapshot.yaml").read_text())
    runs = [json.loads(f.read_text()) for f in sorted(exp.glob("*/*/run_*.json"))]
    if not runs:
        raise SystemExit(f"no run files under {exp}")
    out = ROOT / "outputs" / "reports" / exp.name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    problems = sorted({r["problem"] for r in runs})
    methods = [m for m in (cfg.get("methods") or []) if any(r["method"] == m for r in runs)] or sorted({r["method"] for r in runs})
    by = defaultdict(list)
    for r in runs:
        by[(r["problem"], r["method"])].append(r)

    # ---------------------------------------------------------------- per_run.csv
    per_run = []
    for r in runs:
        c, l = r["counters"], (r.get("llm") or {})
        per_run.append({"problem": r["problem"], "method": r["method"], "seed": r["seed"], "dim": r["dim"], "f_opt": r["f_opt"],
                        "best_f": r["best_f"], "final_error": r["final_error"], "best_violation": r["best_viol"], "feasible": r["feasible"],
                        "fes_used": r["fes_used"], "max_fes": r["max_fes"], "generations": r["generations"], "wall_seconds": r["wall_seconds"],
                        "llm_calls": l.get("calls"), "llm_errors": l.get("errors"), "tokens_in": l.get("tokens_in"), "tokens_out": l.get("tokens_out"),
                        "llm_seconds": l.get("llm_seconds"), "proposed": c["proposed"], "malformed": c["malformed"], "hrm_rejected": c["hrm_rejected"],
                        "critic_rejected": c["critic_rejected"], "evaluated_llm": c["evaluated_llm"], "inserted_llm": c["inserted_llm"],
                        "new_best_llm": c["new_best_llm"], "fallback_ea": c["fallback_ea"], "audit_tp": c["audit_tp"], "audit_fp": c["audit_fp"],
                        "audit_fn": c["audit_fn"], "audit_tn": c["audit_tn"], "best_x": " ".join(f"{v:.8g}" for v in (r["best_x"] or []))})
    _write_csv(out / "per_run.csv", per_run)

    # ---------------------------------------------------------------- completeness
    exp_runs = cfg.get("runs")
    comp = []
    for p in problems:
        for m in methods:
            rs = by.get((p, m), [])
            comp.append({"problem": p, "method": m, "runs_found": len(rs), "runs_expected": exp_runs,
                         "all_fes_equal_budget": all(x["fes_used"] == x["max_fes"] for x in rs) if rs else False,
                         "non_finite": sum(not math.isfinite(x["final_error"]) for x in rs),
                         "llm_error_rate": (float(np.mean([(x["llm"]["errors"] / max(1, x["llm"]["calls"])) for x in rs if x.get("llm")])) if any(x.get("llm") for x in rs) else None)})

    # ---------------------------------------------------------------- summary.csv
    summary, errs = [], {}
    for p in problems:
        for m in methods:
            rs = by.get((p, m), [])
            if not rs:
                continue
            e = np.array([x["final_error"] for x in rs])
            errs[(p, m)] = e
            summary.append({"problem": p, "method": m, "n": len(e), "mean": e.mean(), "std": e.std(ddof=1) if len(e) > 1 else 0.0,
                            "median": float(np.median(e)), "q1": float(np.percentile(e, 25)), "q3": float(np.percentile(e, 75)),
                            "best": e.min(), "worst": e.max(), "feasible_pct": 100.0 * float(np.mean([x["feasible"] for x in rs]))})
    _write_csv(out / "summary.csv", summary)

    # ---------------------------------------------------------------- tests
    tests = []
    for p in problems:
        if (p, baseline) not in errs:
            continue
        for m in methods:
            if m == baseline or (p, m) not in errs:
                continue
            a, b = errs[(p, m)], errs[(p, baseline)]
            t = S.ranksum_p(a, b)
            sig = t["p"] < 0.05 if math.isfinite(t["p"]) else False
            sign = "=" if not sig else ("+" if np.median(a) < np.median(b) else "-")
            tests.append({"problem": p, "method": m, "baseline": baseline, "n_method": len(a), "n_baseline": len(b), "U": t["U"], "p": t["p"],
                          "p_method": t["method"], "min_attainable_p": t["min_attainable_p"], "A12": S.a12(a, b),
                          "median_method": float(np.median(a)), "median_baseline": float(np.median(b)), "sign": sign})
    _write_csv(out / f"tests_vs_{baseline}.csv", tests)

    # ---------------------------------------------------------------- ranks / Friedman / Holm
    common = [p for p in problems if all((p, m) in errs for m in methods)]
    ranks_rows, fr, holm = [], None, {}
    if common:
        mean_tab = np.array([[errs[(p, m)].mean() for m in methods] for p in common])
        rk = np.apply_along_axis(st.rankdata, 1, mean_tab)
        for i, p in enumerate(common):
            ranks_rows.append({"problem": p, **{m: rk[i, j] for j, m in enumerate(methods)}})
        ranks_rows.append({"problem": "MEAN RANK", **{m: float(rk[:, j].mean()) for j, m in enumerate(methods)}})
        if len(common) >= 2 and len(methods) >= 3:
            chi2, pf = st.friedmanchisquare(*[mean_tab[:, j] for j in range(len(methods))])
            fr = {"chi2": float(chi2), "p": float(pf), "n_problems": len(common), "k_methods": len(methods)}
        if proposed in methods and len(common) >= 2:
            pv = {}
            jp = methods.index(proposed)
            for j, m in enumerate(methods):
                if m != proposed:
                    d = mean_tab[:, jp] - mean_tab[:, j]
                    pv[m] = 1.0 if np.all(d == 0) else float(st.wilcoxon(mean_tab[:, jp], mean_tab[:, j], zero_method="wilcox").pvalue)
            ha = S.holm(pv)
            holm = {m: (pv[m], ha[m]) for m in pv}
            for m, (raw, adj) in holm.items():
                ranks_rows.append({"problem": f"Wilcoxon signed-rank {proposed} vs {m} (paired over {len(common)} problems)", "raw_p": raw, "holm_p": adj})
        _write_csv(out / "ranks.csv", ranks_rows)

    # ---------------------------------------------------------------- checkpoints
    cps = []
    for p in problems:
        for m in methods:
            rs = by.get((p, m), [])
            if not rs:
                continue
            row = {"problem": p, "method": m}
            for fr_ in FRACS:
                vals = []
                for x in rs:
                    h = x["history"]; target = fr_ * x["max_fes"]; last = None
                    for fes, bf, _ in h:
                        if fes <= target:
                            last = bf
                    vals.append((last if last is not None else h[0][1]) - x["f_opt"])
                row[f"{int(fr_ * 100)}%"] = float(np.median(vals))
            cps.append(row)
    _write_csv(out / "checkpoints.csv", cps)

    # ---------------------------------------------------------------- llm cost + behaviour
    cost = []
    for m in methods:
        rs = [x for x in runs if x["method"] == m]
        if not rs:
            continue
        c = lambda k: float(np.mean([x["counters"][k] for x in rs]))
        l = lambda k: float(np.mean([(x.get("llm") or {}).get(k, 0) or 0 for x in rs]))
        prop = c("proposed")
        cost.append({"method": m, "runs": len(rs), "wall_s": float(np.mean([x["wall_seconds"] for x in rs])), "llm_calls": l("calls"), "llm_errors": l("errors"),
                     "tokens_in": l("tokens_in"), "tokens_out": l("tokens_out"), "llm_s": l("llm_seconds"), "proposed": prop, "malformed": c("malformed"),
                     "hrm_rejected": c("hrm_rejected"), "critic_rejected": c("critic_rejected"), "evaluated_llm": c("evaluated_llm"),
                     "inserted_llm": c("inserted_llm"), "new_best_llm": c("new_best_llm"),
                     "accept_rate": c("evaluated_llm") / prop if prop else None, "insert_rate_of_evaluated": c("inserted_llm") / c("evaluated_llm") if c("evaluated_llm") else None})
    base_wall = next((r["wall_s"] for r in cost if r["method"] == baseline), None)
    for r in cost:
        r["wall_ratio_vs_" + baseline] = (r["wall_s"] / base_wall) if base_wall else None
    _write_csv(out / "llm_cost.csv", cost)

    # ---------------------------------------------------------------- critic audit
    audit, cats = [], []
    for p in problems:
        for m in methods:
            rs = by.get((p, m), [])
            if not rs or not any(x["counters"]["audit_tp"] + x["counters"]["audit_fp"] + x["counters"]["audit_fn"] + x["counters"]["audit_tn"] for x in rs):
                continue
            tp, fp, fn, tn = (sum(x["counters"][k] for x in rs) for k in ("audit_tp", "audit_fp", "audit_fn", "audit_tn"))
            audit.append({"problem": p, "method": m, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                          "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
                          "base_rate_good": (tp + fn) / (tp + fp + fn + tn)})
            cnt = Counter()
            for x in rs:
                for e in x["critic_log"]:
                    cnt[(e["source"], e.get("stage", "accepted"), e.get("category") or e.get("reason") or "", e["accepted"])] += 1
            for (src, stage, cat, acc), n in sorted(cnt.items()):
                cats.append({"problem": p, "method": m, "source": src, "stage": stage, "category_or_reason": cat, "accepted": acc, "count": n})
    if audit:
        _write_csv(out / "critic_audit.csv", audit)
    if cats:
        _write_csv(out / "critic_categories.csv", cats)

    # ---------------------------------------------------------------- figures
    if figures:
        try:
            sd = ROOT / ".gemini" / "skills" / "results-analysis" / "scripts"
            for p in problems:
                subprocess.run([sys.executable, "-W", "ignore", str(sd / "plot_convergence.py"), str(exp), "--problem", p], capture_output=True, timeout=120)
            subprocess.run([sys.executable, "-W", "ignore", str(sd / "plot_boxplots.py"), str(exp)], capture_output=True, timeout=120)
        except Exception:
            pass

    # ---------------------------------------------------------------- report.md
    L = []
    L.append(f"# Analysis of experiment `{exp.name}`\n")
    L.append("## 1. Setup and completeness\n")
    L.append(f"- config: methods {methods}; runs/cell {exp_runs}; NP {cfg.get('NP')}; max_fes {cfg.get('max_fes')} (x D if max_fes_factor); seeds from {cfg.get('seed0', 1000)}; "
             f"back-end `{(cfg.get('llm') or {}).get('backend')}` model `{(cfg.get('llm') or {}).get('model')}`; audit_critic {cfg.get('audit_critic')}.")
    L.append(f"- {len(runs)} run files, {len(problems)} problems. Baseline for tests: `{baseline}`; proposed: `{proposed}`.")
    if (cfg.get("llm") or {}).get("backend") == "mock":
        L.append("- **WARNING: back-end is `mock` - these numbers test the pipeline only and must not be reported as LLM results.**")
    bad = [r for r in comp if r["runs_found"] != r["runs_expected"] or not r["all_fes_equal_budget"] or r["non_finite"]]
    L.append(f"- completeness check: {'all cells complete, every run used exactly max_fes' if not bad else str(len(bad)) + ' cells need attention (see below)'}.\n")
    if bad:
        L.append(_md_table(bad, ["problem", "method", "runs_found", "runs_expected", "all_fes_equal_budget", "non_finite"]) + "\n")
    L.append("## 2. Final error per problem and method\nerror = f(best) - f*, lower is better. Test column = two-sided Wilcoxon rank-sum vs the baseline.\n")
    for p in problems:
        rows = []
        for r in [s for s in summary if s["problem"] == p]:
            t = next((x for x in tests if x["problem"] == p and x["method"] == r["method"]), None)
            rows.append({**r, "U": t["U"] if t else None, "p": t["p"] if t else None, "p_type": t["p_method"] if t else "", "A12": t["A12"] if t else None, "sign": t["sign"] if t else "base"})
        L.append(f"### {p}\n")
        L.append(_md_table(rows, ["method", "n", "mean", "std", "median", "q1", "q3", "best", "worst", "feasible_pct", "U", "p", "p_type", "A12", "sign"]) + "\n")
    L.append("## 3. Win / tie / loss versus the baseline (alpha = 0.05)\n")
    wtl = []
    for m in methods:
        if m == baseline:
            continue
        ts = [t for t in tests if t["method"] == m]
        wtl.append({"method": m, "+ (better)": sum(t["sign"] == "+" for t in ts), "= (no sig. diff)": sum(t["sign"] == "=" for t in ts), "- (worse)": sum(t["sign"] == "-" for t in ts), "problems": len(ts)})
    L.append(_md_table(wtl, ["method", "+ (better)", "= (no sig. diff)", "- (worse)", "problems"]) + "\n")
    L.append("## 4. Ranking across problems\n")
    if ranks_rows:
        L.append("Ranks of the mean error per problem (1 = best). Ties get average ranks.\n")
        L.append(_md_table([r for r in ranks_rows if "raw_p" not in r], ["problem"] + methods) + "\n")
        if fr:
            L.append(f"Friedman test: chi2 = {fr['chi2']:.4f}, p = {fr['p']:.4g} (n = {fr['n_problems']} problems, k = {fr['k_methods']} methods).\n")
        if proposed in methods and holm:
            L.append(f"Paired Wilcoxon signed-rank of `{proposed}` vs each method over the per-problem mean errors, Holm-adjusted:\n")
            L.append(_md_table([{"vs": m, "raw p": v[0], "Holm p": v[1]} for m, v in holm.items()], ["vs", "raw p", "Holm p"]) + "\n")
    else:
        L.append("Not available (needs every method on every problem).\n")
    L.append("## 5. Convergence (median error at fractions of the FE budget)\n")
    L.append(_md_table([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in cps], ["problem", "method", "10%", "30%", "50%", "70%", "100%"]) + "\n\nFull 10-point table: `checkpoints.csv`. Figures: `figures/`.\n")
    L.append("## 6. LLM cost and behaviour (means per run)\n")
    L.append(_md_table(cost, ["method", "runs", "wall_s", f"wall_ratio_vs_{baseline}", "llm_calls", "llm_errors", "tokens_in", "tokens_out", "proposed", "malformed", "hrm_rejected", "critic_rejected", "evaluated_llm", "inserted_llm", "new_best_llm", "accept_rate", "insert_rate_of_evaluated"]) + "\n")
    L.append("accept_rate = evaluated_llm / proposed (candidates that survived the filters and cost one FE); insert_rate_of_evaluated = inserted_llm / evaluated_llm (entered the population). Rejected candidates cost 0 FEs.\n")
    L.append("## 7. Critic audit (ground truth)\n")
    if audit:
        L.append("A candidate is `good` if it would beat the worst population member. TP = accepted & good, FP = accepted & not good, FN = rejected & good, TN = rejected & not good. Audit evaluations are not charged to the budget.\n")
        L.append(_md_table(audit, ["problem", "method", "TP", "FP", "FN", "TN", "precision", "recall", "base_rate_good"]) + "\n\nRejection categories: `critic_categories.csv`.\n")
    else:
        L.append("Not available (set `audit_critic: true`).\n")
    cons = [p for p in problems if any(by.get((p, m), [{}])[0].get("suite") == "engineering" for m in methods if by.get((p, m)))]
    if cons:
        L.append("## 8. Best design found per engineering problem\n")
        rows = []
        for p in cons:
            for m in methods:
                rs = by.get((p, m), [])
                feas = [x for x in rs if x["feasible"]]
                if feas:
                    b = min(feas, key=lambda x: x["best_f"])
                    rows.append({"problem": p, "method": m, "feasible_runs": f"{len(feas)}/{len(rs)}", "best_f": b["best_f"], "violation": b["best_viol"], "design x": " ".join(f"{v:.6g}" for v in b["best_x"])})
                elif rs:
                    rows.append({"problem": p, "method": m, "feasible_runs": f"0/{len(rs)}", "best_f": None, "violation": None, "design x": ""})
        L.append(_md_table(rows, ["problem", "method", "feasible_runs", "best_f", "violation", "design x"]) + "\n")
    L.append("## 9. How every number is computed\n")
    L.append("""- **error** = best objective value found - f* (f* as stored in the benchmark code; for engineering problems the independently verified best-known value). Constrained runs: the best *feasible* point wins (Deb rules); a run that never became feasible reports the lowest violation point and `feasible=False`.
- **mean / std / median / Q1 / Q3 / best / worst** over the independent runs of one problem-method cell; std uses n-1.
- **Wilcoxon rank-sum (Mann-Whitney U)**: two-sided, H0 = equal error distributions. U is the statistic of the *method* sample; p is exact (permutation) when both samples have <= 10 runs, otherwise asymptotic. `min_attainable_p = 2 / C(n1+n2, n1)`.
- **sign**: `+` p < 0.05 and median error lower than baseline; `-` p < 0.05 and higher; `=` otherwise.
- **A12** (Vargha-Delaney) = P(error_method < error_baseline) + 0.5 P(equal); > 0.5 favours the method.
- **Friedman**: ranks of per-problem mean errors, chi-square test over problems; **Holm**: p_(i) * (m - i + 1) in ascending order with monotone enforcement, on paired Wilcoxon signed-rank p-values.
- **Convergence checkpoints**: median over runs of (best-so-far at the last evaluation <= fraction x max_fes) - f*.
- **Critic precision** = TP/(TP+FP), **recall** = TP/(TP+FN), **base_rate_good** = (TP+FN)/all audited candidates.
- **FE budget**: every method uses the same Evaluator; initial population counts; rejected candidates are never evaluated.
- Raw per-run values behind every table: `per_run.csv`; raw run files: `outputs/runs/%s/`.
""" % exp.name)
    (out / "report.md").write_text("\n".join(L))
    return out
