"""One generic generation loop. All methods share it, so budgets are equal by construction."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np

from .agents import AgentRunner
from .ea.de import Population, de_generation, init_population
from .ea.diversity import diversity
from .hrm import hrm_filter
from .llm.backend import Backend
from .methods import MethodCfg
from .problem import BudgetExhausted, Evaluator, Problem, rank_key


def _allocation(cfg: MethodCfg, n_e: int, n_x: int, stag: int, div: float, improved: bool, base: int):
    """Rule-based exploration/exploitation controller (see knowledge/patterns/exploration_exploitation_balance.md)."""
    if cfg.controller != "rule":
        return n_e, n_x, "fixed"
    if stag >= 5 or div < 0.05:
        n_e, n_x, why = min(2 * base, n_e + 1), max(1, n_x - 1), "stagnation/low diversity -> explore"
    elif improved:
        n_e, n_x, why = max(1, n_e - 1), min(2 * base, n_x + 1), "improving -> exploit"
    else:
        why = "hold"
    return n_e, n_x, why


def run_method(problem: Problem, cfg: MethodCfg, backend: Optional[Backend], *, seed: int, NP: int = 20,
               max_fes: int = 2000, n_explore: int = 3, n_exploit: int = 3, audit_critic: bool = False,
               max_gens: int = 100000, log=lambda *_: None) -> Dict:
    rng = np.random.default_rng(seed)
    ev = Evaluator(problem, max_fes)
    t0 = time.time()
    agents = AgentRunner(backend, problem) if (backend and (cfg.use_explorer or cfg.use_exploiter or cfg.single_call)) else None
    gens: List[Dict] = []
    critic_log: List[Dict] = []
    counters = dict(proposed=0, malformed=0, hrm_rejected=0, critic_rejected=0, evaluated_llm=0,
                    inserted_llm=0, new_best_llm=0, fallback_ea=0, audit_tp=0, audit_fp=0, audit_fn=0, audit_tn=0)
    n_e, n_x = n_explore, n_exploit
    pop = None
    try:
        pop = init_population(ev, NP, rng)
        gen, stag, empty = 0, 0, 0
        best_prev = ev.best_f
        while ev.remaining > 0 and gen < max_gens:
            gen += 1
            fes_before = ev.fes
            # ---------------- traditional EA operator (stability anchor)
            if cfg.use_ea or empty >= 3:
                if not cfg.use_ea:
                    counters["fallback_ea"] += 1
                de_generation(pop, ev, rng)
            # ---------------- LLM agent phase
            if agents is not None and ev.remaining > 0:
                Xn = problem.norm(pop.X)
                div = diversity(Xn)
                improved = ev.best_f < best_prev - 1e-12 * max(1.0, abs(best_prev))
                stag = 0 if improved else stag + 1
                best_prev = ev.best_f
                n_e, n_x, why = _allocation(cfg, n_e, n_x, stag, div, improved, max(n_explore, n_exploit))
                stats = {"diversity": round(div, 4), "stagnation_gens": stag, "best_f": float(f"{ev.best_f:.6g}"),
                         "fes_left": ev.remaining}
                proposals: List[Dict] = []
                if cfg.single_call:
                    c, _ = agents.single(pop, gen, ev.remaining, stats, n_explore + n_exploit)
                    proposals += c
                else:
                    if cfg.use_explorer and n_e > 0:
                        c, _ = agents.explorer(pop, gen, ev.remaining, stats, n_e)
                        for k in c:
                            k["source"] = "explorer"
                        proposals += c
                    if cfg.use_exploiter and n_x > 0:
                        c, _ = agents.exploiter(pop, gen, ev.remaining, stats, n_x)
                        for k in c:
                            k["source"] = "exploiter"
                        proposals += c
                counters["proposed"] += len(proposals)
                valid = [c for c in proposals if c.get("x") is not None]
                counters["malformed"] += len(proposals) - len(valid)
                keep = np.ones(len(valid), bool)
                verdicts: List[Dict] = [{} for _ in valid]
                if valid and cfg.critic in ("hrm", "hrm+llm"):
                    k2, why_hrm = hrm_filter(np.array([c["x"] for c in valid]), Xn)
                    for i, (ok, r) in enumerate(zip(k2, why_hrm)):
                        if not ok:
                            keep[i] = False
                            verdicts[i] = {"stage": "hrm", "accept": False, "reason": r}
                            counters["hrm_rejected"] += 1
                if valid and cfg.critic in ("llm", "hrm+llm"):
                    idx = [i for i in range(len(valid)) if keep[i]]
                    if idx:
                        dec, _ = agents.critic(pop, gen, stats, [valid[i] for i in idx])
                        for j, i in enumerate(idx):
                            d = dec.get(j)
                            if d is None:                       # missing verdict => reject (fail-safe)
                                d = {"accept": False, "reason": "no_verdict", "category": "missing", "confidence": 0.0}
                            verdicts[i] = {"stage": "critic", **d}
                            if not d["accept"]:
                                keep[i] = False
                                counters["critic_rejected"] += 1
                # optional ground-truth audit of EVERY filtered-out candidate (does not use FE budget)
                worst_key = rank_key(pop.F[pop.worst()], pop.V[pop.worst()])
                if audit_critic:
                    for i, c in enumerate(valid):
                        fa, va = ev.audit(problem.denorm(c["x"]))
                        good = rank_key(fa, va) < worst_key
                        key = ("audit_tp" if good else "audit_fp") if keep[i] else ("audit_fn" if good else "audit_tn")
                        counters[key] += 1
                # ---------------- evaluate accepted candidates (the only LLM-related FE cost)
                n_ins = 0
                for i, c in enumerate(valid):
                    critic_log.append({"gen": gen, "source": c["source"], "accepted": bool(keep[i]),
                                       **{k: v for k, v in verdicts[i].items() if k != "accept"}})
                    if not keep[i]:
                        continue
                    if ev.remaining <= 0:
                        break
                    x = problem.denorm(c["x"])
                    old_best = ev.best_f
                    f, v = ev(x)
                    counters["evaluated_llm"] += 1
                    w = pop.worst()
                    if rank_key(f, v) < rank_key(pop.F[w], pop.V[w]):
                        pop.X[w], pop.F[w], pop.V[w] = x, f, v
                        counters["inserted_llm"] += 1
                        n_ins += 1
                        if f < old_best:
                            counters["new_best_llm"] += 1
                gens.append({"gen": gen, "fes": ev.fes, "best": ev.best_f, "diversity": round(div, 4), "n_e": n_e,
                             "n_x": n_x, "controller": why, "proposed": len(proposals),
                             "accepted": int(keep.sum()), "inserted": n_ins})
            else:
                gens.append({"gen": gen, "fes": ev.fes, "best": ev.best_f})
            empty = empty + 1 if ev.fes == fes_before else 0
            log(f"gen {gen:4d} fes {ev.fes:6d} best_err {ev.error():.4e}")
    except BudgetExhausted:
        pass

    n_acc = counters["evaluated_llm"]
    out = {
        "problem": problem.name, "suite": problem.suite, "method": cfg.name, "seed": seed, "dim": problem.dim,
        "NP": NP, "max_fes": max_fes, "fes_used": ev.fes, "best_f": ev.best_f, "best_viol": ev.best_v,
        "f_opt": problem.f_opt, "final_error": ev.error(), "feasible": bool(ev.best_v <= 1e-8),
        "best_x": None if ev.best_x is None else [float(v) for v in ev.best_x],
        "generations": len(gens), "wall_seconds": round(time.time() - t0, 3),
        "history": [(int(h[0]), float(h[1]), float(h[2])) for h in ev.history[:: max(1, len(ev.history) // 400)]],
        "counters": counters,
        "critic_acceptance_rate": (n_acc / counters["proposed"]) if counters["proposed"] else None,
        "llm": backend.stats() if backend and agents is not None else None,
        "gen_log": gens[:2000], "critic_log": critic_log[:5000],
    }
    if audit_critic and cfg.critic != "none":
        tp, fp, fn = counters["audit_tp"], counters["audit_fp"], counters["audit_fn"]
        out["critic_precision"] = tp / (tp + fp) if tp + fp else None
        out["critic_recall"] = tp / (tp + fn) if tp + fn else None
    return out
