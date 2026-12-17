"""Agent wrappers. System prompts (incl. output format) are read from .gemini/agents/<name>.md so the Gemini-CLI
interactive agents and the headless experiment driver share ONE definition."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .ea.de import Population
from .llm.backend import Backend
from .llm.parse import extract_json, parse_candidates, parse_decisions
from .problem import Problem

ROOT = Path(__file__).resolve().parents[4]


def load_agent_prompt(name: str) -> str:
    text = (ROOT / ".gemini" / "agents" / f"{name}.md").read_text()
    m = re.match(r"^---\n.*?\n---\n(.*)$", text, flags=re.S)
    return (m.group(1) if m else text).strip()


def _fmt(v: float) -> float:
    return float(f"{v:.6g}")


def population_payload(problem: Problem, pop: Population, max_rows: int = 20) -> List[Dict]:
    order = pop.order()[:max_rows]
    Xn = problem.norm(pop.X)
    return [{"id": int(i), "rank": r, "x": [round(float(v), 4) for v in Xn[i]],
             "f": _fmt(pop.F[i]), "violation": _fmt(pop.V[i])} for r, i in enumerate(order)]


class AgentRunner:
    def __init__(self, backend: Backend, problem: Problem, prompt_overrides: Optional[Dict[str, str]] = None):
        self.b, self.p = backend, problem
        self.sys = {r: load_agent_prompt(a) for r, a in
                    {"explorer": "explorer", "exploiter": "exploiter", "critic": "critic", "single": "explorer"}.items()}
        # single-agent / LHO baseline: one prompt that asks for both kinds of offspring
        self.sys["single"] = ("You are a single optimisation agent. In ONE reply produce both exploratory "
                              "(diverse, far from the population) and exploitative (refining elites) candidates. "
                              "Return {\"exploratory\":[{\"x\":[...],\"rationale\":\"\"}],\"exploitative\":[...]} with n_requested candidates in total. "
                              "All x are normalised to [0,1]^D. Minimisation.")

    def _call(self, role: str, payload: Dict):
        user = "Input JSON:\n" + json.dumps(payload, separators=(",", ":")) + "\nReturn the JSON object only."
        rep = self.b.complete(self.sys[role], user, role)
        return extract_json(rep.text), rep

    def _base(self, pop: Population, gen: int, fes_left: int, stats: Dict, n: int) -> Dict:
        return {"problem": {"name": self.p.name, "dim": self.p.dim, "category": self.p.category,
                            "constrained": self.p.constrained, "bounds": "all variables normalised to [0,1]",
                            "objective": "minimise f (feasible solutions have violation=0)"},
                "generation": gen, "fes_left": fes_left, "stats": stats, "n_requested": n,
                "population": population_payload(self.p, pop)}

    def explorer(self, pop, gen, fes_left, stats, n):
        obj, rep = self._call("explorer", self._base(pop, gen, fes_left, stats, n))
        return parse_candidates(obj, "candidates", self.p.dim), rep

    def exploiter(self, pop, gen, fes_left, stats, n):
        obj, rep = self._call("exploiter", self._base(pop, gen, fes_left, stats, n))
        return parse_candidates(obj, "candidates", self.p.dim), rep

    def single(self, pop, gen, fes_left, stats, n):
        obj, rep = self._call("single", self._base(pop, gen, fes_left, stats, n))
        a = parse_candidates(obj, "exploratory", self.p.dim)
        b = parse_candidates(obj, "exploitative", self.p.dim)
        for c in a:
            c["source"] = "single_explore"
        for c in b:
            c["source"] = "single_exploit"
        return a + b, rep

    def critic(self, pop, gen, stats, cands: List[Dict]):
        payload = self._base(pop, gen, 0, stats, len(cands))
        payload["candidates"] = [{"id": i, "source": c["source"], "x": [round(float(v), 4) for v in c["x"]],
                                  "rationale": c.get("rationale", ""), "parent_ids": c.get("parent_ids", [])}
                                 for i, c in enumerate(cands)]
        obj, rep = self._call("critic", payload)
        return parse_decisions(obj, len(cands)), rep
