"""LLM back-ends. `GeminiCLIBackend` is the real one (headless Gemini CLI); `MockBackend` is an
offline stand-in that only exercises the plumbing - NEVER report its numbers as LLM results."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .parse import extract_json


@dataclass
class LLMReply:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency: float = 0.0
    error: str = ""


class Backend:
    name = "base"

    def __init__(self):
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.latency = 0.0
        self.errors = 0
        self.last_error = ""
        self.by_role: Dict[str, int] = {}

    def complete(self, system: str, user: str, role: str) -> LLMReply:
        t0 = time.time()
        try:
            r = self._complete(system, user, role)
        except Exception as e:  # network / CLI failure must never kill a run
            r = LLMReply("", error=repr(e))
        r.latency = time.time() - t0
        self.calls += 1
        self.by_role[role] = self.by_role.get(role, 0) + 1
        self.tokens_in += r.tokens_in
        self.tokens_out += r.tokens_out
        self.latency += r.latency
        self.errors += 1 if r.error else 0
        if r.error:
            self.last_error = r.error[:300]
        return r

    def _complete(self, system, user, role) -> LLMReply:
        raise NotImplementedError

    def stats(self) -> Dict:
        return {"backend": self.name, "calls": self.calls, "errors": self.errors,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "llm_seconds": round(self.latency, 2), "last_error": self.last_error, "calls_by_role": self.by_role}


class GeminiCLIBackend(Backend):
    """Runs `gemini -p ... --output-format json` in an EMPTY temp dir so that the project's
    GEMINI.md / subagents do not leak into the call - the agent's system prompt is injected
    explicitly from .gemini/agents/<role>.md (single source of truth)."""
    name = "gemini_cli"

    def __init__(self, model: str = "gemini-2.5-flash", binary: str = "gemini", timeout: int = 180,
                 retries: int = 2, extra_args: Optional[list] = None):
        super().__init__()
        self.model, self.binary, self.timeout, self.retries = model, binary, timeout, retries
        self.extra = extra_args or []
        self._cwd = tempfile.mkdtemp(prefix="evomas_gemini_")

    def _complete(self, system, user, role) -> LLMReply:
        prompt = f"{system}\n\n=== TASK ===\n{user}\n\nReturn ONE JSON object only. Do not call any tool."
        cmd = [self.binary, "-p", "Follow the instructions on stdin exactly. Output JSON only.",
               "--output-format", "json"] + (["-m", self.model] if self.model else []) + self.extra
        last = ""
        for attempt in range(self.retries + 1):
            try:
                cp = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout,
                                    cwd=self._cwd, env=os.environ.copy())
            except subprocess.TimeoutExpired:
                last = "timeout"
                continue
            if cp.returncode != 0:
                last = (cp.stderr or "")[-300:]
                time.sleep(2 * (attempt + 1))
                continue
            out = extract_json(cp.stdout) or {}
            text = out.get("response", cp.stdout)
            tin = tout = 0
            try:
                for m in out.get("stats", {}).get("models", {}).values():
                    tk = m.get("tokens", {})
                    tin += int(tk.get("prompt", 0))
                    tout += int(tk.get("candidates", 0))
            except Exception:
                pass
            return LLMReply(text, tin, tout)
        return LLMReply("", error=last or "failed")


class CommandBackend(Backend):
    """Generic: any shell command that reads the prompt on stdin and prints the reply (Groq/NVIDIA/etc.
    wrappers). Set cmd e.g. 'python my_llm_call.py'."""
    name = "command"

    def __init__(self, cmd: str, timeout: int = 180):
        super().__init__()
        self.cmd, self.timeout = shlex.split(cmd), timeout

    def _complete(self, system, user, role) -> LLMReply:
        cp = subprocess.run(self.cmd, input=f"{system}\n\n=== TASK ===\n{user}", capture_output=True,
                            text=True, timeout=self.timeout)
        return LLMReply(cp.stdout, error="" if cp.returncode == 0 else cp.stderr[-300:])


class MockBackend(Backend):
    """Deterministic fake 'LLM' (kNN-surrogate critic, perturbation proposers). PLUMBING TESTS ONLY."""
    name = "mock"

    def __init__(self, seed: int = 0):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _pop(payload):
        P = payload["population"]
        X = np.array([p["x"] for p in P], float)
        F = np.array([p["f"] for p in P], float)
        return X, F

    def _explore(self, payload, n):
        X, F = self._pop(payload)
        D = X.shape[1]
        cands = []
        for _ in range(n):
            pool = self.rng.random((30, D))
            dmin = np.min(np.linalg.norm(pool[:, None] - X[None], axis=-1), axis=1)
            cands.append({"x": [round(float(v), 4) for v in pool[int(np.argmax(dmin))]],
                          "rationale": "farthest-point sampling from current population", "parent_ids": []})
        return cands

    def _exploit(self, payload, n):
        X, F = self._pop(payload)
        order = np.argsort(F)
        D = X.shape[1]
        cands = []
        for k in range(n):
            i = order[k % min(3, len(order))]
            j = order[(k + 1) % min(3, len(order))]
            step = self.rng.normal(0, 0.03, D) + 0.3 * (X[order[0]] - X[i]) + 0.1 * (X[j] - X[i])
            x = np.clip(X[i] + step, 0, 1)
            cands.append({"x": [round(float(v), 4) for v in x], "rationale": "local refinement around elite",
                          "parent_ids": [int(i)]})
        return cands

    def _critic(self, payload):
        X, F = self._pop(payload)
        med = float(np.median(F))
        decs = []
        for c in payload["candidates"]:
            x = np.array(c["x"])
            d = np.linalg.norm(X - x, axis=1) + 1e-9
            w = 1.0 / d ** 2
            pred = float(np.sum(w * F) / np.sum(w))
            ok = pred <= med or c.get("source") == "explorer" and self.rng.random() < 0.5
            decs.append({"id": c["id"], "decision": "accept" if ok else "reject", "confidence": 0.6,
                         "category": "good_refinement" if ok else "predicted_poor",
                         "reason": f"kNN surrogate predicts {pred:.3g} vs median {med:.3g}"})
        return decs

    def _complete(self, system, user, role) -> LLMReply:
        payload, _ = json.JSONDecoder().raw_decode(user[user.index("{"):])
        if role == "explorer":
            out = {"candidates": self._explore(payload, payload["n_requested"])}
        elif role == "exploiter":
            out = {"candidates": self._exploit(payload, payload["n_requested"])}
        elif role == "critic":
            out = {"decisions": self._critic(payload)}
        elif role == "single":
            n = payload["n_requested"]
            out = {"exploratory": self._explore(payload, n // 2), "exploitative": self._exploit(payload, n - n // 2)}
        else:
            out = {}
        txt = "```json\n" + json.dumps(out) + "\n```"
        return LLMReply(txt, tokens_in=len(user) // 4, tokens_out=len(txt) // 4)


def make_backend(cfg: Dict, seed: int = 0) -> Backend:
    kind = cfg.get("backend", "mock")
    if kind == "mock":
        return MockBackend(seed)
    if kind == "gemini_cli":
        return GeminiCLIBackend(model=cfg.get("model", "gemini-2.5-flash"), timeout=cfg.get("timeout", 180),
                                retries=cfg.get("retries", 2))
    if kind == "command":
        return CommandBackend(cfg["cmd"], cfg.get("timeout", 180))
    raise ValueError(kind)
