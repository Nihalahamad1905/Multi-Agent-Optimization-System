"""Robust JSON extraction + schema validation for LLM replies (skill: llm-io-protocol)."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

import numpy as np


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Return the first top-level JSON object found in `text` (handles ```json fences)."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(t[start:i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            break
                        break
        start = t.find("{", start + 1)
    return None


def parse_candidates(obj: Optional[Dict], key: str, dim: int) -> List[Dict]:
    """Validate candidate list -> [{x(np.ndarray in [0,1]), rationale, parent_ids, malformed_flags}]."""
    out: List[Dict] = []
    if not obj or key not in obj or not isinstance(obj[key], list):
        return out
    for c in obj[key]:
        try:
            x = c["x"] if isinstance(c, dict) else c
            arr = np.array([float(v) for v in x], dtype=float)
        except Exception:
            out.append({"x": None, "flag": "unparseable"})
            continue
        if arr.shape != (dim,):
            out.append({"x": None, "flag": f"wrong_dim_{arr.shape[0] if arr.ndim else 0}"})
            continue
        if not np.all(np.isfinite(arr)):
            out.append({"x": None, "flag": "non_finite"})
            continue
        n_out = int(np.sum((arr < 0) | (arr > 1)))
        out.append({"x": np.clip(arr, 0.0, 1.0), "n_out_of_bounds": n_out,
                    "rationale": str(c.get("rationale", ""))[:300] if isinstance(c, dict) else "",
                    "parent_ids": c.get("parent_ids", c.get("parent_id", [])) if isinstance(c, dict) else [],
                    "flag": ""})
    return out


def parse_decisions(obj: Optional[Dict], n: int) -> Dict[int, Dict]:
    dec: Dict[int, Dict] = {}
    if not obj or not isinstance(obj.get("decisions"), list):
        return dec
    for d in obj["decisions"]:
        try:
            i = int(d["id"])
            if 0 <= i < n:
                verdict = str(d.get("decision", "reject")).lower().strip()
                dec[i] = {"accept": verdict.startswith("acc"),
                          "confidence": float(d.get("confidence", 0.5)),
                          "category": str(d.get("category", ""))[:40],
                          "reason": str(d.get("reason", ""))[:300]}
        except Exception:
            continue
    return dec
