"""Resolve an inputs/problems/*.yaml spec (or dict) into a Problem."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import yaml

from ..problem import Problem
from .cec import make_cec2017, make_cec2019, CEC17_OFFICIAL_IDS
from .engineering import ENGINEERING


def load_problem(spec: Union[str, Path, Dict]) -> Problem:
    if isinstance(spec, (str, Path)):
        spec = yaml.safe_load(Path(spec).read_text())
    suite = spec["suite"].lower()
    if suite == "cec2017":
        return make_cec2017(int(spec["func"]), int(spec.get("dim", 10)))
    if suite == "cec2019":
        return make_cec2019(int(spec["func"]))
    if suite == "engineering":
        return ENGINEERING[spec["name"]]
    if suite == "custom":
        path = Path(spec["module"])
        mod_spec = importlib.util.spec_from_file_location("custom_problem", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod.build_problem(spec)
    raise ValueError(f"unknown suite {suite!r}")


def expand(entry, root=None) -> List[Dict]:
    """A config `problems` entry (yaml path or dict; `func`/`name` may be 'all', an id or a list) -> list of single specs."""
    root = Path(root) if root else Path.cwd()
    if isinstance(entry, (str, Path)):
        entry = yaml.safe_load((root / entry).read_text())
    if isinstance(entry, list):
        return [s for e in entry for s in expand(e, root)]
    suite = entry["suite"].lower()
    if suite == "cec2017":
        f = entry.get("func", "all"); ids = CEC17_OFFICIAL_IDS if f == "all" else (f if isinstance(f, list) else [f])
        return [{"suite": suite, "func": int(i), "dim": int(entry.get("dim", 10))} for i in ids]
    if suite == "cec2019":
        f = entry.get("func", "all"); ids = range(1, 11) if f == "all" else (f if isinstance(f, list) else [f])
        return [{"suite": suite, "func": int(i)} for i in ids]
    if suite == "engineering":
        n = entry.get("name", "all"); names = list(ENGINEERING) if n == "all" else (n if isinstance(n, list) else [n])
        return [{"suite": suite, "name": x} for x in names]
    return [entry]


def list_all() -> List[str]:
    out = [f"cec2017:F{k}" for k in CEC17_OFFICIAL_IDS]
    out += [f"cec2019:F{k}" for k in range(1, 11)]
    out += [f"engineering:{n}" for n in ENGINEERING]
    return out
