"""CEC'17 / CEC'19 wrappers around `opfunu` (official shift/rotation data included).

Numbering
---------
* CEC'17 official ids are F1, F3..F30 (F2 was withdrawn). `opfunu` renumbers them 1..29,
  so  official F_k  ->  opfunu F_(k-1)  for k >= 3.  We always expose the OFFICIAL id.
* CEC'19 ids are CEC01..CEC10 (opfunu F1..F10). All have optimum 1 in the technical
  report; the opfunu implementation returns 5.0 for CEC02 at its x_global, so we use
  the value the code returns (see knowledge/benchmarks/cec2019_functions.md).
"""
from __future__ import annotations

import re
import warnings

import numpy as np

from ..problem import Problem

warnings.filterwarnings("ignore")

CEC17_OFFICIAL_IDS = [1] + list(range(3, 31))


def _cat17(k: int) -> str:
    if k <= 3:
        return "unimodal"
    if k <= 10:
        return "simple_multimodal"
    if k <= 20:
        return "hybrid"
    return "composition"


def make_cec2017(func_id: int, dim: int = 10) -> Problem:
    from opfunu.cec_based import cec2017
    if func_id not in CEC17_OFFICIAL_IDS:
        raise ValueError(f"CEC2017 official ids are {CEC17_OFFICIAL_IDS}; F2 was withdrawn")
    idx = func_id if func_id == 1 else func_id - 1
    cls = getattr(cec2017, f"F{idx}2017")
    f = cls(ndim=dim)

    def fn(x, _f=f):
        return float(_f.evaluate(x)), 0.0

    return Problem(name=f"cec2017_F{func_id}_D{dim}", suite="cec2017", dim=dim,
                   lb=np.array(f.lb, float), ub=np.array(f.ub, float), func=fn,
                   f_opt=float(f.f_global), category=_cat17(func_id),
                   description=re.sub(r"^F\d+:\s*", "", str(f.name)), meta={"official_id": func_id, "opfunu_id": idx})


def make_cec2019(func_id: int) -> Problem:
    from opfunu.cec_based import cec2019
    if not 1 <= func_id <= 10:
        raise ValueError("CEC2019 ids are 1..10")
    f = getattr(cec2019, f"F{func_id}2019")()

    def fn(x, _f=f):
        return float(_f.evaluate(x)), 0.0

    cat = "fixed_dim_hard" if func_id <= 3 else "shifted_rotated_multimodal"
    return Problem(name=f"cec2019_F{func_id}", suite="cec2019", dim=int(f.ndim),
                   lb=np.array(f.lb, float), ub=np.array(f.ub, float), func=fn,
                   f_opt=float(f.f_global), category=cat, description=re.sub(r"^F\d+:\s*", "", str(f.name)),
                   meta={"official_id": f"CEC{func_id:02d}"})
