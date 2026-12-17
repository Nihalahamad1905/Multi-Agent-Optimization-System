"""Real-world constrained engineering problems (subset of the CEC2020 RWCO suite,
Kumar et al., 2020). Each function returns (objective, total_violation) where
total_violation = sum(max(0, g_i)) + sum(|h_j|) (constraints written as g<=0).

`best_known` values were re-verified numerically with tests/test_engineering.py
(multi-start SLSQP + DE); the CEC2020 table value is kept in `cec2020_value`.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from ..problem import Problem


def _viol(g=None, h=None):
    v = 0.0
    if g is not None:
        v += float(np.sum(np.maximum(0.0, g)))
    if h is not None:
        v += float(np.sum(np.abs(h)))
    return v


# --------------------------------------------------------------------- spring
def spring(x):
    d, D, N = x
    f = (N + 2.0) * D * d * d
    g = np.array([
        1.0 - (D ** 3 * N) / (71785.0 * d ** 4),
        (4 * D * D - d * D) / (12566.0 * (D * d ** 3 - d ** 4)) + 1.0 / (5108.0 * d * d) - 1.0,
        1.0 - 140.45 * d / (D * D * N),
        (D + d) / 1.5 - 1.0,
    ])
    return f, _viol(g)


# ------------------------------------------------------------ pressure vessel
def pressure_vessel(x):
    Ts, Th, R, L = x
    f = (0.6224 * Ts * R * L + 1.7781 * Th * R * R + 3.1661 * Ts * Ts * L + 19.84 * Ts * Ts * R)
    g = np.array([
        -Ts + 0.0193 * R,
        -Th + 0.00954 * R,
        -math.pi * R * R * L - (4.0 / 3.0) * math.pi * R ** 3 + 1296000.0,
        L - 240.0,
    ])
    return f, _viol(g)


# ---------------------------------------------------------------- welded beam
def welded_beam(x):
    h, l, t, b = x
    P, Lb, E, G = 6000.0, 14.0, 30e6, 12e6
    tau_max, sig_max, del_max = 13600.0, 30000.0, 0.25
    f = 1.10471 * h * h * l + 0.04811 * t * b * (Lb + l)
    M = P * (Lb + l / 2.0)
    R = math.sqrt(l * l / 4.0 + ((h + t) / 2.0) ** 2)
    J = 2.0 * (math.sqrt(2.0) * h * l * (l * l / 12.0 + ((h + t) / 2.0) ** 2))
    t1 = P / (math.sqrt(2.0) * h * l)
    t2 = M * R / J
    tau = math.sqrt(t1 * t1 + 2 * t1 * t2 * l / (2 * R) + t2 * t2)
    sigma = 6 * P * Lb / (b * t * t)
    delta = 4 * P * Lb ** 3 / (E * t ** 3 * b)
    Pc = (4.013 * E * math.sqrt(t * t * b ** 6 / 36.0) / (Lb * Lb)) * (1 - t / (2 * Lb) * math.sqrt(E / (4 * G)))
    g = np.array([tau - tau_max, sigma - sig_max, h - b, 0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0,
                  0.125 - h, delta - del_max, P - Pc])
    return f, _viol(g)


# ----------------------------------------------------------------- 3-bar truss
def three_bar_truss(x):
    x1, x2 = x
    l, P, sig = 100.0, 2.0, 2.0
    s2 = math.sqrt(2.0)
    f = (2 * s2 * x1 + x2) * l
    den = s2 * x1 * x1 + 2 * x1 * x2
    g = np.array([
        (s2 * x1 + x2) / den * P - sig,
        x2 / den * P - sig,
        1.0 / (x1 + s2 * x2) * P - sig,
    ])
    return f, _viol(g)


# ---------------------------------------------------------------- speed reducer
def speed_reducer(x):
    x1, x2, x3, x4, x5, x6, x7 = x
    f = (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
         - 1.508 * x1 * (x6 ** 2 + x7 ** 2) + 7.4777 * (x6 ** 3 + x7 ** 3)
         + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))
    g = np.array([
        27.0 / (x1 * x2 ** 2 * x3) - 1.0,
        397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1.0,
        1.93 * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1.0,
        1.93 * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1.0,
        math.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * x6 ** 3) - 1.0,
        math.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * x7 ** 3) - 1.0,
        x2 * x3 / 40.0 - 1.0,
        5.0 * x2 / x1 - 1.0,
        x1 / (12.0 * x2) - 1.0,
        (1.5 * x6 + 1.9) / x4 - 1.0,
        (1.1 * x7 + 1.9) / x5 - 1.0,
    ])
    return f, _viol(g)


# -------------------------------------------------------------- Himmelblau (5D)
def himmelblau(x):
    x1, x2, x3, x4, x5 = x
    f = 5.3578547 * x3 ** 2 + 0.8356891 * x1 * x5 + 37.293239 * x1 - 40792.141
    G1 = 85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 0.0022053 * x3 * x5
    G2 = 80.51249 + 0.0071317 * x2 * x5 + 0.0029955 * x1 * x2 + 0.0021813 * x3 ** 2
    G3 = 9.300961 + 0.0047026 * x3 * x5 + 0.0012547 * x1 * x3 + 0.0019085 * x3 * x4
    g = np.array([G1 - 92.0, -G1, G2 - 110.0, 90.0 - G2, G3 - 25.0, 20.0 - G3])
    return f, _viol(g)


# ------------------------------------------------------------ process synthesis
def process_synthesis(x):
    x1, x2 = x
    f = 2.0 * x1 + x2
    g = np.array([1.25 - x1 * x1 - x2, x1 + x2 - 1.6])
    return f, _viol(g)


# --------------------------------------------- gas transmission compressor design
def gas_compressor(x):
    x1, x2, x3, x4 = x
    f = (8.61e5 * math.sqrt(x1) * x2 * x3 ** (-2.0 / 3.0) * (x2 * x2 - 1.0) ** (-0.5)
         + 3.69e4 * x3 + 7.72e8 * x2 ** 0.219 / x1 - 765.43e6 / x1)
    g = np.array([x4 / (x2 * x2) + 1.0 / (x2 * x2) - 1.0])
    return f, _viol(g)


def _mk(name, fn, lb, ub, best, cec_no, desc, cec_val=None):
    lb, ub = np.array(lb, float), np.array(ub, float)
    return Problem(name=name, suite="engineering", dim=len(lb), lb=lb, ub=ub, func=fn, f_opt=best,
                   category="constrained", constrained=True, description=desc,
                   meta={"cec2020_id": cec_no, "cec2020_value": cec_val})


ENGINEERING: Dict[str, Problem] = {}


def _register():
    items = [
        _mk("tension_spring", spring, [0.05, 0.25, 2.0], [2.0, 1.3, 15.0], 0.012665232788, 17,
            "Minimise spring weight; vars: wire d, coil D, active coils N. 4 ineq. constraints.", 1.2665232788e-2),
        _mk("pressure_vessel", pressure_vessel, [0.0625, 0.0625, 10.0, 10.0], [6.1875, 6.1875, 200.0, 200.0],
            5885.332773, 18, "Minimise vessel cost; vars: Ts, Th, R, L. 4 ineq. constraints.", 5.8853327736e3),
        _mk("welded_beam", welded_beam, [0.125, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0], 1.724852, 19,
            "Minimise welded beam cost; vars: h, l, t, b. 7 ineq. constraints.", 1.6702177263),
        _mk("three_bar_truss", three_bar_truss, [0.0, 0.0], [1.0, 1.0], 263.895843, 20,
            "Minimise truss volume; vars: cross sections A1, A2. 3 ineq. constraints.", 2.6389584338e2),
        _mk("speed_reducer", speed_reducer, [2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0], [3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5],
            2994.471066, 15, "Minimise gearbox weight; 7 vars, 11 ineq. constraints.", 2.9944244658e3),
        _mk("himmelblau", himmelblau, [78, 33, 27, 27, 27], [102, 45, 45, 45, 45], -30665.538672, 32,
            "Himmelblau's 5-variable nonlinear programme; 6 ineq. constraints.", -3.0665538672e4),
        _mk("process_synthesis", process_synthesis, [0.0, 0.0], [1.6, 1.0], 2.0, 8,
            "Process synthesis (relaxed binary); 2 vars, 2 ineq. constraints.", 2.0),
        _mk("gas_compressor", gas_compressor, [20.0, 1.0, 20.0, 0.1], [50.0, 10.0, 45.0, 60.0], 2964895.4173, 29,
            "Gas transmission compressor design; 4 vars, 1 ineq. constraint.", 2.9648954173e6),
    ]
    for p in items:
        ENGINEERING[p.name] = p


_register()
