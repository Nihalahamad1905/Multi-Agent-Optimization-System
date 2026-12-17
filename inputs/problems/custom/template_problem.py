"""Template for YOUR OWN engineering problem. Copy, edit, and point a problem yaml at it:

    # inputs/problems/custom/my_beam.yaml
    suite: custom
    module: inputs/problems/custom/my_beam.py
    # any extra keys are passed to build_problem(spec)

Return value of func: (objective, total_violation) with constraints written g(x) <= 0 and h(x) = 0
and total_violation = sum(max(0,g)) + sum(|h|).
"""
import numpy as np
from evomas.problem import Problem


def build_problem(spec):
    lb = np.array([0.1, 0.1])
    ub = np.array([10.0, 10.0])

    def func(x):
        f = x[0] ** 2 + x[1] ** 2
        g = np.array([1.0 - x[0] * x[1]])          # x0*x1 >= 1
        return f, float(np.sum(np.maximum(0.0, g)))

    return Problem(name="custom_demo", suite="custom", dim=2, lb=lb, ub=ub, func=func, f_opt=2.0,
                   category="constrained", constrained=True, description="demo: min x^2+y^2 s.t. xy>=1")
