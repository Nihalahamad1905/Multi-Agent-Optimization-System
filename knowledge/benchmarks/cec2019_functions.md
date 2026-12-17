# CEC 2019 '100-Digit Challenge' (CEC01-CEC10)
Use when: working with CEC'19 functions.
Source: Price et al., *Problem Definitions and Evaluation Criteria for the CEC 2019 Competition on Single Objective Numerical Optimization (100-Digit Challenge)*; code: `opfunu`.

- Official optimum 1.0 for all ten; 'score' in the competition = digits of accuracy. opfunu's CEC02 returns 5.0 at its x* - this project uses the code's own f*.
- CEC01-CEC03 have function-specific dimension and range; CEC04-CEC10 are 10-D shifted/rotated on [-100,100].

| id | name | D | range | f* (code) | notes |
|---|---|---|---|---|---|
| CEC01 | Storn’s Chebyshev Polynomial Fitting Problem | 9 | [-8192,8192] | 1.000 | ill-conditioned polynomial coefficient fitting; huge range -> LLM must work in normalised space |
| CEC02 | Inverse Hilbert Matrix Problem | 16 | [-16384,16384] | 5.000 | extremely ill-conditioned (Hilbert); published results commonly sit well above 1 (hard to reach the optimum numerically) |
| CEC03 | Lennard-Jones Minimum Energy Cluster Problem | 18 | [-4,4] | 13.712 | Lennard-Jones 6-atom cluster (18 vars), physical energy landscape with many minima |
| CEC04 | Shifted and Rotated Rastrigin’s Function | 10 | [-100,100] | 1.000 | Rastrigin |
| CEC05 | Shifted and Rotated Griewank’s Function | 10 | [-100,100] | 1.000 | Griewank |
| CEC06 | Shifted and Rotated Weierstrass Function | 10 | [-100,100] | 1.000 | Weierstrass (fractal ruggedness) |
| CEC07 | Shifted and Rotated Schwefel’s Function | 10 | [-100,100] | 1.000 | Modified Schwefel (deceptive) |
| CEC08 | Shifted and Rotated Expanded Schaffer’s F6 Function | 10 | [-100,100] | 1.000 | Expanded Schaffer F6 |
| CEC09 | Shifted and Rotated Happy Cat Function | 10 | [-100,100] | 1.000 | Happy Cat |
| CEC10 | Shifted and Rotated Ackley Function | 10 | [-100,100] | 1.000 | Ackley (needle-like funnel) |
