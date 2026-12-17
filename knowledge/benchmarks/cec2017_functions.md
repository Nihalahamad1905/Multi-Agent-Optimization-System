# CEC 2017 single-objective benchmark (29 functions)
Use when: choosing functions, interpreting a result, or setting Explorer/Exploiter expectations.
Source: Awad et al., *Problem Definitions and Evaluation Criteria for the CEC 2017 Competition on Single Objective Bound Constrained Real-Parameter Numerical Optimization* (names/types/N confirmed from a published summary table). Code: `opfunu` (shift/rotation data included).

- Search range [-100,100]^D, D in {10,30,50,100}; official MaxFEs = 10000*D; 51 runs; errors < 1e-8 -> 0.
- **F2 was withdrawn** (instability). Official ids used here: F1, F3..F30 (29 functions).
- **opfunu numbering** is 1..29; we expose official ids (official F_k = opfunu F_(k-1), k>=3). opfunu stores f* = 100*opfunu_id (so F3 -> 200, not 300): errors are computed against the code's own f*, which is what matters, but do not compare raw f with published tables.
- opfunu labels official F6 as 'Schaffer's F7'; the technical report names it Expanded Scaffer's F6. Before publishing final tables, cross-check a few functions against the official C/MATLAB code.

| id | class | official name | f* (code) | landscape notes |
|---|---|---|---|---|
| F1 | unimodal | Shifted and Rotated Bent Cigar | 100 | unimodal, ill-conditioned (cond 1e6), non-separable; pure exploitation test |
| F3 | unimodal | Shifted and Rotated Zakharov | 200 | unimodal, non-separable, no local optima; tests step-size control |
| F4 | simple_multimodal | Shifted and Rotated Rosenbrock | 300 | narrow curved valley, non-separable; unimodal-looking but deceptive for large D |
| F5 | simple_multimodal | Shifted and Rotated Rastrigin | 400 | ~10^D local optima, funnel; needs population diversity |
| F6 | simple_multimodal | Shifted and Rotated Expanded Scaffer's F6 | 500 | multimodal, rugged, repeated structure |
| F7 | simple_multimodal | Shifted and Rotated Lunacek Bi-Rastrigin | 600 | two funnels (bi-Rastrigin): deceptive double-funnel |
| F8 | simple_multimodal | Shifted and Rotated Non-Continuous Rastrigin | 700 | discontinuous plateaus (rounding), many local optima |
| F9 | simple_multimodal | Shifted and Rotated Levy | 800 | multimodal with steep sinusoidal ripples |
| F10 | simple_multimodal | Shifted and Rotated Schwefel | 900 | deceptive: global optimum far from second best, huge number of optima; Explorer test |
| F11 | hybrid | Hybrid Function 1 (N=3 sub-functions, variables split) | 1000 | variables partitioned among basic functions of different character; non-separable between groups |
| F12 | hybrid | Hybrid Function 2 (N=3 sub-functions, variables split) | 1100 | variables partitioned among basic functions of different character; non-separable between groups |
| F13 | hybrid | Hybrid Function 3 (N=3 sub-functions, variables split) | 1200 | variables partitioned among basic functions of different character; non-separable between groups |
| F14 | hybrid | Hybrid Function 4 (N=4 sub-functions, variables split) | 1300 | variables partitioned among basic functions of different character; non-separable between groups |
| F15 | hybrid | Hybrid Function 5 (N=4 sub-functions, variables split) | 1400 | variables partitioned among basic functions of different character; non-separable between groups |
| F16 | hybrid | Hybrid Function 6 (N=4 sub-functions, variables split) | 1500 | variables partitioned among basic functions of different character; non-separable between groups |
| F17 | hybrid | Hybrid Function 7 (N=5 sub-functions, variables split) | 1600 | variables partitioned among basic functions of different character; non-separable between groups |
| F18 | hybrid | Hybrid Function 8 (N=5 sub-functions, variables split) | 1700 | variables partitioned among basic functions of different character; non-separable between groups |
| F19 | hybrid | Hybrid Function 9 (N=5 sub-functions, variables split) | 1800 | variables partitioned among basic functions of different character; non-separable between groups |
| F20 | hybrid | Hybrid Function 10 (N=6 sub-functions, variables split) | 1900 | variables partitioned among basic functions of different character; non-separable between groups |
| F21 | composition | Composition Function 1 (N=3) | 2000 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F22 | composition | Composition Function 2 (N=3) | 2100 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F23 | composition | Composition Function 3 (N=4) | 2200 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F24 | composition | Composition Function 4 (N=4) | 2300 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F25 | composition | Composition Function 5 (N=5) | 2400 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F26 | composition | Composition Function 6 (N=5) | 2500 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F27 | composition | Composition Function 7 (N=6) | 2600 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F28 | composition | Composition Function 8 (N=6) | 2700 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F29 | composition | Composition Function 9 (N=3) | 2800 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |
| F30 | composition | Composition Function 10 (N=3) | 2900 | weighted sum of N shifted/rotated basic functions with different optima/basins; hardest class |

## Hybrid/composition components (per technical report - verify against the report before citing)
Hybrid F11-F13 N=3, F14-F16 N=4, F17-F19 N=5, F20 N=6; composition F21-F22 N=3, F23-F24 N=4, F25-F26 N=5, F27-F28 N=6, F29-F30 N=3 (F29/F30 compose hybrid functions).

## What to expect from agents (hypotheses to test)
- Unimodal (F1,F3): Exploiter + EA; Explorer proposals mostly wasted -> Critic should reject them late in the run.
- Multimodal (F4-F10): Explorer matters on F5-F10; Schwefel (F10) separates exploration quality.
- Hybrid/Composition (F11-F30): mixed structure; per-group scale differences make a single LLM step size wrong -> expect many `wrong_step_size` rejections.

## Suggested subsets
- Pilot (one per class): F1, F4, F5, F10, F12, F21.   - Main: all 29 at D=10.   - Stretch: D=30 on the pilot set.
