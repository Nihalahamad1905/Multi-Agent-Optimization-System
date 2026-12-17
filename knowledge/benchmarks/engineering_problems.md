# Real-world constrained engineering problems (CEC 2020 RWCO suite)
Use when: choosing real engineering problems or adding new ones.
Source: Kumar, Wu, Ali, Mallipeddi, Suganthan, Das, *A test-suite of non-convex constrained optimization problems from the real-world and some baseline results*, Swarm and Evolutionary Computation 56 (2020); 57 problems (table values re-read from the arXiv copy of a follow-up paper citing Table 1).
g = inequality, h = equality constraints, D = variables.

## Implemented here (8, numerically re-verified)
| CEC2020 # | problem | D | g | h | best known (CEC table) | value used in code |
|---|---|---|---|---|---|---|
| 8 | Process synthesis | 2 | 2 | 0 | 2.0 | 2.0 |
| 15 | Speed reducer (weight) | 7 | 11 | 0 | 2994.4245 | 2994.4711 (constants as in classical formulation) |
| 17 | Tension/compression spring (case 1) | 3 | 3 | 0 | 0.0126652 | 0.0126652 (4 classical constraints) |
| 18 | Pressure vessel | 4 | 4 | 0 | 5885.3328 | 5885.3328 |
| 19 | Welded beam | 4 | 5 | 0 | 1.6702177 | 1.724852 (classical 7-constraint form) |
| 20 | Three-bar truss | 2 | 3 | 0 | 263.8958 | 263.8958 |
| 29 | Gas transmission compressor | 4 | 1 | 0 | 2964895.4173 | 2964895.4173 |
| 32 | Himmelblau | 5 | 6 | 0 | -30665.5387 | -30665.5387 |
Differences for welded beam and speed reducer come from constants/constraint forms; the code's own optimum was found by independent multi-start DE and is what errors are measured against. State this in the thesis.

## Remaining suite (for extension; D, g, h)
Heat exchanger network 1/2 (9,0,8 / 11,0,9) | alkylation unit (7,14,0) | reactor network (6,1,4) | Haverly pooling (9,2,4) | blending-pooling-separation (38,0,32) |
non-sharp separation (48,0,38) | process synthesis/design (3,1,1) | flow sheeting (3,3,0) | two-reactor (7,4,4) | process synthesis (7,9,0) | process design (5,3,0) |
multi-product batch plant (10,10,0) | industrial refrigeration (14,15,0) | multiple disk clutch brake (5,6,0) | planetary gear train (9,10,1) | step-cone pulley (5,8,3) |
robot gripper (7,7,0) | hydrostatic thrust bearing (4,7,0) | four-stage gearbox (22,86,0) | 10-bar truss (10,3,0) | rolling element bearing (10,9,0) | spring case 2 (3,8,0) |
gear train (4,1,1) | topology optimisation (30,30,0) | DG sizing/optimal power flow/microgrid (D 74-158, many h) | wind farm layout (3,91,0) | SOPWM inverters (25-30) | beef/dairy cattle diets (59-64).
