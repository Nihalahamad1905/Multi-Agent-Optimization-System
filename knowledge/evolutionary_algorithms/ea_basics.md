# EA basics
Use when: explaining the EA loop, the DE operator or why landscape matters.

## Fundamentals
Population-based stochastic search: initialise NP individuals; repeat {variation (mutation/crossover), evaluation, selection} until the FE budget ends.
- Exploration: wide sampling (diversity); exploitation: refinement near good solutions. Performance depends on their balance over time.
- Budget: count function evaluations (FEs), not generations - generations differ in cost across methods.
- Elitism/greedy selection guarantee monotone best-so-far. The EA operator inside every generation of the hybrid inherits this guarantee: LLM offspring are extra candidates only.
- Error measure for benchmarks: f(x_best) - f*. Values < 1e-8 are treated as 0 in CEC protocols.

## DE variants
- DE/rand/1/bin: v = x_r1 + F (x_r2 - x_r3). Robust, slow convergence.
- DE/best/1: fast, premature convergence on multimodal landscapes.
- DE/current-to-pbest/1 (JADE): v = x_i + F (x_pbest - x_i) + F (x_r1 - x_r2); p ~ 5-20%. Balanced; **used here**.
- jDE: per-individual F, CR resampled with prob. tau=0.1; simple self-adaptation (used here).
- SHADE/L-SHADE/LSHADE-cnEpSin: success-history memory + linear population-size reduction; CEC winners. Candidate upgrade if the baseline must be state of the art.
Recommended parameter ranges: F in [0.4, 0.9], CR in [0.1, 0.9] (low CR for separable, high for rotated). NP 20 here (small because LLM calls scale with generations).

## Landscapes (No-Free-Lunch)
Wolpert & Macready (1997): averaged over all problems no algorithm beats another -> operators must be matched to the landscape.
Landscape traits that matter: modality, separability, conditioning (Bent Cigar ~1e6), deceptiveness (Schwefel's far-from-origin optimum),
funnel structure (Rastrigin/Griewank), noise/ruggedness (Weierstrass, Katsuura), plateaus/composition basins.
Expectation (hypotheses to TEST, not facts): Exploiter+EA dominate unimodal; Explorer matters on deceptive/composition; Critic helps most when LLM proposals are noisy.
Criticism of metaphor-based metaheuristics (Soerensen 2015): compare on equal budgets with strong baselines and report negative results.
