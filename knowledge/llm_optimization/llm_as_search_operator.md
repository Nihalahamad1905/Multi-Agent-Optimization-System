# LLMs as search operators (and why add a Critic)
Use when: positioning the method.

- LLM as evolutionary optimiser (Liu et al., IEEE CEC 2024): the LLM receives parent solutions (+ fitness) in text and writes offspring, replacing mutation/crossover formulas.
- Strengths: pattern recognition across the population, natural-language priors, no operator hand-design. Weaknesses: hallucination, numerical imprecision, cost, latency, non-determinism.
- Fine-tuning is avoided here: prompt-only agents with different roles/temperatures (explorer 1.0, exploiter 0.4, critic 0.1).
- Practical rule: give the LLM *relative* information (rank, normalised coordinates, f) not absolute scale; ask for structured JSON; validate everything.

## Debate and self-refinement
Du et al. (2023): several LLM instances propose and critique each other -> better factuality/reasoning. Madaan et al. (NeurIPS 2023, Self-Refine): generate -> feedback -> refine loop with the same model.
Mapping: Explorer/Exploiter = proposers with different objectives; Critic = verifier with explicit per-candidate rationale; the EA fitness evaluation is the external ground truth that debate lacks.
Design implication: keep the Critic low-temperature, give it evidence (population f-values), forbid it from predicting f, and measure it against ground truth (audit mode).
