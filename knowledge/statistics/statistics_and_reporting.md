# Statistics and reporting
Use when: choosing tests or producing tables/figures/text.

## Tests
Key facts: with n=3 vs 3 the smallest two-sided exact p is 0.1 -> significance at 0.05 is impossible (a normal approximation can still report p just under 0.05 - prefer the exact test).
Use >= 10 runs for exact p ~1e-5, 30 for robust conclusions. Use paired seeds when possible but rank-sum is the standard for CEC-style tables.

## Reporting standards
- Tables: median, mean, std of ERROR (f - f*), p vs baseline with +/=/- symbol, mean rank; bold best; units; n runs.
- Figures: log-y convergence of median with IQR, box+strip for final error, critic accept-rate and allocation over time, cost-vs-quality scatter (LLM calls vs error).
- Text: claims must match evidence strength ("preliminary" if < 20 runs); name model/version/date; give prompt hash; list deviations from CEC protocol; include negative results.
- Reproducibility: seeds, config snapshot (`outputs/runs/<exp>/config.snapshot.yaml`), git/commit or zip hash.
