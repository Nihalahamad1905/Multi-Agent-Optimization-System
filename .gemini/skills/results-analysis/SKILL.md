---
name: results-analysis
description: Statistics and figures for finished experiments - Wilcoxon rank-sum (exact for small n), A12 effect size, Friedman + Holm, convergence curves with IQR bands, box plots, per-generation diversity/allocation traces. Use after runs complete or when asked for p-values, ranking, plots.
---
# results-analysis skill
1. Full analysis: `python .gemini/skills/evo-engine/scripts/cli.py analyze outputs/runs/<exp> [baseline=ea] [proposed=mas]` -> `outputs/reports/<exp>/` : `report.md` (every table + the formulas), `per_run.csv`, `summary.csv`, `tests_vs_<baseline>.csv`, `ranks.csv`, `checkpoints.csv`, `llm_cost.csv`, `critic_audit.csv`, `figures/`.
   - Per problem: two-sided Wilcoxon rank-sum vs baseline, alpha 0.05, **exact** when both groups <= 10 runs. `min_p` = smallest attainable p (3 vs 3 -> 0.1).
   - A12 effect size (>0.5 = lower error); report median/IQR as well as mean; Friedman across problems + Holm vs the proposed method.
2. Convergence: `python .gemini/skills/results-analysis/scripts/plot_convergence.py outputs/runs/<exp> --problem <problem_name>`
3. Box/strip of final errors: `python .gemini/skills/results-analysis/scripts/plot_boxplots.py outputs/runs/<exp>`
4. Behaviour trace of one run (diversity, Explorer/Exploiter allocation, acceptance): `python .gemini/skills/results-analysis/scripts/diversity_report.py outputs/runs/<exp>/<problem>/mas/run_<seed>.json`
Plot style: log-y error (f - f*), same colour per method everywhere, n runs in the title. Test formulas: `references/tests.md`.
