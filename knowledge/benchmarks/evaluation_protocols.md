# Evaluation protocols
Use when: setting budgets, runs and reporting format.
| protocol | D | MaxFEs | runs | report |
|---|---|---|---|---|
| Official CEC'17 | 10/30/50/100 | 10000*D | 51 | best/worst/median/mean/std error; ranking |
| Official CEC'19 | fixed per function | see technical report (not re-verified here) | see report | digits of accuracy (score 1-10) |
| Official CEC'20 RWCO | per problem | per-problem budget (see technical report) | see report | feasibility rate + best/mean/std |
| **This project - pilot** | 10 | 1500-2000 | 5-10 | median/IQR, exact Wilcoxon |
| **This project - main** | 10 | 5000 | 30 | all of the above + A12 + Friedman/Holm |
| **This project - cost-stretch** | 10 | 10000*D=100000 | 10 | only for `ea` and `mas` on chosen functions (LLM cost!) |
Rules: same FEs for every method; same seeds across methods (paired); init population counts as FEs; record error at checkpoints 0.1,0.2,...,1.0 x MaxFEs (`Evaluator.error_at`);
state clearly that the reduced budget is a deviation from the official protocol. For LLM methods also report #calls, tokens, wall-time.
