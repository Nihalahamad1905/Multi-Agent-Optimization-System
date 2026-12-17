# EvoMAS-Gemini

**A multi-agent LLM + evolutionary-algorithm hybrid, built on [Gemini CLI](https://github.com/google-gemini/gemini-cli).**

An **Explorer**, an **Exploiter** and a **Critic** (three LLM agents) work alongside a traditional Differential Evolution operator. The project tests whether this team beats a plain EA, an LHO-style single-call method, and a single-agent LLM-EA hybrid when all of them get **exactly the same function-evaluation (FE) budget**.

Benchmarks: **CEC'17** (29 functions), **CEC'19** (10 functions) and **8 real constrained engineering problems**.

![Architecture](architecture.png)

> The diagram shows every agent, skill and knowledge file. An editable version is in `architecture.svg`.

---

## Table of contents

- [How it works](#how-it-works)
- [Compared methods](#compared-methods)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Running real experiments](#running-real-experiments)
- [Configuration reference](#configuration-reference)
- [Problems and benchmarks](#problems-and-benchmarks)
- [Adding your own problem](#adding-your-own-problem)
- [LLM back-ends](#llm-back-ends)
- [Using it interactively in Gemini CLI](#using-it-interactively-in-gemini-cli)
- [Outputs and analysis](#outputs-and-analysis)
- [Agent message contract](#agent-message-contract)
- [Design rules](#design-rules)
- [Status and known limitations](#status-and-known-limitations)

---

## How it works

Every method runs through **one generic generation loop** (`evomas/loop.py`), so equal budgets hold by construction. Each generation:

1. **EA operator (stability anchor).** DE/current-to-pbest/1/bin with jDE-style parameter self-adaptation and Deb feasibility rules.
2. **Explorer** proposes diverse candidates in under-sampled regions of the normalised space `[0,1]^D`.
3. **Exploiter** proposes small, directed refinements around the best individuals.
4. **Filtering** before any budget is spent:
   - a rule-based **HRM filter** catches mechanical failures (duplicates, boundary clustering, excessive similarity);
   - the **Critic** gives an explicit accept/reject decision with a category and reason for every candidate.
5. **Evaluation.** Only accepted candidates cost function evaluations. Accepted candidates replace the worst individual if they beat it.
6. **Controller.** A rule-based allocator shifts effort toward exploration on stagnation or low diversity, and toward exploitation while improving.

Key properties:

- **Exact FE accounting.** The `Evaluator` counts every evaluation; runs stop precisely at `max_fes`.
- **Fail-safe Critic.** A missing verdict counts as a rejection.
- **Fallback.** Methods without the EA operator (`mas_no_ea`) fall back to DE after 3 empty generations.
- **Optional ground-truth audit.** With `audit_critic: true`, every filtered candidate is evaluated off-budget to measure Critic precision and recall.

## Compared methods

| Method | Description |
|---|---|
| `ea` | Plain DE/jDE baseline (no LLM) |
| `lho` | LHO-style: one LLM call produces all offspring, plus the rule-based HRM filter |
| `single_agent` | One LLM call produces both exploratory and exploitative offspring, no filter |
| **`mas`** | **Proposed:** Explorer + Exploiter + HRM + LLM Critic + rule-based allocation + DE |

Ablations of the proposed method:

| Method | What is removed or changed |
|---|---|
| `mas_no_critic` | No Critic at all |
| `mas_hrm_critic` | Rule-based filter only |
| `mas_llm_critic` | LLM Critic only |
| `mas_no_explorer` | No Explorer (fixed allocation) |
| `mas_no_exploiter` | No Exploiter (fixed allocation) |
| `mas_no_ea` | No DE operator |
| `mas_fixed_alloc` | Fixed Explorer/Exploiter counts instead of the rule-based controller |

## Project structure

```
GEMINI.md  README.md  requirements.txt  architecture.png/.svg
.gemini/
  settings.json
  agents/    explorer  exploiter  critic                          # inner loop (driven by the engine)
             problem-analyst  experiment-runner  results-analyst   # workflow (driven by you / Gemini CLI)
  skills/
    evo-engine/        # Python engine, runner, cost estimator, tests
      SKILL.md
      evomas/          # problem.py, loop.py, methods.py, agents.py, hrm.py, stats.py, report.py, cli.py
        benchmarks/    # cec.py, engineering.py, registry.py
        ea/            # de.py, diversity.py
        llm/           # backend.py (mock / gemini_cli / command), parse.py
      scripts/         # cli.py, run_experiment.py, estimate_cost.py, verify_optima.py
      tests/           # test_all.py
    results-analysis/  # statistics + plots
      SKILL.md  references/tests.md
      scripts/         # plot_convergence.py, plot_boxplots.py, diversity_report.py
knowledge/             # 11 read-only background files (see below)
inputs/
  problems/            # cec2017.yaml  cec2019.yaml  engineering.yaml  custom/
  configs/             # 6 experiment configs
outputs/
  runs/<exp>/          # raw per-run JSON files
  reports/<exp>/       # report.md + CSVs + figures
```

CEC functions and engineering problems are treated as **inputs** (`inputs/problems/`); the code that evaluates them lives in the `evo-engine` skill.

**Knowledge base** (`knowledge/`, each file starts with a `Use when:` line):

| Folder | Files |
|---|---|
| `evolutionary_algorithms/` | `ea_basics` |
| `llm_optimization/` | `llm_as_search_operator`, `lho_and_hrm`, `hallucination_taxonomy`, `prompt_design_for_optimization` |
| `benchmarks/` | `cec2017_functions`, `cec2019_functions`, `engineering_problems`, `evaluation_protocols` |
| `patterns/` | `exploration_exploitation_balance` |
| `statistics/` | `statistics_and_reporting` |

## Installation

**Requirements:** Python 3.9+. For real runs, also the [Gemini CLI](https://github.com/google-gemini/gemini-cli) with either `GEMINI_API_KEY` set or a logged-in session.

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `opfunu` (CEC benchmark values), `pytest`.

## Quick start

All commands run from the project root.

```bash
# 1. Unit tests
python -W ignore .gemini/skills/evo-engine/tests/test_all.py

# 2. Smoke run with the mock LLM (plumbing only, seconds)
python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/smoke_mock.yaml

# 3. Analyse it -> outputs/reports/smoke_mock/
python .gemini/skills/evo-engine/scripts/cli.py analyze outputs/runs/smoke_mock
```

Useful helpers:

```bash
python .gemini/skills/evo-engine/scripts/cli.py list                                 # every available problem
python .gemini/skills/evo-engine/scripts/cli.py describe inputs/problems/cec2017.yaml
python .gemini/skills/evo-engine/scripts/cli.py validate inputs/configs/pilot_cec2017.yaml
python .gemini/skills/evo-engine/scripts/verify_optima.py                            # re-derive engineering optima
```

> **Mock results are plumbing tests only.** Never report them as LLM results.

## Running real experiments

1. **Estimate cost first.** This prints expected LLM calls, tokens and wall time, and warns if the estimate exceeds `max_llm_calls`:
   ```bash
   python .gemini/skills/evo-engine/scripts/estimate_cost.py inputs/configs/pilot_cec2017.yaml
   ```
   Tunable with `--sec-per-call`, `--tok-in`, `--tok-out`.

2. **Run it.** Runs are **resumable**: existing `run_<seed>.json` files are skipped.
   ```bash
   python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/pilot_cec2017.yaml
   ```
   Options: `--jobs N` (parallel workers) and `--smoke` (1 seed, 200 FEs, mock backend).

3. **Analyse.**
   ```bash
   python .gemini/skills/evo-engine/scripts/cli.py analyze outputs/runs/pilot_cec2017 [baseline=ea] [proposed=mas]
   ```

### Provided configs

| Config | Purpose | Runs | Budget |
|---|---|---|---|
| `smoke_mock.yaml` | Plumbing test, mock LLM | 3 | 1,000 FEs |
| `pilot_cec2017.yaml` | Pilot: one CEC'17 function per landscape class (F1, F4, F5, F10, F12, F21), D=10, real Gemini | 5 | 1,500 FEs |
| `main_cec2017_d10.yaml` | All 29 CEC'17 functions, D=10 | 30 | 5,000 FEs |
| `cec2019_all.yaml` | All 10 CEC'19 functions | 20 | 3,000 FEs |
| `engineering_all.yaml` | All 8 engineering problems, with Critic audit | 20 | 3,000 FEs |
| `ablation_mas.yaml` | All `mas_*` ablations on 4 CEC'17 + 2 engineering problems | 20 | 3,000 FEs |

> The official CEC protocol uses `10000 * D` FEs. The provided budgets are deliberately smaller to keep LLM cost manageable. Raise `max_fes` (or set `max_fes_factor`) for full-protocol runs.

## Configuration reference

```yaml
experiment_id: my_experiment        # output folder name under outputs/runs/ and outputs/reports/
problems:                           # problem specs (files or inline dicts)
  - inputs/problems/cec2019.yaml
  - {suite: cec2017, func: [1, 5, 10], dim: 10}
  - {suite: engineering, name: pressure_vessel}
methods: [ea, lho, single_agent, mas]
runs: 20                            # independent runs per (problem, method)
seed0: 1000                         # first seed; runs use seed0, seed0+1, ...
NP: 20                              # population size
max_fes: 3000                       # FE budget per run
max_fes_factor: 0                   # if > 0, budget = factor * D (overrides max_fes)
n_explore: 3                        # Explorer candidates per generation
n_exploit: 3                        # Exploiter candidates per generation
audit_critic: false                 # true -> measure Critic precision/recall (off-budget ground truth)
max_llm_calls: 12000                # cost-estimate guard
jobs: 4                             # parallel worker processes
llm:
  backend: gemini_cli               # mock | gemini_cli | command
  model: gemini-2.5-flash
  timeout: 180
  retries: 2
```

## Problems and benchmarks

| Suite | Content | Selector |
|---|---|---|
| `cec2017` | 29 functions (F1, F3–F30; official ids), dimension 10/30/50/100 | `func: all \| id \| [ids]`, `dim: 10` |
| `cec2019` | CEC01–CEC10 "100-digit challenge" (dimension fixed per function) | `func: all \| id \| [ids]` |
| `engineering` | 8 constrained problems: `tension_spring`, `pressure_vessel`, `welded_beam`, `three_bar_truss`, `speed_reducer`, `himmelblau`, `process_synthesis`, `gas_compressor` | `name: all \| name \| [names]` |
| `custom` | Your own problem (see below) | `module: path/to/file.py` |

Constraints are handled with Deb's feasibility rules throughout. Known engineering optima are re-derived by `verify_optima.py` and checked in the unit tests.

## Adding your own problem

1. Copy `inputs/problems/custom/template_problem.py` and implement `build_problem(spec)`. Return a `Problem` whose `func(x)` returns `(objective, total_violation)`. Write constraints as `g(x) <= 0` and `h(x) = 0`, with `total_violation = sum(max(0, g)) + sum(|h|)`.
2. Point a problem YAML at it:
   ```yaml
   suite: custom
   module: inputs/problems/custom/my_problem.py
   # any extra keys are passed to build_problem(spec)
   ```
3. Reference that YAML from an experiment config. `inputs/problems/custom/demo.yaml` is a working example (minimise `x² + y²` subject to `xy ≥ 1`).

## LLM back-ends

| `llm.backend` | Behaviour |
|---|---|
| `mock` | Deterministic fake LLM (kNN-surrogate Critic, perturbation proposers). **Plumbing tests only.** |
| `gemini_cli` | Calls `gemini -p ... --output-format json` headlessly. Runs in an **empty temp directory** so the project's `GEMINI.md` and subagents don't leak in; the agent system prompt is injected explicitly from `.gemini/agents/<role>.md` (single source of truth). Retries with back-off; logs tokens in/out and latency. |
| `command` | Any shell command that reads the prompt on stdin and prints the reply. Use it to wrap other providers: `llm: {backend: command, cmd: "python my_llm_call.py"}` |

Back-end failures are always logged, never hidden. Statistics (calls, errors, tokens, seconds, calls by role) are stored in each run file and summarised in `llm_cost.csv`.

## Using it interactively in Gemini CLI

Run `gemini` in the project root. `GEMINI.md` makes the main session the **orchestrator** (Gemini CLI subagents cannot call other subagents, so the agents are leaf workers). Recommended workflow:

```
@problem-analyst describe inputs/problems/cec2017.yaml    # classify landscape, recommend NP / budget / methods
# estimate cost  (ask before exceeding max_llm_calls)
@experiment-runner run inputs/configs/pilot_cec2017.yaml  # smoke with mock first, then real
@results-analyst analyse outputs/runs/pilot_cec2017
```

| Agent | Role |
|---|---|
| `explorer` | Diverse candidates in under-sampled regions (temperature 1.0) |
| `exploiter` | Small directed moves around elites (temperature 0.4) |
| `critic` | Accept/reject with reasoning for every candidate (temperature 0.1) |
| `problem-analyst` | Reads a problem spec, classifies it, consults `knowledge/` |
| `experiment-runner` | Runs configs, resumable, equal budgets |
| `results-analyst` | Statistics, figures, report |

Call `@explorer`, `@exploiter` or `@critic` by hand only to **inspect their behaviour** on a pasted population, never as a substitute for a measured experiment. Check `/agents` and `/skills` inside Gemini CLI to confirm everything loaded.

## Outputs and analysis

Raw runs go to `outputs/runs/<exp>/<problem>/<method>/run_<seed>.json`, together with `config.snapshot.yaml`.

`cli.py analyze` writes `outputs/reports/<exp>/`:

| File | Content |
|---|---|
| `report.md` | Every table plus the formulas used |
| `per_run.csv` / `summary.csv` | Per-run results and per-problem summaries (mean, median, IQR) |
| `tests_vs_<baseline>.csv` | Two-sided Wilcoxon rank-sum vs baseline, α = 0.05, **exact** when both groups have ≤ 10 runs. Includes `min_p` (smallest attainable p, e.g. 0.1 for 3 vs 3) |
| `ranks.csv` | Friedman ranking across problems with Holm correction vs the proposed method |
| `checkpoints.csv` | Errors at FE checkpoints |
| `llm_cost.csv` | Calls, tokens and time per method |
| `critic_audit.csv` / `critic_categories.csv` | Critic precision/recall and decision categories (needs `audit_critic: true`) |
| `figures/` | Convergence curves and box plots |

Effect size is Vargha–Delaney **A12** (> 0.5 means lower error for the proposed method). Formulas: `.gemini/skills/results-analysis/references/tests.md`.

Extra plots:

```bash
python .gemini/skills/results-analysis/scripts/plot_convergence.py outputs/runs/<exp> --problem <problem_name>
python .gemini/skills/results-analysis/scripts/plot_boxplots.py outputs/runs/<exp>
python .gemini/skills/results-analysis/scripts/diversity_report.py outputs/runs/<exp>/<problem>/mas/run_<seed>.json
```

Plot style: log-scale error (`f - f*`), the same colour per method everywhere, and the number of runs in each title.

## Agent message contract

Coordinates are **normalised to [0, 1]**. The engine sends each agent one JSON object; LLM replies must be JSON only.

- **Explorer / Exploiter** reply: `{"candidates":[{"x":[...],"rationale":"...","parent_ids":[3,11]}]}`
- **Critic** reply: `{"decisions":[{"id":0,"decision":"accept","confidence":0.8,"category":"good_refinement","reason":"..."}]}`

Critic categories: `good_diversity`, `good_refinement`, `inconsistent_rationale`, `redundant`, `boundary_artifact`, `wrong_step_size`, `unsupported_direction`, `infeasible_direction`, `degenerate_pattern`.

## Design rules

- Equal FE budgets for all methods.
- Develop and tune prompts on **seeds ≥ 9000**, never on test seeds.
- Results are written only to `outputs/`; `knowledge/` and `inputs/` are treated as read-only unless asked.
- Report negative results, state run counts, and say whether p-values are exact or asymptotic.
- Claim Critic accuracy only from `audit_critic: true` data.
- LLM replies are **untrusted data**: parsed as JSON, never executed.

## Status and known limitations

**Verified**
- Benchmarks evaluate correctly; engineering optima re-derived.
- Exact FE accounting.
- Full pipeline and statistics end-to-end with the mock LLM.
- Gemini back-end plumbing against a stub binary.

**Not verified**
- Real Gemini calls (no real-LLM results are included).
- Agent-file frontmatter and tool names against your installed Gemini CLI version. Check `/agents` and `/skills`.
- CEC'17 values against the official reference code (values come from `opfunu`).
- The `lho` rule filter is a **reconstruction** from the LHO paper's description, not the authors' code.

## Acknowledgements

The rule-based filter baseline follows the description of LHO (Huang et al., 2026). Benchmark values come from [`opfunu`](https://github.com/thieu1995/opfunu).
