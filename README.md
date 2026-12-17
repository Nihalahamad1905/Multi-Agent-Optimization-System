# EvoMAS-Gemini
Multi-agent LLM-EA hybrid (Explorer / Exploiter / Critic + a traditional DE operator) on **Gemini CLI**, tested on **CEC'17 (29 functions)**, **CEC'19 (10)** and **8 real constrained engineering problems**. Diagram with a logo for every agent, skill and knowledge file: `architecture.png`.

## Structure
```
GEMINI.md  README.md  requirements.txt
.gemini/
  settings.json
  agents/   explorer  exploiter  critic            (inner loop)
            problem-analyst  experiment-runner  results-analyst   (workflow)          6 files
  skills/   evo-engine  (engine + runner + cost estimate + tests)
            results-analysis  (statistics + plots)                                    2 skills
knowledge/  ea_basics | llm_as_search_operator  lho_and_hrm  hallucination_taxonomy  prompt_design_for_optimization |
            cec2017_functions  cec2019_functions  engineering_problems  evaluation_protocols |
            exploration_exploitation_balance | statistics_and_reporting                11 files
inputs/     problems/ (cec2017.yaml  cec2019.yaml  engineering.yaml  custom/)   configs/ (6)
outputs/    runs/<exp>/...   reports/<exp>/ (report.md + CSVs + figures)
```
CEC functions and engineering problems are **inputs** (`inputs/problems/`); the code that evaluates them lives in the `evo-engine` skill.

## Quick start
```
pip install -r requirements.txt
python -W ignore .gemini/skills/evo-engine/tests/test_all.py
python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/smoke_mock.yaml   # plumbing only (mock LLM)
python .gemini/skills/evo-engine/scripts/cli.py analyze outputs/runs/smoke_mock   # -> outputs/reports/smoke_mock/report.md + CSVs
# real run (Gemini CLI installed + GEMINI_API_KEY or login):
python .gemini/skills/evo-engine/scripts/estimate_cost.py inputs/configs/pilot_cec2017.yaml
python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/pilot_cec2017.yaml
# interactive: run `gemini` here, then:  @problem-analyst describe inputs/problems/cec2017.yaml
```
## Methods (same loop, same FE budget)
`ea`, `lho`, `single_agent`, `mas` (proposed); ablations `mas_no_critic mas_hrm_critic mas_llm_critic mas_no_explorer mas_no_exploiter mas_no_ea mas_fixed_alloc`.

## Status
Verified: benchmarks evaluate, engineering optima re-derived, exact FE accounting, pipeline + stats end-to-end with the mock LLM, Gemini back-end plumbing against a stub binary.
Not verified: real Gemini calls; agent-file frontmatter and tool names against your Gemini CLI version (check `/agents`, `/skills`); CEC'17 values against the official code (we use `opfunu`). The `lho` rule filter is a reconstruction, not the authors' code.
