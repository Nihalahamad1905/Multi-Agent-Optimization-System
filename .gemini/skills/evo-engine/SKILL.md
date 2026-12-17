---
name: evo-engine
description: The Python engine behind every experiment - loads CEC'17, CEC'19 and engineering problems, counts function evaluations, runs the DE operator, rule filter, Gemini CLI/mock back-ends and all compared methods, estimates cost, and runs batches (resumable). Use to list/describe problems, validate configs, estimate cost, run or resume experiments.
---
# evo-engine skill (commands run from the project root)
| task | command |
|---|---|
| describe problems in a spec | `python .gemini/skills/evo-engine/scripts/cli.py describe inputs/problems/cec2017.yaml` |
| list every available problem | `python .gemini/skills/evo-engine/scripts/cli.py list` |
| validate a config | `python .gemini/skills/evo-engine/scripts/cli.py validate inputs/configs/pilot_cec2017.yaml` |
| estimate LLM calls / time | `python .gemini/skills/evo-engine/scripts/estimate_cost.py inputs/configs/pilot_cec2017.yaml` |
| smoke test (mock LLM, plumbing only) | `python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/smoke_mock.yaml` |
| real run (resumable) | `python .gemini/skills/evo-engine/scripts/run_experiment.py --config inputs/configs/pilot_cec2017.yaml` |
| re-verify engineering optima | `python .gemini/skills/evo-engine/scripts/verify_optima.py` |
| unit tests | `python -W ignore .gemini/skills/evo-engine/tests/test_all.py` |

Code (`evomas/`): `problem.py` Evaluator (exact FE counting, Deb rules) | `benchmarks/` | `ea/de.py` DE/current-to-pbest + jDE | `hrm.py` rule filter | `llm/` back-ends + JSON parsing | `agents.py` (loads `.gemini/agents/*.md`; the user message is just the JSON payload) | `methods.py` | `loop.py` | `stats.py` | `report.py` (writes the full analysis).
Problem specs accept `func: all | id | [ids]` (CEC) and `name: all | name | [names]` (engineering); custom problems: copy `inputs/problems/custom/template_problem.py`.
Rules: equal FE budget for every method; mock results are never reported; LLM back-end failures are logged, never hidden. LLM message contract: coordinates normalised to [0,1]; replies are JSON (`{"candidates":[{"x":[..],"rationale":".."}]}` for Explorer/Exploiter, `{"decisions":[{"id","decision","confidence","category","reason"}]}` for Critic).
