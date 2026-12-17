# Prompt design for optimisation agents
Use when: editing `.gemini/agents/*.md` (the output format lives in each agent file; the engine only appends the JSON payload).
1. Role + mission + hard rules + output schema; no chatty text. 2. Normalised coordinates, 4 decimals, population sorted best-first with rank. 3. Show diversity/stagnation/FEs-left so the agent can adapt.
4. Different temperatures per role. 5. Forbid invented fitness. 6. Ask for a 25-word rationale only because the Critic needs it - longer rationales cost tokens and add hallucinations.
7. Develop prompts on seeds >= 9000 and on functions NOT in the test set claims; freeze prompts before the final run and record the prompt hash (`sha256` of agent files) in the report.
8. Sensitivity checks worth reporting: population rows 10 vs 20, rationale on/off, temperature +-0.3.
