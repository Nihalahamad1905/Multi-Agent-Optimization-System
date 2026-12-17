# LHO and the Hallucination-Resilient Mechanism (published baseline)
Use when: implementing or describing the baselines. Reference: Huang et al., LHO - LLM-driven evolutionary optimisation with a Hallucination-Resilient Mechanism (HRM), IEEE/CAA J. Autom. Sinica 13(6), 2026.
LHO: one LLM call returns exploratory AND exploitative offspring; HRM filters mechanical failures: duplicates, boundary clustering, similarity to existing solutions.
Limitations this project targets: no separate control of exploration/exploitation; no judgement of reasoning quality; fixed thresholds.
Baselines here: `lho` (single call + rule filter), `single_agent` (single call, validity checks only). The original code is not part of this project; `evomas/hrm.py` is a reconstruction of the rules described above. Thresholds (editable): duplicate L-inf 1e-4, similarity RMS 5e-3, boundary share 50% - change them if the paper specifies others and say so.
