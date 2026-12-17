"""Method registry: every compared algorithm is a MethodCfg (same loop, same budget)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict


@dataclass(frozen=True)
class MethodCfg:
    name: str
    use_ea: bool = True
    use_explorer: bool = False
    use_exploiter: bool = False
    single_call: bool = False          # LHO / single-agent: one LLM call yields both offspring kinds
    critic: str = "none"               # none | hrm | llm | hrm+llm
    controller: str = "fixed"          # fixed | rule (rule-based allocation inside the engine)


METHODS: Dict[str, MethodCfg] = {
    "ea":                MethodCfg("ea"),
    "lho":               MethodCfg("lho", single_call=True, critic="hrm"),
    "single_agent":      MethodCfg("single_agent", single_call=True, critic="none"),
    "mas":               MethodCfg("mas", use_explorer=True, use_exploiter=True, critic="hrm+llm", controller="rule"),
    # ---- ablations of the proposed method
    "mas_no_critic":     MethodCfg("mas_no_critic", use_explorer=True, use_exploiter=True, critic="none", controller="rule"),
    "mas_hrm_critic":    MethodCfg("mas_hrm_critic", use_explorer=True, use_exploiter=True, critic="hrm", controller="rule"),
    "mas_llm_critic":    MethodCfg("mas_llm_critic", use_explorer=True, use_exploiter=True, critic="llm", controller="rule"),
    "mas_no_explorer":   MethodCfg("mas_no_explorer", use_explorer=False, use_exploiter=True, critic="hrm+llm", controller="fixed"),
    "mas_no_exploiter":  MethodCfg("mas_no_exploiter", use_explorer=True, use_exploiter=False, critic="hrm+llm", controller="fixed"),
    "mas_no_ea":         MethodCfg("mas_no_ea", use_ea=False, use_explorer=True, use_exploiter=True, critic="hrm+llm", controller="rule"),
    "mas_fixed_alloc":   MethodCfg("mas_fixed_alloc", use_explorer=True, use_exploiter=True, critic="hrm+llm", controller="fixed"),
}
