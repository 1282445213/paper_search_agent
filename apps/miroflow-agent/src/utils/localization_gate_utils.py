# Stub — localization gate is disabled in paper_search_agent.yaml.
# Kept for backward compatibility with the orchestrator's import chain.
# All functions return "skip" behavior.

from dataclasses import dataclass
from typing import Optional


@dataclass
class LocalizationGateDecision:
    should_run_gate: bool = False
    candidate_answer: str = ""
    entity_type: str = "unknown"
    question_language: str = "unknown"
    target_answer_language: str = "unknown"
    candidate_answer_language: str = "unknown"
    original_name_requested: bool = False
    localized_name_status: str = "not_applicable"


@dataclass
class LocalizationGateBudgetDecision:
    mode: str = "skip"
    remaining_seconds: float = 0.0
    reason: str = "Gate disabled in config"


def decide_localization_gate_mode_from_remaining(
    remaining_seconds: float,
    final_summary_reserve_seconds: float,
    full_min_remaining_seconds: float,
    degraded_min_remaining_seconds: float,
) -> LocalizationGateBudgetDecision:
    return LocalizationGateBudgetDecision(mode="skip", remaining_seconds=remaining_seconds)


def parse_localization_gate_decision(text: str) -> Optional[LocalizationGateDecision]:
    return LocalizationGateDecision(should_run_gate=False)


def should_run_localization_gate(decision: Optional[LocalizationGateDecision]) -> bool:
    return False
