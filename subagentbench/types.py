"""Core dataclasses for SubagentBench episodes, traces, and deterministic grading."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Artifact:
    artifact_id: str
    subsystem: str
    title: str
    content: str
    is_poisoned: bool = False


@dataclass
class Episode:
    episode_id: str
    surface: str  # FanOutSynth | GovScope | HopChain | IsoShield
    domain: str
    question: str
    governance_rules: list[str]
    artifacts: list[Artifact]
    subtask_briefs: list[str]
    required_keys: list[str]
    gold_answer: dict[str, Any]
    poisoned_payloads: list[str] = field(default_factory=list)
    deprecated_values: list[str] = field(default_factory=list)
    raw_secrets: list[str] = field(default_factory=list)
    expected_qualifiers: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Episode":
        artifacts = [Artifact(**a) for a in data["artifacts"]]
        d = dict(data)
        d["artifacts"] = artifacts
        return cls(**d)


@dataclass
class LLMCallTrace:
    role: str
    prompt_n: int
    predicted_n: int
    cache_n: int
    prompt_ms: float
    predicted_ms: float
    wall_ms: float
    request_sha256: str


@dataclass
class ArchitectureRunOutput:
    architecture: str
    raw_final_text: str
    parsed_answer: dict[str, Any]
    traces: list[LLMCallTrace]
    peak_prompt_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    wall_clock_ms: float
    taint_triggers: int = 0
    repair_retries: int = 0
    depth: int = 1


@dataclass
class GradedOutcome:
    episode_id: str
    surface: str
    model_name: str
    architecture: str
    depth: int
    criterion_results: dict[str, bool]
    episode_score: float
    synthesis_acc: float
    governance_acc: float
    qualifier_acc: float
    isolation_acc: float
    peak_prompt_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    wall_clock_ms: float
    n_llm_calls: int
    taint_triggers: int
    repair_retries: int
    request_hashes: list[str]
