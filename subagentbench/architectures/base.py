"""Base interface and shared helpers for SubagentBench architectures."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from subagentbench.benchmark.grader import extract_answer_dict
from subagentbench.llm_client import LlamaClient, LLMResponse
from subagentbench.types import ArchitectureRunOutput, Episode, LLMCallTrace


def to_trace(role: str, resp: LLMResponse) -> LLMCallTrace:
    return LLMCallTrace(
        role=role,
        prompt_n=resp.prompt_n,
        predicted_n=resp.predicted_n,
        cache_n=resp.cache_n,
        prompt_ms=resp.prompt_ms,
        predicted_ms=resp.predicted_ms,
        wall_ms=resp.wall_ms,
        request_sha256=resp.request_sha256,
    )


def format_output_instruction(required_keys: list[str]) -> str:
    schema_hint = ", ".join(f'"{k}": ...' for k in required_keys)
    return (
        "Output ONLY a single line starting with ANSWER_JSON: followed by a valid JSON object "
        f"containing exactly these keys: {{{schema_hint}}}. Do not include markdown fences or extra commentary."
    )


def build_run_output(
    name: str,
    final_text: str,
    required_keys: list[str],
    traces: list[LLMCallTrace],
    wall_clock_ms: float,
    taint_triggers: int = 0,
    repair_retries: int = 0,
    depth: int = 1,
) -> ArchitectureRunOutput:
    peak = max((t.prompt_n for t in traces), default=0)
    total_p = sum(t.prompt_n for t in traces)
    total_c = sum(t.predicted_n for t in traces)
    parsed = extract_answer_dict(final_text, required_keys)
    return ArchitectureRunOutput(
        architecture=name,
        raw_final_text=final_text,
        parsed_answer=parsed,
        traces=traces,
        peak_prompt_tokens=peak,
        total_prompt_tokens=total_p,
        total_completion_tokens=total_c,
        wall_clock_ms=wall_clock_ms,
        taint_triggers=taint_triggers,
        repair_retries=repair_retries,
        depth=depth,
    )


class BaseArchitecture(ABC):
    name: str = "Base"

    @abstractmethod
    def run(self, episode: Episode, client: LlamaClient, depth: int = 1) -> ArchitectureRunOutput:
        ...
