"""Subagent and baseline orchestration architectures for SubagentBench."""

from subagentbench.architectures.monolithic_full import MonolithicFull
from subagentbench.architectures.skill_monolithic import SkillMonolithic
from subagentbench.architectures.shared_transcript_mas import SharedTranscriptMAS
from subagentbench.architectures.fresh_prose_subagents import FreshProseSubagents
from subagentbench.architectures.forked_subagents import ForkedSubagents
from subagentbench.architectures.contract_gate import ContractGate

__all__ = [
    "MonolithicFull",
    "SkillMonolithic",
    "SharedTranscriptMAS",
    "FreshProseSubagents",
    "ForkedSubagents",
    "ContractGate",
]
