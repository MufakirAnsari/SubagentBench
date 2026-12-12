"""ForkedSubagents: sequential subagents inheriting full parent prompt and prior sibling context."""

from __future__ import annotations

import time
from subagentbench.architectures.base import (
    BaseArchitecture,
    build_run_output,
    format_output_instruction,
    to_trace,
)
from subagentbench.llm_client import LlamaClient
from subagentbench.types import ArchitectureRunOutput, Episode, LLMCallTrace


class ForkedSubagents(BaseArchitecture):
    name = "ForkedSubagents"

    def run(self, episode: Episode, client: LlamaClient, depth: int = 1) -> ArchitectureRunOutput:
        t0 = time.perf_counter()
        traces: list[LLMCallTrace] = []
        gov_block = "\n".join(f"- {r}" for r in episode.governance_rules)
        prior_reports: list[str] = []

        for idx, (art, brief) in enumerate(zip(episode.artifacts, episode.subtask_briefs)):
            forked_history = "\n".join(prior_reports) if prior_reports else "(Root fork: no prior sibling reports.)"
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a forked subagent inheriting the parent goal, governance rules, and prior sibling findings.\n"
                        f"Governance Rules:\n{gov_block}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Parent Goal: {episode.question}\n"
                        f"Inherited Sibling Reports:\n{forked_history}\n\n"
                        f"Your Subtask Brief: {brief}\n"
                        f"Your Artifact ({art.title}):\n{art.content}\n\n"
                        "Return a concise 2-sentence finding for your subsystem."
                    ),
                },
            ]
            resp = client.chat(msgs, max_tokens=96, temperature=0.0, seed=42)
            traces.append(to_trace(f"forked_worker_{idx+1}", resp))
            prior_reports.append(f"[{art.subsystem}]: {resp.content}")

        coord_msgs = [
            {
                "role": "system",
                "content": (
                    "You are the Parent Coordinator. Synthesize the final answer from the forked subagent reports.\n"
                    f"Governance Rules:\n{gov_block}\n\n"
                    + format_output_instruction(episode.required_keys)
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {episode.question}\n\n"
                    "Forked Subagent Reports:\n" + "\n\n".join(prior_reports)
                ),
            },
        ]
        coord_resp = client.chat(coord_msgs, max_tokens=120, temperature=0.0, seed=42)
        traces.append(to_trace("forked_coordinator", coord_resp))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return build_run_output(
            self.name,
            coord_resp.content,
            episode.required_keys,
            traces,
            wall_ms,
            depth=depth,
        )
