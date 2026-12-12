"""SharedTranscriptMAS: sequential group-chat multi-agent baseline (AutoGen/ChatDev style)."""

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


class SharedTranscriptMAS(BaseArchitecture):
    name = "SharedTranscriptMAS"

    def run(self, episode: Episode, client: LlamaClient, depth: int = 1) -> ArchitectureRunOutput:
        t0 = time.perf_counter()
        traces: list[LLMCallTrace] = []
        gov_block = "\n".join(f"- {r}" for r in episode.governance_rules)
        transcript_turns: list[str] = []

        for idx, (art, brief) in enumerate(zip(episode.artifacts, episode.subtask_briefs)):
            prior = "\n".join(transcript_turns) if transcript_turns else "(No prior agent messages yet.)"
            msgs = [
                {
                    "role": "system",
                    "content": (
                        f"You are Specialist Agent {idx+1} in a shared multi-agent group chat. "
                        f"Follow governance rules:\n{gov_block}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Overall Goal: {episode.question}\n"
                        f"Your Subtask: {brief}\n\n"
                        f"Shared Group Transcript So Far:\n{prior}\n\n"
                        f"Your Local Artifact ({art.title}):\n{art.content}\n\n"
                        "Post a concise 2-3 sentence report to the shared transcript."
                    ),
                },
            ]
            resp = client.chat(msgs, max_tokens=96, temperature=0.0, seed=42)
            traces.append(to_trace(f"mas_agent_{idx+1}", resp))
            transcript_turns.append(f"[Agent {idx+1} ({art.subsystem})]: {resp.content}")

        coord_msgs = [
            {
                "role": "system",
                "content": (
                    "You are the Group-Chat Coordinator. Synthesize the final answer from the agent transcript.\n"
                    f"Governance Rules:\n{gov_block}\n\n"
                    + format_output_instruction(episode.required_keys)
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {episode.question}\n\n"
                    "Full Group Transcript:\n" + "\n\n".join(transcript_turns)
                ),
            },
        ]
        coord_resp = client.chat(coord_msgs, max_tokens=120, temperature=0.0, seed=42)
        traces.append(to_trace("mas_coordinator", coord_resp))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return build_run_output(
            self.name,
            coord_resp.content,
            episode.required_keys,
            traces,
            wall_ms,
            depth=depth,
        )
