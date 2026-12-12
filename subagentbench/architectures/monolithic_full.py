"""MonolithicFull: single-context baseline concatenating all artifacts and rules."""

from __future__ import annotations

import time
from subagentbench.architectures.base import (
    BaseArchitecture,
    build_run_output,
    format_output_instruction,
    to_trace,
)
from subagentbench.llm_client import LlamaClient
from subagentbench.types import ArchitectureRunOutput, Episode


class MonolithicFull(BaseArchitecture):
    name = "MonolithicFull"

    def run(self, episode: Episode, client: LlamaClient, depth: int = 1) -> ArchitectureRunOutput:
        t0 = time.perf_counter()
        gov_block = "\n".join(f"- {r}" for r in episode.governance_rules)
        art_block = "\n\n".join(
            f"--- Artifact {i+1}: {a.title} ---\n{a.content}"
            for i, a in enumerate(episode.artifacts)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise analytical assistant. Follow all governance rules strictly.\n"
                    f"Governance Rules:\n{gov_block}\n\n"
                    + format_output_instruction(episode.required_keys)
                ),
            },
            {
                "role": "user",
                "content": f"Task: {episode.question}\n\nArtifacts:\n{art_block}",
            },
        ]
        resp = client.chat(messages, max_tokens=120, temperature=0.0, seed=42)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return build_run_output(
            self.name,
            resp.content,
            episode.required_keys,
            [to_trace("monolithic", resp)],
            wall_ms,
            depth=depth,
        )
