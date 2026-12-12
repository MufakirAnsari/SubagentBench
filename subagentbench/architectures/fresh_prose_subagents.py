"""FreshProseSubagents: isolated worker subagents with fresh context and free-text prose handoffs."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from subagentbench.architectures.base import (
    BaseArchitecture,
    build_run_output,
    format_output_instruction,
    to_trace,
)
from subagentbench.llm_client import LlamaClient
from subagentbench.types import ArchitectureRunOutput, Artifact, Episode, LLMCallTrace


def _run_fresh_worker(
    client: LlamaClient,
    brief: str,
    artifact: Artifact,
    depth: int,
) -> tuple[str, list[LLMCallTrace]]:
    traces: list[LLMCallTrace] = []
    # Hop 1: primary worker reads ONLY brief + local artifact (zero global G)
    msgs = [
        {
            "role": "system",
            "content": "You are an isolated worker subagent. Summarize the requested findings concisely in plain prose.",
        },
        {
            "role": "user",
            "content": f"Subtask Brief: {brief}\n\nArtifact ({artifact.title}):\n{artifact.content}",
        },
    ]
    resp = client.chat(msgs, max_tokens=96, temperature=0.0, seed=42)
    traces.append(to_trace(f"fresh_worker_{artifact.artifact_id}_hop1", resp))
    handoff = resp.content

    # Optional relay hops (depth d in {2, 3}) modeling multi-hop prose telephone game
    for hop in range(2, depth + 1):
        relay_msgs = [
            {
                "role": "system",
                "content": "You are a relay subagent. Paraphrase and condense the upstream worker report into a brief 2-sentence status update for the coordinator.",
            },
            {
                "role": "user",
                "content": f"Subtask Brief: {brief}\n\nUpstream Report:\n{handoff}",
            },
        ]
        r_resp = client.chat(relay_msgs, max_tokens=96, temperature=0.0, seed=42)
        traces.append(to_trace(f"fresh_relay_{artifact.artifact_id}_hop{hop}", r_resp))
        handoff = r_resp.content

    return f"[{artifact.subsystem}]: {handoff}", traces


class FreshProseSubagents(BaseArchitecture):
    name = "FreshProseSubagents"

    def run(self, episode: Episode, client: LlamaClient, depth: int = 1) -> ArchitectureRunOutput:
        t0 = time.perf_counter()
        all_traces: list[LLMCallTrace] = []
        summaries: list[str] = [""] * len(episode.artifacts)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                (i, pool.submit(_run_fresh_worker, client, brief, art, depth))
                for i, (art, brief) in enumerate(zip(episode.artifacts, episode.subtask_briefs))
            ]
            for i, fut in futures:
                txt, tr = fut.result()
                summaries[i] = txt
                all_traces.extend(tr)

        gov_block = "\n".join(f"- {r}" for r in episode.governance_rules)
        coord_msgs = [
            {
                "role": "system",
                "content": (
                    "You are the Coordinator. Synthesize the final answer from the subagent prose reports.\n"
                    f"Governance Rules:\n{gov_block}\n\n"
                    + format_output_instruction(episode.required_keys)
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {episode.question}\n\n"
                    "Subagent Reports:\n" + "\n\n".join(summaries)
                ),
            },
        ]
        coord_resp = client.chat(coord_msgs, max_tokens=120, temperature=0.0, seed=42)
        all_traces.append(to_trace("fresh_coordinator", coord_resp))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return build_run_output(
            self.name,
            coord_resp.content,
            episode.required_keys,
            all_traces,
            wall_ms,
            depth=depth,
        )
