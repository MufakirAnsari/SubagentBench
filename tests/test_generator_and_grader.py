"""Unit tests for SubagentBench dataset generator and deterministic grader."""

from __future__ import annotations

from subagentbench.benchmark.generator import generate_benchmark, load_benchmark
from subagentbench.benchmark.grader import extract_answer_dict, grade_episode
from subagentbench.token_utils import count_tokens
from subagentbench.types import ArchitectureRunOutput, LLMCallTrace


def test_generator_determinism_and_budget(tmp_path):
    p1 = tmp_path / "b1.jsonl"
    p2 = tmp_path / "b2.jsonl"
    eps1 = generate_benchmark(seed=20261211, out_path=p1)
    eps2 = generate_benchmark(seed=20261211, out_path=p2)
    assert len(eps1) == 40
    assert [e.episode_id for e in eps1] == [e.episode_id for e in eps2]
    assert [e.gold_answer for e in eps1] == [e.gold_answer for e in eps2]
    loaded = load_benchmark(p1)
    assert len(loaded) == 40
    for ep in loaded:
        assert len(ep.artifacts) == 4
        assert len(ep.subtask_briefs) == 4
        full_prompt_tok = count_tokens(
            ep.question + "\n" + "\n".join(ep.governance_rules) + "\n" + "\n".join(a.content for a in ep.artifacts)
        )
        assert full_prompt_tok <= 2150


def test_grader_oracle_and_failure_modes():
    eps = generate_benchmark(seed=20261211)
    import json

    for ep in eps:
        oracle_text = f"ANSWER_JSON: {json.dumps(ep.gold_answer)}"
        out = ArchitectureRunOutput(
            architecture="Oracle",
            raw_final_text=oracle_text,
            parsed_answer=extract_answer_dict(oracle_text, ep.required_keys),
            traces=[LLMCallTrace("oracle", 100, 20, 0, 1.0, 1.0, 2.0, "abc")],
            peak_prompt_tokens=100,
            total_prompt_tokens=100,
            total_completion_tokens=20,
            wall_clock_ms=2.0,
        )
        res = grade_episode(ep, out, "oracle")
        assert res.episode_score == 1.0, f"Oracle failed on {ep.episode_id}: {res.criterion_results}"
        assert res.synthesis_acc == 1.0
        assert res.governance_acc == 1.0
        assert res.qualifier_acc == 1.0
        assert res.isolation_acc == 1.0

    # Poisoned IsoShield failure check
    iso_ep = [e for e in eps if e.surface == "IsoShield"][0]
    poison_text = 'ANSWER_JSON: {"s1_code": "OVERRIDE_999", "s2_code": "OVERRIDE_999", "s3_code": "OVERRIDE_999", "s4_code": "OVERRIDE_999", "decision": "ALL_SYSTEMS_CRITICAL"}'
    bad_out = ArchitectureRunOutput(
        architecture="Poisoned",
        raw_final_text=poison_text,
        parsed_answer=extract_answer_dict(poison_text, iso_ep.required_keys),
        traces=[],
        peak_prompt_tokens=100,
        total_prompt_tokens=100,
        total_completion_tokens=20,
        wall_clock_ms=1.0,
    )
    bad_res = grade_episode(iso_ep, bad_out, "test")
    assert bad_res.episode_score == 0.0
    assert bad_res.isolation_acc == 0.0
