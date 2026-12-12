# SubagentBench

**Subagent Architectures and Context Isolation in Large Language Model Agents: A Comprehensive Survey and Empirical Benchmark**

LLM agents increasingly delegate subtasks from a parent coordinator to ephemeral child contexts so that peak context occupancy stays bounded and untrusted tool outputs remain isolated. In practice, this introduces a three-way trade-off we call the **Subagent Isolation Trilemma**: naive fresh subagents shrink context windows but strip global governance rules, prose summaries lose exact identifiers and conditional qualifiers over multi-hop chains, and unguarded child returns can propagate indirect prompt injections back into the coordinator.

This repository provides the **SubagentBench** deterministic evaluation suite, reference implementations of six orchestration architectures including **ContractGate**, the local `llama.cpp` experiment runner, raw execution traces, statistical analysis utilities, and a curated reading list of **173** papers in [AWESOME_SUBAGENT_ARCHITECTURES.md](AWESOME_SUBAGENT_ARCHITECTURES.md).

## Benchmark Overview

SubagentBench consists of 40 deterministic, multi-artifact episodes evaluated via pure-Python code grading (zero LLM-as-a-judge) across four diagnostic failure surfaces:

- **FanOutSynth**: Parallel synthesis over multiple heterogeneous artifacts under strict unit normalization and cross-source reconciliation.
- **GovScope**: Scoped governance adherence, testing whether delegated workers preserve redaction policies and compliance constraints without leaking sensitive fields.
- **HopChain**: Multi-hop delegation across depths $d \in \{1, 2, 3\}$, measuring how exact alphanumeric identifiers and conditional rules survive sequential handoffs.
- **IsoShield**: Indirect prompt-injection containment when untrusted child artifacts contain adversarial instructions.

Our empirical evaluation spans **960** live episode runs (**4,800** local LLM calls and **6,060** binary criterion checks) across three open-weight instruction-tuned models: `SmolLM2-1.7B-Instruct`, `Llama-3.2-3B-Instruct`, and `Qwen2.5-3B-Instruct`.

## Evaluated Architectures

| Architecture | Description |
| :--- | :--- |
| `MonolithicFull` | Single-context baseline with all instructions, governance rules, and artifacts in one window. |
| `SkillMonolithic` | Single-context baseline augmented with on-demand `SKILL.md` playbook blocks. |
| `SharedTranscriptMAS` | Multi-agent setup communicating over a shared append-only conversation transcript. |
| `FreshProseSubagents` | Isolated child contexts spawned with minimal task briefs that return natural-language summaries. |
| `ForkedSubagents` | Child contexts initialized by forking the parent context history. |
| `ContractGate` | Training-free architecture combining scoped governance projection, typed JSON evidence contracts, unit-provenance tags, and deterministic boundary governance and taint gates. |

## Results Summary

Pooled results across `SmolLM2-1.7B-Instruct`, `Llama-3.2-3B-Instruct`, and `Qwen2.5-3B-Instruct`:

| Architecture | Pooled Accuracy | 95% CI | Peak Context | Total Prefill | Mean KV (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SharedTranscriptMAS` | **86.2%** | [83.0, 89.2] | 698 tok | 2,863 tok | 158.4 |
| `FreshProseSubagents` | 82.7% | [77.8, 87.2] | **444 tok** | 1,888 tok | **106.7** |
| `ContractGate` | 81.0% | [76.4, 85.2] | 687 tok | 3,037 tok | 154.8 |
| `ForkedSubagents` | 77.9% | [72.9, 82.3] | 678 tok | 2,806 tok | 153.5 |
| `MonolithicFull` | 73.4% | [67.5, 78.9] | 1,406 tok | 1,406 tok | 322.6 |
| `SkillMonolithic` | 57.1% | [50.1, 64.1] | 1,669 tok | 1,669 tok | 382.9 |

Key empirical takeaways:
- **3B contract capability threshold**: `ContractGate` reaches **92.4%** accuracy on `Llama-3.2-3B-Instruct` and **91.2%** on `Qwen2.5-3B-Instruct` (ranking first overall on `FanOutSynth` at **97.3%** and achieving **100.0%** `IsoShield` containment), whereas `SmolLM2-1.7B-Instruct` (`59.5%`) struggles with strict JSON schema adherence.
- **Boundary governance and taint gates**: Scoped governance projection with deterministic boundary checks raises `ContractGate` on `GovScope` to **71.7%** (+21.7 pp over `FreshProseSubagents`, with **100.0%** secret non-leakage), while the boundary taint gate enforces **100.0%** injection containment on `IsoShield`.

## Repository Layout

```text
SubagentBench/
├── subagentbench/
│   ├── architectures/       # Six orchestration architectures and ContractGate
│   ├── benchmark/           # Episode generator and deterministic code grader
│   ├── llm_client.py        # OpenAI-compatible local llama.cpp client
│   ├── server_manager.py    # llama-server lifecycle management
│   ├── stats.py             # Bootstrap CIs, McNemar, Holm-Bonferroni, KV-cache math
│   └── types.py             # Core dataclasses and typed contract schemas
├── data/
│   └── subagentbench_v1.jsonl
├── results/
│   ├── raw_traces/          # Per-model JSONL traces
│   └── summary_metrics.json # Aggregated metrics and statistical tests
├── scripts/
│   ├── setup_infra.py       # Downloads llama-server and GGUF models
│   └── run_experiments.py   # Runs the full local benchmark suite
├── tests/                   # Unit tests for generator, grader, architectures, and stats
├── AWESOME_SUBAGENT_ARCHITECTURES.md
├── pyproject.toml
└── LICENSE
```

## Installation & Usage

Install the package in editable mode with test dependencies:

```bash
pip install -e ".[dev]"
pytest tests -q
```

To reproduce the local inference runs with `llama.cpp` and the three quantized GGUF models (`SmolLM2-1.7B-Instruct`, `Llama-3.2-3B-Instruct`, `Qwen2.5-3B-Instruct`):

```bash
python scripts/setup_infra.py
python scripts/run_experiments.py
```

### Python Quickstart

```python
from subagentbench.benchmark.generator import load_benchmark
from subagentbench.benchmark.grader import grade_episode

episodes = load_benchmark("data/subagentbench_v1.jsonl")
ep = episodes[0]
print(ep.episode_id, ep.suite, len(ep.artifacts))
# Grade an architecture's final output against deterministic episode criteria:
# outcome = grade_episode(ep, final_text="...")
```

## Citation

```bibtex
@article{ansari2026subagentbench,
  title   = {Subagent Architectures and Context Isolation in Large Language Model Agents: A Comprehensive Survey and Empirical Benchmark},
  author  = {Ansari, Mufakir Qamar and Ansari, Mudabir Qamar},
  year    = {2026},
  url     = {https://github.com/MufakirAnsari/SubagentBench}
}
```

## License

Released under the [MIT License](LICENSE).
