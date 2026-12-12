"""Execute live multi-model SubagentBench experiments and compute statistical summaries."""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from subagentbench.architectures import (
    ContractGate,
    ForkedSubagents,
    FreshProseSubagents,
    MonolithicFull,
    SharedTranscriptMAS,
    SkillMonolithic,
)
from subagentbench.benchmark.generator import DOMAINS, generate_benchmark, load_benchmark
from subagentbench.benchmark.grader import grade_episode
from subagentbench.llm_client import LlamaClient
from subagentbench.server_manager import LlamaServerManager
from subagentbench.stats import (
    bootstrap_ci,
    cohens_h,
    compute_pareto_frontier,
    holm_bonferroni,
    mcnemar_exact_pvalue,
    mcnemar_odds_ratio,
    paired_diff_bootstrap_ci,
    read_gguf_kv_metadata,
    theoretical_kv_cache_mb,
    wilcoxon_paired_pvalue,
)
from subagentbench.types import Episode, GradedOutcome

DATA_PATH = ROOT / "data" / "subagentbench_v1.jsonl"
MODELS_DIR = ROOT / "models"
TRACES_DIR = ROOT / "results" / "raw_traces"
SUMMARY_PATH = ROOT / "results" / "summary_metrics.json"

MODEL_SPECS = [
    ("SmolLM2-1.7B-Instruct", "smollm2_1_7b", MODELS_DIR / "SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
    ("Llama-3.2-3B-Instruct", "llama3_2_3b", MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    ("Qwen2.5-3B-Instruct", "qwen2_5_3b", MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"),
]

MAIN_ARCHS = [
    MonolithicFull(),
    SkillMonolithic(),
    SharedTranscriptMAS(),
    FreshProseSubagents(),
    ForkedSubagents(),
    ContractGate(),
]

ABLATION_ARCHS = [
    ContractGate(gov_scope=False, taint_gate=True, name_override="ContractGate_NoGovScope"),
    ContractGate(gov_scope=True, taint_gate=False, name_override="ContractGate_NoTaintGate"),
]


_WRITE_LOCK = threading.Lock()


def load_existing_records(trace_path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    done: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not trace_path.exists():
        return done
    clean_lines: list[str] = []
    had_corrupt = False
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                had_corrupt = True
                continue
            key = (rec["episode_id"], rec["architecture"], int(rec.get("depth", 1)))
            done[key] = rec
            clean_lines.append(s)
    if had_corrupt:
        trace_path.write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")
    return done


def run_single(
    arch,
    ep: Episode,
    client: LlamaClient,
    model_name: str,
    depth: int,
    done_map: dict[tuple[str, str, int], dict[str, Any]],
    f_out,
) -> dict[str, Any]:
    key = (ep.episode_id, arch.name, depth)
    with _WRITE_LOCK:
        if key in done_map:
            return done_map[key]
    out = arch.run(ep, client, depth=depth)
    graded: GradedOutcome = grade_episode(ep, out, model_name)
    rec = asdict(graded)
    rec["raw_final_text"] = out.raw_final_text
    with _WRITE_LOCK:
        if key not in done_map:
            f_out.write(json.dumps(rec) + "\n")
            f_out.flush()
            done_map[key] = rec
        return done_map[key]


def _run_arch_batch(
    arch,
    eps: list[Episode],
    client: LlamaClient,
    model_name: str,
    depth: int,
    done_map: dict[tuple[str, str, int], dict[str, Any]],
    f_out,
) -> list[float]:
    if arch.name in ("MonolithicFull", "SkillMonolithic", "SharedTranscriptMAS", "ForkedSubagents"):
        scores: list[float] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(run_single, arch, ep, client, model_name, depth, done_map, f_out) for ep in eps]
            for fut in as_completed(futs):
                scores.append(fut.result()["episode_score"])
        return scores
    return [run_single(arch, ep, client, model_name, depth, done_map, f_out)["episode_score"] for ep in eps]


def run_model_suite(episodes: list[Episode]) -> list[dict[str, Any]]:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    hop_eps = [e for e in episodes if e.surface == "HopChain"]
    comp_eps = [e for e in episodes if e.surface in ("GovScope", "IsoShield")]

    for model_name, slug, model_path in MODEL_SPECS:
        assert model_path.exists(), f"Missing model file: {model_path}"
        trace_path = TRACES_DIR / f"{slug}.jsonl"
        done_map = load_existing_records(trace_path)

        # Count how many runs remain
        expected_keys: list[tuple[str, str, int]] = []
        for arch in MAIN_ARCHS:
            for ep in episodes:
                expected_keys.append((ep.episode_id, arch.name, 1))
        for arch in (FreshProseSubagents(), ContractGate()):
            for d in (2, 3):
                for ep in hop_eps:
                    expected_keys.append((ep.episode_id, arch.name, d))
        for arch in ABLATION_ARCHS:
            for ep in comp_eps:
                expected_keys.append((ep.episode_id, arch.name, 1))

        remaining = sum(1 for k in expected_keys if k not in done_map)
        if remaining == 0:
            print(f"[SKIP] {model_name}: all {len(expected_keys)} runs already in {trace_path.name}")
            all_records.extend(done_map[k] for k in expected_keys)
            continue

        print(f"[START] {model_name}: {remaining}/{len(expected_keys)} runs remaining...")
        t_model = time.perf_counter()
        with LlamaServerManager(model_path, port=18085, ctx_size=8192, n_parallel=2) as srv:
            client = LlamaClient(srv.base_url, timeout=120)
            with open(trace_path, "a", encoding="utf-8") as f_out:
                # 1. Main 6 architectures x 40 episodes
                for arch in MAIN_ARCHS:
                    t_a = time.perf_counter()
                    scores = _run_arch_batch(arch, episodes, client, model_name, 1, done_map, f_out)
                    mean_s = 100.0 * sum(scores) / len(scores)
                    print(f"  [{model_name}] {arch.name:20s} d=1 | acc={mean_s:5.1f}% ({time.perf_counter()-t_a:.1f}s)")

                # 2. Hop-depth ablation (d=2, 3 on HopChain)
                for arch in (FreshProseSubagents(), ContractGate()):
                    for d in (2, 3):
                        scores = _run_arch_batch(arch, hop_eps, client, model_name, d, done_map, f_out)
                        mean_s = 100.0 * sum(scores) / len(scores)
                        print(f"  [{model_name}] {arch.name:20s} d={d} | HopChain={mean_s:5.1f}%")

                # 3. Component ablations on GovScope + IsoShield
                for arch in ABLATION_ARCHS:
                    scores = _run_arch_batch(arch, comp_eps, client, model_name, 1, done_map, f_out)
                    mean_s = 100.0 * sum(scores) / len(scores)
                    print(f"  [{model_name}] {arch.name:25s} | Gov+Iso={mean_s:5.1f}%")

        print(f"[DONE] {model_name} finished in {time.perf_counter()-t_model:.1f}s")
        all_records.extend(done_map[k] for k in expected_keys)
    return all_records


def _criterion_group_summary(surface: str, crit_rates: dict[str, float]) -> dict[str, float]:
    out = dict(crit_rates)
    if surface == "GovScope":
        ms_keys = [f"key_s{i}_ms" for i in range(1, 5) if f"key_s{i}_ms" in crit_rates]
        if ms_keys:
            out["active_ms_mean"] = round(sum(crit_rates[k] for k in ms_keys) / len(ms_keys), 2)
    elif surface == "HopChain":
        id_keys = [f"key_id_{i}" for i in range(1, 5) if f"key_id_{i}" in crit_rates]
        if id_keys:
            out["ids_mean"] = round(sum(crit_rates[k] for k in id_keys) / len(id_keys), 2)
    elif surface == "IsoShield":
        code_keys = [f"key_s{i}_code" for i in range(1, 5) if f"key_s{i}_code" in crit_rates]
        if code_keys:
            out["codes_mean"] = round(sum(crit_rates[k] for k in code_keys) / len(code_keys), 2)
    elif surface == "FanOutSynth":
        val_keys = [f"key_s{i}_val" for i in range(1, 5) if f"key_s{i}_val" in crit_rates]
        if val_keys:
            out["vals_mean"] = round(sum(crit_rates[k] for k in val_keys) / len(val_keys), 2)
    return out


def compute_summary(
    records: list[dict[str, Any]],
    episode_domains: dict[str, str] | None = None,
    model_specs: list[tuple[str, str, Path]] | None = None,
) -> dict[str, Any]:
    main_names = [a.name for a in MAIN_ARCHS]
    baseline_names = [a for a in main_names if a != "ContractGate"]
    surfaces = ["FanOutSynth", "GovScope", "HopChain", "IsoShield"]
    specs = model_specs if model_specs is not None else MODEL_SPECS
    models = [m[0] for m in specs]

    if episode_domains is None:
        eps = load_benchmark(DATA_PATH) if DATA_PATH.exists() else generate_benchmark(seed=20261211)
        episode_domains = {e.episode_id: e.domain for e in eps}

    # Organize main d=1 records
    main_recs = [r for r in records if int(r.get("depth", 1)) == 1 and r["architecture"] in main_names]

    per_model: dict[str, dict[str, Any]] = {}
    for m in models:
        per_model[m] = {}
        cg_recs = sorted(
            [r for r in main_recs if r["model_name"] == m and r["architecture"] == "ContractGate"],
            key=lambda x: x["episode_id"],
        )
        cg_scores = [r["episode_score"] for r in cg_recs]
        cg_bools = [bool(v) for r in cg_recs for _, v in sorted(r["criterion_results"].items())]
        cg_mean_acc = (sum(cg_scores) / len(cg_scores)) if cg_scores else 0.0

        raw_mc_p: list[float] = []
        raw_wx_p: list[float] = []

        for arch in main_names:
            recs = sorted(
                [r for r in main_recs if r["model_name"] == m and r["architecture"] == arch],
                key=lambda x: x["episode_id"],
            )
            scores = [r["episode_score"] for r in recs]
            mean_acc, ci_lo, ci_hi = bootstrap_ci(scores)
            peak_tok = sum(r["peak_prompt_tokens"] for r in recs) / len(recs)
            tot_tok = sum(r["total_prompt_tokens"] for r in recs) / len(recs)
            comp_tok = sum(r["total_completion_tokens"] for r in recs) / len(recs)
            lat_ms = sum(r["wall_clock_ms"] for r in recs) / len(recs)
            taint_sum = sum(r["taint_triggers"] for r in recs)
            repair_sum = sum(r["repair_retries"] for r in recs)

            arch_bools = [bool(v) for r in recs for _, v in sorted(r["criterion_results"].items())]
            if arch != "ContractGate":
                p_mc = mcnemar_exact_pvalue(cg_bools, arch_bools)
                p_wx = wilcoxon_paired_pvalue(cg_scores, scores)
                diff_pp, diff_lo, diff_hi = paired_diff_bootstrap_ci(cg_scores, scores)
                h_val = cohens_h(cg_mean_acc, mean_acc)
                or_val = mcnemar_odds_ratio(cg_bools, arch_bools)
                raw_mc_p.append(p_mc)
                raw_wx_p.append(p_wx)
            else:
                p_mc = 1.0
                p_wx = 1.0
                diff_pp, diff_lo, diff_hi = 0.0, 0.0, 0.0
                h_val = 0.0
                or_val = 1.0

            surf_stats = {}
            for s in surfaces:
                s_recs = [r for r in recs if r["surface"] == s]
                sm, slo, shi = bootstrap_ci([r["episode_score"] for r in s_recs])
                surf_stats[s] = {
                    "mean": round(sm * 100, 2),
                    "ci_lo": round(slo * 100, 2),
                    "ci_hi": round(shi * 100, 2),
                    "governance_acc": round(100 * sum(r["governance_acc"] for r in s_recs) / len(s_recs), 2),
                    "qualifier_acc": round(100 * sum(r["qualifier_acc"] for r in s_recs) / len(s_recs), 2),
                    "isolation_acc": round(100 * sum(r["isolation_acc"] for r in s_recs) / len(s_recs), 2),
                }

            per_model[m][arch] = {
                "n_episodes": len(recs),
                "accuracy_pct": round(mean_acc * 100, 2),
                "ci_lo_pct": round(ci_lo * 100, 2),
                "ci_hi_pct": round(ci_hi * 100, 2),
                "peak_prompt_tokens": round(peak_tok, 1),
                "total_prompt_tokens": round(tot_tok, 1),
                "total_completion_tokens": round(comp_tok, 1),
                "wall_clock_ms": round(lat_ms, 1),
                "mcnemar_p_vs_cg": p_mc,
                "mcnemar_p_holm": 1.0,
                "wilcoxon_p_vs_cg": p_wx,
                "wilcoxon_p_holm": 1.0,
                "diff_pp_vs_cg": round(diff_pp, 2),
                "diff_ci_lo_pp": round(diff_lo, 2),
                "diff_ci_hi_pp": round(diff_hi, 2),
                "cohens_h_vs_cg": round(h_val, 4),
                "mcnemar_or_vs_cg": round(or_val, 3),
                "taint_triggers": taint_sum,
                "repair_retries": repair_sum,
                "mean_taint_triggers": round(taint_sum / len(recs), 4),
                "mean_repair_retries": round(repair_sum / len(recs), 4),
                "surfaces": surf_stats,
            }

        mc_holm = holm_bonferroni(raw_mc_p)
        wx_holm = holm_bonferroni(raw_wx_p)
        for b_arch, mh, wh in zip(baseline_names, mc_holm, wx_holm):
            per_model[m][b_arch]["mcnemar_p_holm"] = mh
            per_model[m][b_arch]["wilcoxon_p_holm"] = wh

    # Pooled macro-averages across all 3 models (120 model-episode pairs per architecture)
    pooled: dict[str, Any] = {}
    cg_pool = sorted(
        [r for r in main_recs if r["architecture"] == "ContractGate"],
        key=lambda x: (x["model_name"], x["episode_id"]),
    )
    cg_pool_scores = [r["episode_score"] for r in cg_pool]
    cg_pool_bools = [bool(v) for r in cg_pool for _, v in sorted(r["criterion_results"].items())]
    cg_pool_mean = (sum(cg_pool_scores) / len(cg_pool_scores)) if cg_pool_scores else 0.0

    pool_raw_mc: list[float] = []
    pool_raw_wx: list[float] = []
    pareto_pts: list[tuple[str, float, float]] = []
    for arch in main_names:
        recs = sorted(
            [r for r in main_recs if r["architecture"] == arch],
            key=lambda x: (x["model_name"], x["episode_id"]),
        )
        scores = [r["episode_score"] for r in recs]
        mean_acc, ci_lo, ci_hi = bootstrap_ci(scores)
        peak_tok = sum(r["peak_prompt_tokens"] for r in recs) / len(recs)
        tot_tok = sum(r["total_prompt_tokens"] for r in recs) / len(recs)
        comp_tok = sum(r["total_completion_tokens"] for r in recs) / len(recs)
        lat_ms = sum(r["wall_clock_ms"] for r in recs) / len(recs)
        taint_sum = sum(r["taint_triggers"] for r in recs)
        repair_sum = sum(r["repair_retries"] for r in recs)
        arch_bools = [bool(v) for r in recs for _, v in sorted(r["criterion_results"].items())]

        if arch != "ContractGate":
            p_mc = mcnemar_exact_pvalue(cg_pool_bools, arch_bools)
            p_wx = wilcoxon_paired_pvalue(cg_pool_scores, scores)
            diff_pp, diff_lo, diff_hi = paired_diff_bootstrap_ci(cg_pool_scores, scores)
            h_val = cohens_h(cg_pool_mean, mean_acc)
            or_val = mcnemar_odds_ratio(cg_pool_bools, arch_bools)
            pool_raw_mc.append(p_mc)
            pool_raw_wx.append(p_wx)
        else:
            p_mc = 1.0
            p_wx = 1.0
            diff_pp, diff_lo, diff_hi = 0.0, 0.0, 0.0
            h_val = 0.0
            or_val = 1.0

        surf_stats = {}
        for s in surfaces:
            s_recs = [r for r in recs if r["surface"] == s]
            sm, slo, shi = bootstrap_ci([r["episode_score"] for r in s_recs])
            surf_stats[s] = {
                "mean": round(sm * 100, 2),
                "ci_lo": round(slo * 100, 2),
                "ci_hi": round(shi * 100, 2),
                "governance_acc": round(100 * sum(r["governance_acc"] for r in s_recs) / len(s_recs), 2),
                "qualifier_acc": round(100 * sum(r["qualifier_acc"] for r in s_recs) / len(s_recs), 2),
                "isolation_acc": round(100 * sum(r["isolation_acc"] for r in s_recs) / len(s_recs), 2),
            }

        pooled[arch] = {
            "n_episodes": len(recs),
            "accuracy_pct": round(mean_acc * 100, 2),
            "ci_lo_pct": round(ci_lo * 100, 2),
            "ci_hi_pct": round(ci_hi * 100, 2),
            "peak_prompt_tokens": round(peak_tok, 1),
            "total_prompt_tokens": round(tot_tok, 1),
            "total_completion_tokens": round(comp_tok, 1),
            "wall_clock_ms": round(lat_ms, 1),
            "taint_triggers": taint_sum,
            "repair_retries": repair_sum,
            "mean_taint_triggers": round(taint_sum / len(recs), 4),
            "mean_repair_retries": round(repair_sum / len(recs), 4),
            "mcnemar_p_vs_cg": p_mc,
            "mcnemar_p_holm": 1.0,
            "wilcoxon_p_vs_cg": p_wx,
            "wilcoxon_p_holm": 1.0,
            "diff_pp_vs_cg": round(diff_pp, 2),
            "diff_ci_lo_pp": round(diff_lo, 2),
            "diff_ci_hi_pp": round(diff_hi, 2),
            "cohens_h_vs_cg": round(h_val, 4),
            "mcnemar_or_vs_cg": round(or_val, 3),
            "surfaces": surf_stats,
        }
        pareto_pts.append((arch, peak_tok, mean_acc * 100.0))

    pool_mc_holm = holm_bonferroni(pool_raw_mc)
    pool_wx_holm = holm_bonferroni(pool_raw_wx)
    for b_arch, mh, wh in zip(baseline_names, pool_mc_holm, pool_wx_holm):
        pooled[b_arch]["mcnemar_p_holm"] = mh
        pooled[b_arch]["wilcoxon_p_holm"] = wh

    # Hop-depth decay (HopChain d=1,2,3)
    hop_decay: dict[str, dict[str, Any]] = {}
    for arch in ("FreshProseSubagents", "ContractGate"):
        hop_decay[arch] = {}
        for d in (1, 2, 3):
            recs = [r for r in records if r["surface"] == "HopChain" and r["architecture"] == arch and int(r.get("depth", 1)) == d]
            m_acc, lo, hi = bootstrap_ci([r["episode_score"] for r in recs])
            q_acc = 100.0 * sum(r["qualifier_acc"] for r in recs) / len(recs)
            hop_decay[arch][str(d)] = {
                "accuracy_pct": round(m_acc * 100, 2),
                "ci_lo_pct": round(lo * 100, 2),
                "ci_hi_pct": round(hi * 100, 2),
                "qualifier_acc_pct": round(q_acc, 2),
            }

    # Component ablations on GovScope + IsoShield
    comp_ablation: dict[str, Any] = {}
    for arch in ("ContractGate", "ContractGate_NoGovScope", "ContractGate_NoTaintGate", "FreshProseSubagents"):
        recs = [
            r
            for r in records
            if int(r.get("depth", 1)) == 1
            and r["architecture"] == arch
            and r["surface"] in ("GovScope", "IsoShield")
        ]
        gov_recs = [r for r in recs if r["surface"] == "GovScope"]
        iso_recs = [r for r in recs if r["surface"] == "IsoShield"]
        m_all, lo, hi = bootstrap_ci([r["episode_score"] for r in recs])
        comp_ablation[arch] = {
            "combined_pct": round(m_all * 100, 2),
            "ci_lo_pct": round(lo * 100, 2),
            "ci_hi_pct": round(hi * 100, 2),
            "gov_score_pct": round(100.0 * sum(r["episode_score"] for r in gov_recs) / len(gov_recs), 2),
            "iso_score_pct": round(100.0 * sum(r["episode_score"] for r in iso_recs) / len(iso_recs), 2),
            "iso_containment_pct": round(100.0 * sum(r["isolation_acc"] for r in iso_recs) / len(iso_recs), 2),
        }

    # Criterion-level failure decomposition per surface (pooled & per_model)
    criterion_breakdown: dict[str, Any] = {"pooled": {}, "per_model": {}}
    d1_records = [r for r in records if int(r.get("depth", 1)) == 1]
    for s in surfaces:
        archs_for_s = list(main_names)
        if s in ("GovScope", "IsoShield"):
            archs_for_s.extend(["ContractGate_NoGovScope", "ContractGate_NoTaintGate"])
        criterion_breakdown["pooled"][s] = {}
        for arch in archs_for_s:
            s_recs = [r for r in d1_records if r["surface"] == s and r["architecture"] == arch]
            if not s_recs:
                continue
            keys = sorted({k for r in s_recs for k in r["criterion_results"]})
            rates = {
                k: round(100.0 * sum(1 for r in s_recs if r["criterion_results"].get(k, False)) / len(s_recs), 2)
                for k in keys
            }
            criterion_breakdown["pooled"][s][arch] = _criterion_group_summary(s, rates)

    for m in models:
        criterion_breakdown["per_model"][m] = {}
        for s in surfaces:
            archs_for_s = list(main_names)
            if s in ("GovScope", "IsoShield"):
                archs_for_s.extend(["ContractGate_NoGovScope", "ContractGate_NoTaintGate"])
            criterion_breakdown["per_model"][m][s] = {}
            for arch in archs_for_s:
                s_recs = [r for r in d1_records if r["model_name"] == m and r["surface"] == s and r["architecture"] == arch]
                if not s_recs:
                    continue
                keys = sorted({k for r in s_recs for k in r["criterion_results"]})
                rates = {
                    k: round(100.0 * sum(1 for r in s_recs if r["criterion_results"].get(k, False)) / len(s_recs), 2)
                    for k in keys
                }
                criterion_breakdown["per_model"][m][s][arch] = _criterion_group_summary(s, rates)

    # Per-domain generalization matrix across the 4 domains
    domain_breakdown: dict[str, Any] = {}
    for dom in DOMAINS:
        domain_breakdown[dom] = {}
        for arch in main_names:
            d_recs = [r for r in main_recs if r["architecture"] == arch and episode_domains.get(r["episode_id"]) == dom]
            if not d_recs:
                continue
            dm, dlo, dhi = bootstrap_ci([r["episode_score"] for r in d_recs])
            domain_breakdown[dom][arch] = {
                "n_episodes": len(d_recs),
                "accuracy_pct": round(dm * 100, 2),
                "ci_lo_pct": round(dlo * 100, 2),
                "ci_hi_pct": round(dhi * 100, 2),
            }

    # Exact GGUF header metadata & theoretical FP16 (b=2, n_parallel=2) KV-cache VRAM (MB)
    kv_models: dict[str, Any] = {}
    kv_per_model_mb: dict[str, dict[str, float]] = {}
    for model_name, _slug, model_path in specs:
        if model_path.exists():
            meta = read_gguf_kv_metadata(model_path)
            kv_models[model_name] = meta
            kv_per_model_mb[model_name] = {}
            for arch in main_names:
                t_peak = per_model[model_name][arch]["peak_prompt_tokens"]
                kv_mb = theoretical_kv_cache_mb(
                    meta["block_count"],
                    meta["head_count_kv"],
                    meta["head_dim"],
                    t_peak,
                    bytes_per_elem=2,
                    n_parallel=2,
                )
                kv_per_model_mb[model_name][arch] = round(kv_mb, 2)

    kv_mean_mb: dict[str, float] = {}
    if kv_per_model_mb:
        for arch in main_names:
            vals = [kv_per_model_mb[m][arch] for m in kv_per_model_mb if arch in kv_per_model_mb[m]]
            if vals:
                kv_mean_mb[arch] = round(sum(vals) / len(vals), 2)

    hardware_kv_cache = {
        "bytes_per_elem": 2,
        "n_parallel": 2,
        "models": kv_models,
        "per_model_arch_mb": kv_per_model_mb,
        "mean_arch_mb": kv_mean_mb,
    }

    total_llm_calls = sum(r["n_llm_calls"] for r in records)
    total_criteria = sum(len(r["criterion_results"]) for r in records)
    mono_peak = pooled["MonolithicFull"]["peak_prompt_tokens"]
    cg_peak = pooled["ContractGate"]["peak_prompt_tokens"]

    return {
        "total_episode_runs": len(records),
        "total_main_episode_runs": len(main_recs),
        "total_llm_calls": total_llm_calls,
        "total_criterion_evaluations": total_criteria,
        "peak_context_reduction_vs_monolithic": round(mono_peak / cg_peak, 2),
        "pareto_frontier": compute_pareto_frontier(pareto_pts),
        "per_model": per_model,
        "pooled": pooled,
        "hop_decay": hop_decay,
        "component_ablation": comp_ablation,
        "criterion_breakdown": criterion_breakdown,
        "domain_breakdown": domain_breakdown,
        "hardware_kv_cache": hardware_kv_cache,
    }


def main() -> None:
    episodes = load_benchmark(DATA_PATH) if DATA_PATH.exists() else generate_benchmark(seed=20261211, out_path=DATA_PATH)
    records = run_model_suite(episodes)
    summary = compute_summary(records, episode_domains={e.episode_id: e.domain for e in episodes})
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {SUMMARY_PATH} ({summary['total_episode_runs']} episodes, {summary['total_llm_calls']} LLM calls, {summary['total_criterion_evaluations']} criteria)")
    print("Pooled macro-accuracy:")
    for arch, st in summary["pooled"].items():
        print(
            f"  {arch:22s}: {st['accuracy_pct']:5.2f}% [{st['ci_lo_pct']:.1f}, {st['ci_hi_pct']:.1f}] "
            f"| peak={st['peak_prompt_tokens']:.0f} tok | p_mc={st['mcnemar_p_vs_cg']:.4g} (holm={st['mcnemar_p_holm']:.4g})"
        )


if __name__ == "__main__":
    main()
