"""Unit tests for statistical inference helpers."""

from __future__ import annotations

from pathlib import Path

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


def test_bootstrap_and_tests():
    vals = [0.8, 0.9, 1.0, 0.7, 0.85, 0.95]
    mean, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=42)
    assert lo <= mean <= hi

    a = [True] * 18 + [False] * 2
    b = [True] * 8 + [False] * 12
    p_mc = mcnemar_exact_pvalue(a, b)
    assert p_mc < 0.01

    p_wx = wilcoxon_paired_pvalue([0.9] * 10, [0.4] * 10)
    assert p_wx < 0.01


def test_holm_bonferroni_and_effect_sizes():
    raw = [0.001, 0.01, 0.04, 0.03, 0.2]
    adj = holm_bonferroni(raw)
    assert abs(adj[0] - 0.005) < 1e-12
    assert abs(adj[1] - 0.04) < 1e-12
    assert abs(adj[2] - 0.09) < 1e-12  # monotonic step-down max(0.09, 0.08)
    assert abs(adj[3] - 0.09) < 1e-12
    assert abs(adj[4] - 0.2) < 1e-12

    h = cohens_h(0.85, 0.55)
    assert h > 0.6

    a_b = [True, True, True, False]
    b_b = [False, False, True, False]
    or_val = mcnemar_odds_ratio(a_b, b_b)
    assert abs(or_val - (2.5 / 0.5)) < 1e-12

    diff, dlo, dhi = paired_diff_bootstrap_ci([0.9, 0.8, 0.85, 0.95], [0.5, 0.6, 0.55, 0.65], n_boot=1000)
    assert abs(diff - 30.0) < 1e-9
    assert dlo <= diff <= dhi


def test_gguf_header_metadata_and_kv_cache():
    # Exact analytical formula check
    mb = theoretical_kv_cache_mb(block_count=28, head_count_kv=8, head_dim=128, t_peak=512, bytes_per_elem=2, n_parallel=2)
    assert abs(mb - 112.0) < 1e-9

    models_dir = Path(__file__).resolve().parent.parent / "models"
    ggufs = sorted(models_dir.glob("*.gguf"))
    assert len(ggufs) == 3
    for p in ggufs:
        meta = read_gguf_kv_metadata(p)
        assert meta["block_count"] > 0
        assert meta["head_count"] > 0
        assert meta["head_count_kv"] > 0
        assert meta["head_dim"] > 0
        kv = theoretical_kv_cache_mb(meta["block_count"], meta["head_count_kv"], meta["head_dim"], 600.0)
        assert kv > 0.0


def test_pareto_frontier():
    pts = [
        ("ContractGate", 550.0, 0.85),
        ("MonolithicFull", 1850.0, 0.55),
        ("FreshProseSubagents", 520.0, 0.62),
        ("DominatedSlow", 1900.0, 0.50),
    ]
    front = compute_pareto_frontier(pts)
    assert "ContractGate" in front
    assert "FreshProseSubagents" in front
    assert "DominatedSlow" not in front
