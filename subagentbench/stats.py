"""Statistical inference and GGUF hardware KV-cache utilities."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def paired_diff_bootstrap_ci(
    a_scores: list[float] | np.ndarray,
    b_scores: list[float] | np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired accuracy difference (a - b) in percentage points with 95% bootstrap CI."""
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    assert len(a) == len(b), "Paired vectors must have equal length"
    diff_pp = (a - b) * 100.0
    return bootstrap_ci(diff_pp, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_exact_pvalue(a_bools: list[bool], b_bools: list[bool]) -> float:
    assert len(a_bools) == len(b_bools), "Paired vectors must have equal length"
    n01 = sum(1 for a, b in zip(a_bools, b_bools) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_bools, b_bools) if a and (not b))
    n_disc = n01 + n10
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n_disc, p=0.5, alternative="two-sided").pvalue)


def mcnemar_odds_ratio(a_bools: list[bool], b_bools: list[bool]) -> float:
    """Paired McNemar odds ratio (a_pass & b_fail) / (a_fail & b_pass) with Haldane 0.5 correction."""
    assert len(a_bools) == len(b_bools), "Paired vectors must have equal length"
    n10 = sum(1 for a, b in zip(a_bools, b_bools) if a and (not b))
    n01 = sum(1 for a, b in zip(a_bools, b_bools) if (not a) and b)
    return float((n10 + 0.5) / (n01 + 0.5))


def wilcoxon_paired_pvalue(a_scores: list[float], b_scores: list[float]) -> float:
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions in [0, 1]."""
    c1 = min(1.0, max(0.0, float(p1)))
    c2 = min(1.0, max(0.0, float(p2)))
    return float(2.0 * math.asin(math.sqrt(c1)) - 2.0 * math.asin(math.sqrt(c2)))


def compute_pareto_frontier(points: list[tuple[str, float, float]]) -> list[str]:
    """Return names on the Pareto frontier maximizing accuracy (y) and minimizing peak tokens (x)."""
    # points: (name, peak_tokens, accuracy)
    frontier: list[str] = []
    for name, x, y in points:
        dominated = any(
            (ox <= x and oy >= y) and (ox < x or oy > y)
            for oname, ox, oy in points
            if oname != name
        )
        if not dominated:
            frontier.append(name)
    return frontier


_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def read_gguf_kv_metadata(gguf_path: Path | str) -> dict[str, Any]:
    """Parse exact GQA / KV-cache architectural dimensions from a binary .gguf header."""
    path = Path(gguf_path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path} (magic={magic!r})")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        def read_str() -> str:
            (length,) = struct.unpack("<Q", f.read(8))
            return f.read(length).decode("utf-8", errors="replace")

        def read_val(vtype: int) -> Any:
            if vtype in _GGUF_SCALAR_FMTS:
                fmt, size = _GGUF_SCALAR_FMTS[vtype]
                return struct.unpack(fmt, f.read(size))[0]
            if vtype == 8:  # STRING
                return read_str()
            if vtype == 9:  # ARRAY
                etype, cnt = struct.unpack("<IQ", f.read(12))
                if etype in _GGUF_SCALAR_FMTS:
                    _, size = _GGUF_SCALAR_FMTS[etype]
                    f.seek(cnt * size, 1)
                else:
                    for _ in range(cnt):
                        read_val(etype)
                return f"<array:{cnt}>"
            raise ValueError(f"Unknown GGUF value type {vtype} in {path}")

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            kv[key] = read_val(vtype)

    arch = str(kv["general.architecture"])
    block_count = int(kv[f"{arch}.block_count"])
    head_count = int(kv[f"{arch}.attention.head_count"])
    head_count_kv = int(kv.get(f"{arch}.attention.head_count_kv", head_count))
    embedding_length = int(kv[f"{arch}.embedding_length"])
    head_dim = int(kv.get(f"{arch}.attention.key_length", embedding_length // head_count))
    context_length = int(kv.get(f"{arch}.context_length", 0))

    return {
        "file_name": path.name,
        "architecture": arch,
        "block_count": block_count,
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "embedding_length": embedding_length,
        "head_dim": head_dim,
        "context_length": context_length,
    }


def theoretical_kv_cache_mb(
    block_count: int,
    head_count_kv: int,
    head_dim: int,
    t_peak: float,
    bytes_per_elem: int = 2,
    n_parallel: int = 2,
) -> float:
    """Theoretical FP16 KV-cache VRAM footprint in MiB: 2 * L * H_kv * d_head * T_peak * b * N_par / 2^20."""
    bytes_total = 2.0 * block_count * head_count_kv * head_dim * float(t_peak) * bytes_per_elem * n_parallel
    return float(bytes_total / (1024.0 * 1024.0))
