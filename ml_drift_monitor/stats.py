"""Distribution statistics implemented from scratch (standard library only).

Nothing here depends on scipy/numpy: PSI, the two-sample Kolmogorov-Smirnov
statistic, Jensen-Shannon divergence, and the chi-square statistic are all
computed directly so the monitor runs anywhere Python does.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

_EPS = 1e-6


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def bin_edges(reference: Sequence[float], bins: int = 10) -> list[float]:
    """Quantile bin edges from the reference sample (deduplicated)."""
    ordered = sorted(reference)
    edges = [quantile(ordered, i / bins) for i in range(1, bins)]
    unique: list[float] = []
    for edge in edges:
        if not unique or edge > unique[-1]:
            unique.append(edge)
    return unique


def bin_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        idx = 0
        while idx < len(edges) and value > edges[idx]:
            idx += 1
        counts[idx] += 1
    total = len(values) or 1
    return [c / total for c in counts]


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """PSI of ``current`` against ``reference`` using reference quantile bins.

    Rule of thumb used by the monitor: < 0.1 stable, 0.1-0.25 moderate
    shift, > 0.25 significant shift.
    """
    if not reference or not current:
        return 0.0
    edges = bin_edges(reference, bins)
    expected = bin_proportions(reference, edges)
    actual = bin_proportions(current, edges)
    psi = 0.0
    for exp, act in zip(expected, actual):
        exp = max(exp, _EPS)
        act = max(act, _EPS)
        psi += (act - exp) * math.log(act / exp)
    return psi


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D: max gap between the empirical CDFs."""
    if not reference or not current:
        return 0.0
    ref = sorted(reference)
    cur = sorted(current)
    i = j = 0
    d = 0.0
    # Walk distinct values; advance both CDFs past ties before measuring,
    # otherwise identical samples would report a spurious gap.
    for value in sorted(set(ref) | set(cur)):
        while i < len(ref) and ref[i] <= value:
            i += 1
        while j < len(cur) and cur[j] <= value:
            j += 1
        d = max(d, abs(i / len(ref) - j / len(cur)))
    return d


def proportions(values: Sequence[object]) -> dict[object, float]:
    counts = Counter(values)
    total = len(values) or 1
    return {key: count / total for key, count in counts.items()}


def _kl_divergence(p: dict[object, float], q: dict[object, float]) -> float:
    total = 0.0
    for key, p_val in p.items():
        if p_val <= 0:
            continue
        q_val = max(q.get(key, 0.0), _EPS)
        total += p_val * math.log(p_val / q_val)
    return total


def jensen_shannon(reference: Sequence[object], current: Sequence[object]) -> float:
    """Jensen-Shannon divergence (natural log) between two categorical samples.

    Bounded in [0, ln 2]; 0 means identical distributions.
    """
    if not reference or not current:
        return 0.0
    p = proportions(reference)
    q = proportions(current)
    keys = set(p) | set(q)
    m = {key: 0.5 * (p.get(key, 0.0) + q.get(key, 0.0)) for key in keys}
    return 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)


def chi_square(reference: Sequence[object], current: Sequence[object]) -> float:
    """Chi-square statistic of current category counts vs reference proportions.

    Categories unseen in the reference are pooled into an ``__unseen__``
    bucket with a small expected share so new categories register strongly.
    """
    if not reference or not current:
        return 0.0
    ref_props = proportions(reference)
    cur_counts = Counter(current)
    n = len(current)
    stat = 0.0
    unseen = 0
    for key, count in cur_counts.items():
        if key in ref_props:
            expected = max(ref_props[key] * n, _EPS)
            stat += (count - expected) ** 2 / expected
        else:
            unseen += count
    for key, prop in ref_props.items():
        if key not in cur_counts:
            expected = prop * n
            stat += expected  # (0 - expected)^2 / expected
    if unseen:
        expected = max(0.001 * n, _EPS)
        stat += (unseen - expected) ** 2 / expected
    return stat
