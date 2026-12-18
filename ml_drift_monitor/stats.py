"""Distribution statistics implemented from scratch (standard library only).

Nothing here depends on scipy/numpy: PSI, the two-sample Kolmogorov-Smirnov
statistic, Jensen-Shannon divergence, and the chi-square statistic are all
computed directly so the monitor runs anywhere Python does.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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


# -- categorical drift detail -------------------------------------------------
# Jensen-Shannon and chi-square say *that* a categorical feature moved; the
# helpers below say *which* categories moved, by how much in plain share
# terms (total variation), how large the effect is relative to sample size
# (Cramer's V analogue), and how surprising the chi-square statistic is
# under no drift (p-value via the regularized incomplete gamma function).


@dataclass(frozen=True)
class CategoryShare:
    """One category's share in reference vs current, with its drift detail."""

    category: str
    reference_count: int
    current_count: int
    reference_share: float
    current_share: float
    chi_square_contribution: float

    @property
    def delta(self) -> float:
        """Current share minus reference share (in share points, -1..1)."""
        return self.current_share - self.reference_share

    @property
    def status(self) -> str:
        if self.reference_count == 0:
            return "new"
        if self.current_count == 0:
            return "vanished"
        return "present"

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "status": self.status,
            "reference_count": self.reference_count,
            "current_count": self.current_count,
            "reference_share": round(self.reference_share, 6),
            "current_share": round(self.current_share, 6),
            "delta": round(self.delta, 6),
            "chi_square_contribution": round(self.chi_square_contribution, 6),
        }


def category_breakdown(
    reference: Sequence[object], current: Sequence[object]
) -> list[CategoryShare]:
    """Per-category shares sorted by absolute share movement, largest first.

    Unseen categories (present only in ``current``) get an expected share
    floor of 0.1% for their chi-square contribution, matching the pooling
    floor in :func:`chi_square`; with several unseen categories the
    individual contributions are diagnostics and need not sum exactly to
    the pooled statistic.
    """
    if not reference or not current:
        return []
    ref_counts = Counter(reference)
    cur_counts = Counter(current)
    n_ref, n_cur = len(reference), len(current)
    rows = []
    for key in set(ref_counts) | set(cur_counts):
        ref_share = ref_counts.get(key, 0) / n_ref
        cur_count = cur_counts.get(key, 0)
        expected_share = ref_share if ref_share > 0 else 0.001
        expected = max(expected_share * n_cur, _EPS)
        rows.append(
            CategoryShare(
                category=str(key),
                reference_count=ref_counts.get(key, 0),
                current_count=cur_count,
                reference_share=ref_share,
                current_share=cur_count / n_cur,
                chi_square_contribution=(cur_count - expected) ** 2 / expected,
            )
        )
    rows.sort(key=lambda row: (-abs(row.delta), row.category))
    return rows


def total_variation_distance(
    reference: Sequence[object], current: Sequence[object]
) -> float:
    """Total variation distance between two categorical samples, in [0, 1].

    Half the summed absolute share differences: interpretable as the share
    of current rows that would have to change category to match reference.
    """
    if not reference or not current:
        return 0.0
    p = proportions(reference)
    q = proportions(current)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def _chi_square_categories(
    reference: Sequence[object], current: Sequence[object]
) -> int:
    """Category count behind :func:`chi_square` (unseen pooled as one)."""
    ref_keys = set(reference)
    unseen = any(value not in ref_keys for value in current)
    return len(ref_keys) + (1 if unseen else 0)


def chi_square_dof(reference: Sequence[object], current: Sequence[object]) -> int:
    """Degrees of freedom for the chi-square goodness-of-fit statistic."""
    if not reference or not current:
        return 0
    return max(_chi_square_categories(reference, current) - 1, 0)


def cramers_v(reference: Sequence[object], current: Sequence[object]) -> float:
    """Effect-size analogue of Cramer's V for the chi-square statistic.

    ``sqrt(chi2 / (n_current * (k - 1)))`` capped at 1, where ``k`` counts
    reference categories plus one pooled unseen bucket. Unlike the raw
    statistic it does not grow just because the batch got bigger, so it is
    comparable across batch sizes. 0 means no movement.
    """
    if not reference or not current:
        return 0.0
    k = _chi_square_categories(reference, current)
    if k < 2:
        return 0.0
    value = math.sqrt(chi_square(reference, current) / (len(current) * (k - 1)))
    return min(value, 1.0)


def _regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x), from scratch.

    Series expansion for x < a + 1, continued fraction (modified Lentz)
    otherwise -- the standard split for numerical stability.
    """
    if x == 0.0:
        return 1.0
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        for n in range(1, 1000):
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(log_prefactor)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(log_prefactor) * h


def chi_square_p_value(statistic: float, dof: int) -> float:
    """Upper-tail p-value P(X >= statistic) for a chi-square with ``dof``.

    Small values mean the observed category counts would be surprising if
    current really followed the reference proportions. Note the statistic
    grows with batch size, so pair this with :func:`cramers_v` before
    calling a large batch "drifted" on significance alone.
    """
    if dof < 1:
        raise ValueError("dof must be at least 1")
    if not math.isfinite(statistic) or statistic < 0:
        raise ValueError("statistic must be a finite, non-negative number")
    if statistic == 0.0:
        return 1.0
    return min(max(_regularized_gamma_q(dof / 2.0, statistic / 2.0), 0.0), 1.0)
