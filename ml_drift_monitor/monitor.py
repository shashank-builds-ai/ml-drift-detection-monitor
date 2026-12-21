"""Reference-vs-current drift comparison with threshold alerting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import stats

Row = dict[str, Any]

SEVERITY_ORDER = {"ok": 0, "warn": 1, "alert": 2}


@dataclass(frozen=True)
class Thresholds:
    """Warn/alert cut-offs per signal. Defaults follow common PSI practice."""

    psi_warn: float = 0.1
    psi_alert: float = 0.25
    ks_warn: float = 0.1
    ks_alert: float = 0.2
    js_warn: float = 0.05
    js_alert: float = 0.15
    missing_warn: float = 0.05   # absolute missing-rate increase
    missing_alert: float = 0.15
    mean_shift_warn: float = 0.5   # in reference standard deviations
    mean_shift_alert: float = 1.0

    def __post_init__(self) -> None:
        # A NaN or inverted cut-off would otherwise fail every severity
        # comparison silently and report drifted features as "ok".
        pairs = (
            ("psi", self.psi_warn, self.psi_alert),
            ("ks", self.ks_warn, self.ks_alert),
            ("js", self.js_warn, self.js_alert),
            ("missing", self.missing_warn, self.missing_alert),
            ("mean_shift", self.mean_shift_warn, self.mean_shift_alert),
        )
        for name, warn, alert in pairs:
            for label, value in (("warn", warn), ("alert", alert)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"{name}_{label} must be a number, got {value!r}"
                    )
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"{name}_{label} must be finite and non-negative, "
                        f"got {value!r}"
                    )
            if warn > alert:
                raise ValueError(
                    f"{name}_warn ({warn}) must not exceed "
                    f"{name}_alert ({alert})"
                )


@dataclass
class FeatureDrift:
    name: str
    kind: str  # "numeric" | "categorical"
    severity: str = "ok"
    metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # Categorical features only: per-category share movement, largest first.
    category_breakdown: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "severity": self.severity,
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
            "notes": list(self.notes),
        }
        if self.category_breakdown:
            data["category_breakdown"] = self.category_breakdown
        return data


@dataclass
class DriftReport:
    reference_rows: int
    current_rows: int
    features: list[FeatureDrift] = field(default_factory=list)
    schema_issues: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        worst = max(
            (SEVERITY_ORDER[f.severity] for f in self.features), default=0
        )
        if self.schema_issues:
            worst = max(worst, 1)
        return {0: "stable", 1: "warning", 2: "drift"}[worst]

    @property
    def drifted_features(self) -> list[str]:
        return [f.name for f in self.features if f.severity == "alert"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "verdict": self.verdict,
            "drifted_features": self.drifted_features,
            "schema_issues": list(self.schema_issues),
            "features": [f.to_dict() for f in self.features],
        }


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _columns(rows: list[Row]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        for key in row:
            if key not in seen:
                seen.append(key)
    return seen


def _severity(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


def _worst(*severities: str) -> str:
    return max(severities, key=lambda s: SEVERITY_ORDER[s])


def compare_datasets(
    reference: list[Row],
    current: list[Row],
    thresholds: Thresholds | None = None,
) -> DriftReport:
    """Compare a current batch against a reference batch, feature by feature."""
    t = thresholds or Thresholds()
    report = DriftReport(reference_rows=len(reference), current_rows=len(current))

    ref_cols = _columns(reference)
    cur_cols = _columns(current)
    for col in ref_cols:
        if col not in cur_cols:
            report.schema_issues.append(f"column '{col}' missing in current data")
    for col in cur_cols:
        if col not in ref_cols:
            report.schema_issues.append(f"column '{col}' is new in current data")

    for col in ref_cols:
        if col not in cur_cols:
            continue
        ref_vals = [row.get(col) for row in reference]
        cur_vals = [row.get(col) for row in current]
        ref_present = [v for v in ref_vals if not _is_missing(v)]
        cur_present = [v for v in cur_vals if not _is_missing(v)]

        ref_missing = 1 - len(ref_present) / max(len(ref_vals), 1)
        cur_missing = 1 - len(cur_present) / max(len(cur_vals), 1)
        missing_delta = cur_missing - ref_missing

        numeric = bool(ref_present) and all(_is_number(v) for v in ref_present)
        if numeric and cur_present and not all(_is_number(v) for v in cur_present):
            report.schema_issues.append(
                f"column '{col}' changed type: numeric in reference, "
                "non-numeric values in current"
            )
            cur_present = [v for v in cur_present if _is_number(v)]

        feature = FeatureDrift(name=col, kind="numeric" if numeric else "categorical")
        feature.metrics["missing_rate_reference"] = ref_missing
        feature.metrics["missing_rate_current"] = cur_missing
        severities = [_severity(missing_delta, t.missing_warn, t.missing_alert)]
        if missing_delta >= t.missing_warn:
            feature.notes.append(
                f"missing rate rose {ref_missing:.1%} -> {cur_missing:.1%}"
            )

        if numeric and ref_present and cur_present:
            ref_f = [float(v) for v in ref_present]
            cur_f = [float(v) for v in cur_present]
            psi = stats.population_stability_index(ref_f, cur_f)
            ks = stats.ks_statistic(ref_f, cur_f)
            ref_mean, ref_std = stats.mean(ref_f), stats.stdev(ref_f)
            cur_mean = stats.mean(cur_f)
            mean_shift = abs(cur_mean - ref_mean) / ref_std if ref_std else 0.0
            feature.metrics.update(
                psi=psi, ks=ks, mean_reference=ref_mean,
                mean_current=cur_mean, mean_shift_std=mean_shift,
            )
            severities += [
                _severity(psi, t.psi_warn, t.psi_alert),
                _severity(ks, t.ks_warn, t.ks_alert),
                _severity(mean_shift, t.mean_shift_warn, t.mean_shift_alert),
            ]
            if psi >= t.psi_warn:
                feature.notes.append(f"PSI {psi:.3f}")
            if ks >= t.ks_warn:
                feature.notes.append(f"KS {ks:.3f}")
        elif ref_present and cur_present:
            js = stats.jensen_shannon(ref_present, cur_present)
            chi2 = stats.chi_square(ref_present, cur_present)
            dof = stats.chi_square_dof(ref_present, cur_present)
            breakdown = stats.category_breakdown(ref_present, cur_present)
            new_cats = sorted({str(v) for v in cur_present} - {str(v) for v in ref_present})
            gone_cats = sorted({str(v) for v in ref_present} - {str(v) for v in cur_present})
            feature.metrics.update(
                jensen_shannon=js,
                chi_square=chi2,
                chi_square_dof=float(dof),
                chi_square_p_value=(
                    stats.chi_square_p_value(chi2, dof) if dof >= 1 else 1.0
                ),
                total_variation=stats.total_variation_distance(
                    ref_present, cur_present
                ),
                cramers_v=stats.cramers_v(ref_present, cur_present),
            )
            feature.category_breakdown = [row.to_dict() for row in breakdown]
            if breakdown and abs(breakdown[0].delta) >= 0.05:
                top = breakdown[0]
                feature.notes.append(
                    f"largest category shift: '{top.category}' "
                    f"{top.reference_share:.1%} -> {top.current_share:.1%} "
                    f"({top.delta * 100:+.1f} pts)"
                )
            severities.append(_severity(js, t.js_warn, t.js_alert))
            if new_cats:
                feature.notes.append(f"new categories: {', '.join(new_cats)}")
                severities.append("warn")
            if gone_cats:
                feature.notes.append(f"vanished categories: {', '.join(gone_cats)}")
            if js >= t.js_warn:
                feature.notes.append(f"JS divergence {js:.3f}")

        feature.severity = _worst(*severities)
        report.features.append(feature)

    report.features.sort(
        key=lambda f: (-SEVERITY_ORDER[f.severity], f.name)
    )
    return report
