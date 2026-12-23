"""Windowed drift timeline: when did it drift, and did it stay drifted?

A single reference-vs-current comparison answers "has this batch
drifted?" but not the two questions an on-call actually asks next:
*when* did it start, and was it a one-off blip or a sustained shift?
``windowed_drift`` splits the current rows -- in the order given, so
pass them time-ordered -- into consecutive windows, compares each
window against the same reference, and summarises the timeline:
per-window verdicts, the first drift/warning window, the longest
consecutive drift streak, whether drift was sustained
(``sustained_windows`` or more windows in a row), and per-feature
alert counts / worst severity across windows.

A trailing partial window smaller than ``min_window_rows`` (default:
half the window size) is merged into the previous window instead of
being judged alone -- PSI/KS on a handful of rows is noise, and a
noisy final window would flip the verdict on sample size, not drift.
The merged window can therefore exceed ``window_size``; its actual
row span is always reported. A current batch smaller than one window
is a single window, however small.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .monitor import SEVERITY_ORDER, DriftReport, Row, Thresholds, compare_datasets

_VERDICT_ORDER = {"stable": 0, "warning": 1, "drift": 2}


@dataclass(frozen=True)
class WindowResult:
    """One window's comparison against the reference."""

    index: int
    start_row: int  # inclusive offset into the current rows
    end_row: int  # exclusive
    report: DriftReport

    @property
    def rows(self) -> int:
        return self.end_row - self.start_row

    @property
    def verdict(self) -> str:
        return self.report.verdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_row": self.start_row,
            "end_row": self.end_row,
            "rows": self.rows,
            "verdict": self.verdict,
            "drifted_features": self.report.drifted_features,
            "schema_issues": list(self.report.schema_issues),
            "features": [f.to_dict() for f in self.report.features],
        }


@dataclass(frozen=True)
class WindowedDriftReport:
    reference_rows: int
    current_rows: int
    window_size: int
    sustained_windows: int
    windows: tuple[WindowResult, ...]

    @property
    def verdicts(self) -> list[str]:
        return [window.verdict for window in self.windows]

    @property
    def overall_verdict(self) -> str:
        """Worst window verdict: one drifted window drifts the timeline."""
        worst = max((_VERDICT_ORDER[v] for v in self.verdicts), default=0)
        return {0: "stable", 1: "warning", 2: "drift"}[worst]

    @property
    def first_warning_window(self) -> int | None:
        """First window that is not stable (warning or drift), if any."""
        for window in self.windows:
            if window.verdict != "stable":
                return window.index
        return None

    @property
    def first_drift_window(self) -> int | None:
        for window in self.windows:
            if window.verdict == "drift":
                return window.index
        return None

    @property
    def drift_window_count(self) -> int:
        return sum(1 for v in self.verdicts if v == "drift")

    @property
    def longest_drift_streak(self) -> int:
        longest = current = 0
        for verdict in self.verdicts:
            current = current + 1 if verdict == "drift" else 0
            longest = max(longest, current)
        return longest

    @property
    def sustained_drift(self) -> bool:
        """True when drift persisted for ``sustained_windows`` in a row.

        A single drifted window can be a bad batch; consecutive drifted
        windows are a distribution that moved and stayed moved -- the
        distinction worth paging on.
        """
        return self.longest_drift_streak >= self.sustained_windows

    @property
    def feature_alert_counts(self) -> dict[str, int]:
        """Windows in which each feature was at alert severity."""
        counts: dict[str, int] = {}
        for window in self.windows:
            for feature in window.report.features:
                counts.setdefault(feature.name, 0)
                if feature.severity == "alert":
                    counts[feature.name] += 1
        return counts

    @property
    def feature_worst_severity(self) -> dict[str, str]:
        worst: dict[str, str] = {}
        for window in self.windows:
            for feature in window.report.features:
                current = worst.get(feature.name, "ok")
                if SEVERITY_ORDER[feature.severity] > SEVERITY_ORDER[current]:
                    worst[feature.name] = feature.severity
                else:
                    worst.setdefault(feature.name, current)
        return worst

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "window_size": self.window_size,
            "window_count": len(self.windows),
            "overall_verdict": self.overall_verdict,
            "verdicts": self.verdicts,
            "first_warning_window": self.first_warning_window,
            "first_drift_window": self.first_drift_window,
            "drift_window_count": self.drift_window_count,
            "longest_drift_streak": self.longest_drift_streak,
            "sustained_windows": self.sustained_windows,
            "sustained_drift": self.sustained_drift,
            "feature_alert_counts": self.feature_alert_counts,
            "feature_worst_severity": self.feature_worst_severity,
            "windows": [window.to_dict() for window in self.windows],
        }


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def windowed_drift(
    reference: list[Row],
    current: list[Row],
    *,
    window_size: int,
    thresholds: Thresholds | None = None,
    min_window_rows: int | None = None,
    sustained_windows: int = 2,
) -> WindowedDriftReport:
    """Compare consecutive windows of ``current`` against ``reference``.

    Rows are windowed in the order given -- sort by event time first
    if the timeline is to mean anything. See the module docstring for
    the trailing-partial-window rule.
    """
    _positive_int(window_size, "window_size")
    _positive_int(sustained_windows, "sustained_windows")
    if not reference:
        raise ValueError("reference must contain at least one row")
    if not current:
        raise ValueError("current must contain at least one row")
    if min_window_rows is None:
        min_window_rows = max(1, window_size // 2)
    _positive_int(min_window_rows, "min_window_rows")
    if min_window_rows > window_size:
        raise ValueError(
            f"min_window_rows ({min_window_rows}) must not exceed "
            f"window_size ({window_size})"
        )

    spans: list[tuple[int, int]] = [
        (start, min(start + window_size, len(current)))
        for start in range(0, len(current), window_size)
    ]
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_window_rows:
        # Merge the noisy tail into the previous window.
        spans[-2] = (spans[-2][0], spans[-1][1])
        spans.pop()

    windows = tuple(
        WindowResult(
            index=index,
            start_row=start,
            end_row=end,
            report=compare_datasets(reference, current[start:end], thresholds),
        )
        for index, (start, end) in enumerate(spans)
    )
    return WindowedDriftReport(
        reference_rows=len(reference),
        current_rows=len(current),
        window_size=window_size,
        sustained_windows=sustained_windows,
        windows=windows,
    )
