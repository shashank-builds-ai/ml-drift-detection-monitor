"""Render drift reports (single-batch and windowed) as JSON or Markdown."""

from __future__ import annotations

import json

from .monitor import DriftReport
from .windowed import WindowedDriftReport

_ICON = {"ok": "✅", "warn": "⚠️", "alert": "🚨"}
_VERDICT_ICON = {"stable": "✅", "warning": "⚠️", "drift": "🚨"}


def to_json(report: DriftReport, indent: int = 2) -> str:
    return json.dumps(report.to_dict(), indent=indent)


def to_markdown(report: DriftReport) -> str:
    lines = [
        "# Drift report",
        "",
        f"{_VERDICT_ICON[report.verdict]} **Verdict: {report.verdict}** "
        f"(reference {report.reference_rows} rows, current {report.current_rows} rows)",
        "",
    ]
    if report.schema_issues:
        lines.append("## Schema issues")
        lines += [f"- {issue}" for issue in report.schema_issues]
        lines.append("")
    lines += [
        "## Features",
        "",
        "| Feature | Type | Severity | Key metrics | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for f in report.features:
        keys = ("psi", "ks", "jensen_shannon", "total_variation",
                "cramers_v", "mean_shift_std")
        metrics = ", ".join(
            f"{k}={f.metrics[k]:.3f}" for k in keys if k in f.metrics
        ) or "—"
        notes = "; ".join(f.notes) or "—"
        lines.append(
            f"| {f.name} | {f.kind} | {_ICON[f.severity]} {f.severity} "
            f"| {metrics} | {notes} |"
        )
    lines.append("")
    return "\n".join(lines)


def windowed_to_json(report: WindowedDriftReport, indent: int = 2) -> str:
    return json.dumps(report.to_dict(), indent=indent)


def windowed_to_markdown(report: WindowedDriftReport) -> str:
    """Timeline table: one row per window, plus the sustained-drift call."""
    first = report.first_drift_window
    lines = [
        "# Windowed drift report",
        "",
        f"{_VERDICT_ICON[report.overall_verdict]} **Overall: "
        f"{report.overall_verdict}** (reference {report.reference_rows} rows, "
        f"current {report.current_rows} rows in {len(report.windows)} "
        f"window(s) of up to {report.window_size})",
        "",
        f"- First drift window: {first if first is not None else 'none'}",
        f"- Drift windows: {report.drift_window_count}/{len(report.windows)} "
        f"(longest streak {report.longest_drift_streak})",
        f"- Sustained drift (>={report.sustained_windows} consecutive): "
        f"{'yes' if report.sustained_drift else 'no'}",
        "",
        "| Window | Rows | Verdict | Drifted features |",
        "| --- | --- | --- | --- |",
    ]
    for window in report.windows:
        drifted = ", ".join(window.report.drifted_features) or "—"
        lines.append(
            f"| {window.index} | {window.start_row}–{window.end_row - 1} "
            f"({window.rows}) | {_VERDICT_ICON[window.verdict]} {window.verdict} "
            f"| {drifted} |"
        )
    lines.append("")
    return "\n".join(lines)
