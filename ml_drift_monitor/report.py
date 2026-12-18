"""Render a DriftReport as JSON or Markdown."""

from __future__ import annotations

import json

from .monitor import DriftReport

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
