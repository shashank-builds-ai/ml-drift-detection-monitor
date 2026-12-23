"""Windowed drift timeline: onset, streaks, sustained drift, tail merging."""

from __future__ import annotations

import csv
import json

import pytest

from ml_drift_monitor import (
    windowed_drift,
    windowed_to_json,
    windowed_to_markdown,
)
from ml_drift_monitor.cli import main


def rows(count, *, age_base=20):
    """Deterministic rows: age cycles 20..59 (or shifted), plan alternates."""
    return [
        {"age": age_base + (i % 40), "plan": "basic" if i % 2 == 0 else "pro"}
        for i in range(count)
    ]


REFERENCE = rows(400)
STABLE = rows(200)
DRIFTED = rows(200, age_base=60)  # every age shifted +40: unambiguous drift


def test_timeline_finds_onset_streak_and_sustained_drift():
    report = windowed_drift(
        REFERENCE, STABLE + DRIFTED + DRIFTED, window_size=200
    )
    assert report.verdicts == ["stable", "drift", "drift"]
    assert report.overall_verdict == "drift"
    assert report.first_warning_window == 1
    assert report.first_drift_window == 1
    assert report.drift_window_count == 2
    assert report.longest_drift_streak == 2
    assert report.sustained_drift is True
    assert report.feature_alert_counts == {"age": 2, "plan": 0}
    assert report.feature_worst_severity["age"] == "alert"
    assert [(w.start_row, w.end_row) for w in report.windows] == [
        (0, 200), (200, 400), (400, 600),
    ]


def test_single_drift_window_is_a_blip_not_sustained():
    report = windowed_drift(
        REFERENCE, STABLE + DRIFTED + STABLE, window_size=200
    )
    assert report.verdicts == ["stable", "drift", "stable"]
    assert report.longest_drift_streak == 1
    assert report.sustained_drift is False
    # ...but the overall verdict still reports the drifted window.
    assert report.overall_verdict == "drift"
    # A stricter/looser sustained threshold is the caller's choice.
    strict = windowed_drift(
        REFERENCE, DRIFTED + DRIFTED, window_size=200, sustained_windows=3
    )
    assert strict.longest_drift_streak == 2
    assert strict.sustained_drift is False


def test_all_stable_timeline_has_no_onset():
    report = windowed_drift(REFERENCE, STABLE + STABLE, window_size=200)
    assert report.verdicts == ["stable", "stable"]
    assert report.overall_verdict == "stable"
    assert report.first_warning_window is None
    assert report.first_drift_window is None
    assert report.sustained_drift is False
    assert report.feature_alert_counts == {"age": 0, "plan": 0}


def test_trailing_partial_window_merges_into_previous():
    current = rows(450)
    report = windowed_drift(REFERENCE, current, window_size=200)
    # 50-row tail is below the default minimum (100): merged, not judged alone.
    assert [(w.start_row, w.end_row, w.rows) for w in report.windows] == [
        (0, 200, 200), (200, 450, 250),
    ]
    # A caller who wants the tail judged can lower the minimum.
    unmerged = windowed_drift(
        REFERENCE, current, window_size=200, min_window_rows=50
    )
    assert [w.rows for w in unmerged.windows] == [200, 200, 50]


def test_current_smaller_than_one_window_is_single_window():
    report = windowed_drift(REFERENCE, DRIFTED[:80], window_size=200)
    assert len(report.windows) == 1
    assert report.windows[0].rows == 80
    assert report.verdicts == ["drift"]
    assert report.first_drift_window == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"window_size": -5},
        {"window_size": 200.5},
        {"window_size": True},
        {"window_size": 200, "sustained_windows": 0},
        {"window_size": 200, "min_window_rows": 0},
        {"window_size": 200, "min_window_rows": 201},
    ],
)
def test_invalid_window_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        windowed_drift(REFERENCE, STABLE, **kwargs)


def test_empty_reference_or_current_raise():
    with pytest.raises(ValueError, match="reference"):
        windowed_drift([], STABLE, window_size=200)
    with pytest.raises(ValueError, match="current"):
        windowed_drift(REFERENCE, [], window_size=200)


def test_dict_json_and_markdown_renderers_agree():
    report = windowed_drift(REFERENCE, STABLE + DRIFTED, window_size=200)
    data = report.to_dict()
    assert data["window_count"] == 2
    assert data["verdicts"] == ["stable", "drift"]
    assert data["first_drift_window"] == 1
    assert data["sustained_drift"] is False
    assert data["windows"][1]["drifted_features"] == ["age"]
    assert json.loads(windowed_to_json(report)) == data

    markdown = windowed_to_markdown(report)
    assert "Overall: drift" in markdown
    assert "First drift window: 1" in markdown
    assert "Sustained drift (>=2 consecutive): no" in markdown
    assert "| 1 | 200–399 (200) |" in markdown


def _write_csv(path, data):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["age", "plan"])
        writer.writeheader()
        writer.writerows(data)


def test_cli_windowed_compare_json_and_fail_on_drift(tmp_path, capsys):
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"
    _write_csv(reference, REFERENCE)
    _write_csv(current, STABLE + DRIFTED + DRIFTED)

    code = main([
        "compare", str(reference), str(current),
        "--window-size", "200", "--format", "json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdicts"] == ["stable", "drift", "drift"]
    assert payload["sustained_drift"] is True

    # CI gate: any drifted window exits 2.
    code = main([
        "compare", str(reference), str(current),
        "--window-size", "200", "--fail-on-drift",
    ])
    assert code == 2
    assert "Windowed drift report" in capsys.readouterr().out

    # Invalid window size is a clean error, not a traceback.
    code = main([
        "compare", str(reference), str(current), "--window-size", "0",
    ])
    assert code == 2
    assert "window_size" in capsys.readouterr().err
