import json
import math

import pytest

from ml_drift_monitor import compare_datasets, to_json, to_markdown
from ml_drift_monitor import sample
from ml_drift_monitor.cli import main, read_csv
from ml_drift_monitor.monitor import Thresholds


def test_stable_sample_is_stable():
    ref = sample.generate(800, seed=1)
    cur = sample.generate(800, seed=2)
    report = compare_datasets(ref, cur)
    assert report.verdict == "stable"
    assert report.drifted_features == []


def test_injected_drift_is_caught():
    ref = sample.generate(800, seed=1)
    cur = sample.generate(800, seed=3, drift=True)
    report = compare_datasets(ref, cur)
    assert report.verdict == "drift"
    assert "age" in report.drifted_features
    assert "income" in report.drifted_features


def test_new_category_flagged():
    ref = sample.generate(800, seed=1)
    cur = sample.generate(800, seed=3, drift=True)
    region = next(f for f in report_features(ref, cur) if f.name == "region")
    assert any("central" in note for note in region.notes)


def report_features(ref, cur):
    return compare_datasets(ref, cur).features


def test_missing_column_is_schema_issue():
    ref = [{"a": 1, "b": 2}] * 10
    cur = [{"a": 1}] * 10
    report = compare_datasets(ref, cur)
    assert any("'b' missing" in issue for issue in report.schema_issues)
    assert report.verdict in ("warning", "drift")


def test_new_column_is_schema_issue():
    ref = [{"a": 1}] * 10
    cur = [{"a": 1, "c": 3}] * 10
    report = compare_datasets(ref, cur)
    assert any("'c' is new" in issue for issue in report.schema_issues)


def test_type_change_flagged():
    ref = [{"a": float(i)} for i in range(50)]
    cur = [{"a": "oops"} for _ in range(50)]
    report = compare_datasets(ref, cur)
    assert any("changed type" in issue for issue in report.schema_issues)


def test_missing_rate_spike_alerts():
    ref = [{"a": float(i)} for i in range(100)]
    cur = [{"a": None if i < 40 else float(i)} for i in range(100)]
    report = compare_datasets(ref, cur)
    feature = report.features[0]
    assert feature.severity == "alert"
    assert any("missing rate" in note for note in feature.notes)


def test_categorical_shift_alerts():
    ref = [{"plan": "basic"}] * 90 + [{"plan": "premium"}] * 10
    cur = [{"plan": "basic"}] * 10 + [{"plan": "premium"}] * 90
    report = compare_datasets(ref, cur)
    assert report.features[0].severity == "alert"
    assert report.features[0].metrics["jensen_shannon"] > 0.15


def test_custom_thresholds_can_relax():
    ref = sample.generate(500, seed=1)
    cur = sample.generate(500, seed=3, drift=True)
    lax = Thresholds(psi_alert=99, ks_alert=99, js_alert=99,
                     missing_alert=99, mean_shift_alert=99,
                     psi_warn=99, ks_warn=99, js_warn=99,
                     missing_warn=99, mean_shift_warn=99)
    report = compare_datasets(ref, cur, lax)
    assert report.drifted_features == []


def test_report_json_round_trips():
    report = compare_datasets(sample.generate(200, seed=1),
                              sample.generate(200, seed=3, drift=True))
    data = json.loads(to_json(report))
    assert data["verdict"] == "drift"
    assert data["reference_rows"] == 200
    assert {f["name"] for f in data["features"]} >= {"age", "plan"}


def test_markdown_report_shape():
    report = compare_datasets(sample.generate(200, seed=1),
                              sample.generate(200, seed=3, drift=True))
    md = to_markdown(report)
    assert "Verdict: drift" in md
    assert "| age | numeric |" in md


def test_sample_generator_is_seeded():
    assert sample.generate(50, seed=7) == sample.generate(50, seed=7)
    assert sample.generate(50, seed=7) != sample.generate(50, seed=8)


def test_cli_demo_runs(capsys):
    assert main(["demo", "--rows", "1000"]) == 0
    out = capsys.readouterr().out
    assert "Synthetic demo data" in out
    assert "Verdict: stable" in out
    assert "Verdict: drift" in out


def test_cli_compare_csv_and_fail_on_drift(tmp_path, capsys):
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    ref.write_text("age,plan\n" + "\n".join("40,basic" for _ in range(100)))
    cur.write_text("age,plan\n" + "\n".join("25,premium" for _ in range(100)))
    assert main(["compare", str(ref), str(cur), "--fail-on-drift"]) == 2
    assert "Verdict: drift" in capsys.readouterr().out


def test_cli_compare_json_out(tmp_path):
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    out = tmp_path / "report.json"
    rows = "\n".join(f"{30 + i % 5},basic" for i in range(100))
    ref.write_text("age,plan\n" + rows)
    cur.write_text("age,plan\n" + rows)
    assert main(["compare", str(ref), str(cur),
                 "--format", "json", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "stable"


def test_read_csv_coerces_types(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b,c,d\n1,2.5,text,\n")
    assert read_csv(str(path)) == [{"a": 1, "b": 2.5, "c": "text", "d": None}]


def test_empty_current_does_not_crash():
    report = compare_datasets(sample.generate(100, seed=1), [])
    assert report.current_rows == 0
    assert report.schema_issues  # every column missing


def test_features_sorted_worst_first():
    report = compare_datasets(sample.generate(500, seed=1),
                              sample.generate(500, seed=3, drift=True))
    assert report.features[0].severity == "alert"
    assert report.features[-1].severity in ("ok", "warn")


def test_vanished_category_noted():
    ref = [{"r": "north"}] * 50 + [{"r": "south"}] * 50
    cur = [{"r": "north"}] * 100
    report = compare_datasets(ref, cur)
    assert any("vanished" in n for n in report.features[0].notes)


def test_numeric_metrics_present():
    report = compare_datasets(sample.generate(300, seed=1),
                              sample.generate(300, seed=2))
    age = next(f for f in report.features if f.name == "age")
    assert {"psi", "ks", "mean_reference", "mean_current"} <= set(age.metrics)


def test_thresholds_reject_inverted_pair():
    with pytest.raises(ValueError, match="psi_warn.*must not exceed"):
        Thresholds(psi_warn=0.3, psi_alert=0.25)


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf, "0.1", True])
def test_thresholds_reject_invalid_values(bad):
    with pytest.raises(ValueError, match="ks_warn"):
        Thresholds(ks_warn=bad)


def test_thresholds_allow_equal_warn_and_alert():
    thresholds = Thresholds(psi_warn=0.2, psi_alert=0.2)
    assert thresholds.psi_warn == thresholds.psi_alert == 0.2
