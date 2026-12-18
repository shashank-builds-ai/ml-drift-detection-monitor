import json

import pytest

from ml_drift_monitor import (
    category_breakdown,
    chi_square_p_value,
    compare_datasets,
    cramers_v,
    to_json,
    to_markdown,
    total_variation_distance,
)
from ml_drift_monitor import stats


def test_total_variation_known_values():
    ref = ["a"] * 50 + ["b"] * 50
    assert total_variation_distance(ref, ref) == 0.0
    assert total_variation_distance(["a"] * 10, ["b"] * 10) == 1.0
    assert total_variation_distance(ref, ["a"] * 75 + ["b"] * 25) == 0.25
    assert total_variation_distance([], ["a"]) == 0.0


def test_cramers_v_bounds_and_scale():
    ref = ["a"] * 50 + ["b"] * 50
    assert cramers_v(ref, ref) == 0.0
    assert cramers_v(ref, ["a"] * 100) == 1.0
    mild = cramers_v(ref, ["a"] * 60 + ["b"] * 40)
    strong = cramers_v(ref, ["a"] * 90 + ["b"] * 10)
    assert 0.0 < mild < strong <= 1.0
    # Same proportions at 10x the batch size: same effect size.
    big = cramers_v(["a"] * 500 + ["b"] * 500, ["a"] * 600 + ["b"] * 400)
    assert abs(big - mild) < 1e-9
    assert cramers_v(["a"] * 10, ["a"] * 10) == 0.0  # single category


def test_chi_square_p_value_known_critical_values():
    assert chi_square_p_value(0.0, 3) == 1.0
    assert abs(chi_square_p_value(3.841, 1) - 0.05) < 0.001
    assert abs(chi_square_p_value(5.991, 2) - 0.05) < 0.001
    assert abs(chi_square_p_value(6.635, 1) - 0.01) < 0.001
    assert abs(chi_square_p_value(18.307, 10) - 0.05) < 0.001
    assert chi_square_p_value(200.0, 2) < 1e-40


def test_chi_square_p_value_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        chi_square_p_value(1.0, 0)
    with pytest.raises(ValueError):
        chi_square_p_value(-1.0, 2)
    with pytest.raises(ValueError):
        chi_square_p_value(float("inf"), 2)


def test_category_breakdown_sorted_by_movement():
    rows = category_breakdown(
        ["a"] * 50 + ["b"] * 30 + ["c"] * 20,
        ["a"] * 55 + ["b"] * 10 + ["c"] * 35,
    )
    assert [row.category for row in rows] == ["b", "c", "a"]
    assert rows[0].delta == pytest.approx(-0.20)
    assert rows[1].delta == pytest.approx(0.15)
    assert rows[2].delta == pytest.approx(0.05)
    assert sum(row.delta for row in rows) == pytest.approx(0.0)


def test_category_breakdown_new_and_vanished():
    rows = category_breakdown(["a"] * 50 + ["b"] * 50, ["a"] * 60 + ["c"] * 40)
    by_name = {row.category: row for row in rows}
    assert by_name["c"].status == "new"
    assert by_name["c"].reference_share == 0.0
    assert by_name["c"].chi_square_contribution > 0
    assert by_name["b"].status == "vanished"
    assert by_name["b"].current_count == 0
    assert by_name["a"].status == "present"
    assert category_breakdown([], ["a"]) == []


def test_chi_square_dof_counts_pooled_unseen():
    assert stats.chi_square_dof(["a", "b", "c"], ["a", "b"]) == 2
    assert stats.chi_square_dof(["a", "b"], ["a", "x", "y"]) == 2  # x+y pooled
    assert stats.chi_square_dof(["a"], ["a"]) == 0


def test_monitor_reports_categorical_detail():
    reference = [{"plan": "basic"}] * 70 + [{"plan": "pro"}] * 30
    current = [{"plan": "basic"}] * 40 + [{"plan": "pro"}] * 40 + [{"plan": "team"}] * 20
    report = compare_datasets(reference, current)
    plan = report.features[0]
    assert plan.kind == "categorical"
    for key in ("total_variation", "cramers_v", "chi_square_dof",
                "chi_square_p_value"):
        assert key in plan.metrics
    assert plan.metrics["total_variation"] == pytest.approx(0.30)
    assert 0.0 <= plan.metrics["chi_square_p_value"] <= 1.0
    assert plan.category_breakdown[0]["category"] == "basic"
    assert any("largest category shift: 'basic'" in n for n in plan.notes)
    payload = json.loads(to_json(report))
    assert payload["features"][0]["category_breakdown"][0]["delta"] == -0.3


def test_markdown_shows_total_variation():
    reference = [{"plan": "basic"}] * 50 + [{"plan": "pro"}] * 50
    current = [{"plan": "basic"}] * 90 + [{"plan": "pro"}] * 10
    md = to_markdown(compare_datasets(reference, current))
    assert "total_variation=0.400" in md
    assert "cramers_v=" in md
