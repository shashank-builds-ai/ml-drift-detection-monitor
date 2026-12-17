import math

from ml_drift_monitor import stats


def test_mean_and_stdev():
    assert stats.mean([1, 2, 3]) == 2
    assert stats.mean([]) == 0
    assert abs(stats.stdev([1, 2, 3]) - 1.0) < 1e-9
    assert stats.stdev([5]) == 0


def test_quantile_interpolates():
    assert stats.quantile([0, 10], 0.5) == 5
    assert stats.quantile([1, 2, 3, 4], 0) == 1
    assert stats.quantile([1, 2, 3, 4], 1) == 4
    assert stats.quantile([], 0.5) == 0


def test_psi_identical_is_zero():
    data = list(range(100))
    assert stats.population_stability_index(data, data) < 1e-9


def test_psi_shifted_is_large():
    ref = [float(i) for i in range(100)]
    cur = [float(i + 60) for i in range(100)]
    assert stats.population_stability_index(ref, cur) > 0.25


def test_psi_empty_is_zero():
    assert stats.population_stability_index([], [1]) == 0


def test_ks_identical_is_zero():
    assert stats.ks_statistic([1, 2, 3], [1, 2, 3]) == 0


def test_ks_disjoint_is_one():
    assert stats.ks_statistic([1, 2], [10, 20]) == 1.0


def test_ks_partial_overlap():
    d = stats.ks_statistic([1, 2, 3, 4], [3, 4, 5, 6])
    assert 0.4 < d < 0.6


def test_js_identical_is_zero():
    assert stats.jensen_shannon(["a", "b"], ["a", "b"]) < 1e-9


def test_js_disjoint_is_ln2():
    js = stats.jensen_shannon(["a"] * 10, ["b"] * 10)
    assert abs(js - math.log(2)) < 1e-6


def test_js_symmetric():
    a, b = ["a", "a", "b"], ["a", "b", "b"]
    assert abs(stats.jensen_shannon(a, b) - stats.jensen_shannon(b, a)) < 1e-12


def test_chi_square_identical_small():
    data = ["a", "b"] * 50
    assert stats.chi_square(data, data) < 1e-9


def test_chi_square_shifted_large():
    ref = ["a"] * 90 + ["b"] * 10
    cur = ["a"] * 10 + ["b"] * 90
    assert stats.chi_square(ref, cur) > 100


def test_chi_square_unseen_category_registers():
    ref = ["a"] * 100
    cur = ["a"] * 80 + ["new"] * 20
    assert stats.chi_square(ref, cur) > 50
