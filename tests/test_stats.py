"""Statistical helpers, checked against known values and against each other."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from retention.stats import bootstrap, delong_ci, delong_test, wilson_ci


@pytest.fixture
def scored():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 800)
    a = y + rng.normal(0, 1.0, 800)  # informative
    b = y + rng.normal(0, 1.5, 800)  # less informative
    return y, a, b


def test_delong_auc_matches_scikit_learn(scored):
    y, a, _ = scored
    auc, lo, hi = delong_ci(y, a)
    assert auc == pytest.approx(roc_auc_score(y, a))
    assert lo < auc < hi


def test_delong_detects_a_real_difference(scored):
    y, a, b = scored
    result = delong_test(y, a, b)
    assert result.difference > 0
    assert result.p_value < 0.01


def test_delong_of_identical_scores_is_null(scored):
    y, a, _ = scored
    result = delong_test(y, a, a + 0.0)
    assert result.difference == pytest.approx(0)
    assert result.p_value == pytest.approx(1.0)


def test_delong_and_bootstrap_agree_on_the_standard_error(scored):
    y, a, _ = scored
    auc, lo, hi = delong_ci(y, a)
    boot = bootstrap(lambda i: {"auc": roc_auc_score(y[i], a[i])}, len(y), n_boot=400)
    assert boot["se"].iloc[0] == pytest.approx((hi - lo) / (2 * 1.96), rel=0.25)


def test_bootstrap_interval_contains_the_estimate():
    x = np.arange(100.0)
    out = bootstrap(lambda i: {"mean": x[i].mean()}, len(x), n_boot=200).iloc[0]
    assert out["ci_low"] < out["estimate"] < out["ci_high"]
    assert out["estimate"] == pytest.approx(49.5)


def test_stratified_bootstrap_keeps_stratum_sizes():
    strata = np.array([0] * 30 + [1] * 70)
    out = bootstrap(lambda i: {"share": (strata[i] == 1).mean()}, 100, strata=strata, n_boot=50)
    assert out.loc[0, "se"] == pytest.approx(0)


def test_wilson_interval_known_value():
    lo, hi = wilson_ci(10, 50)  # p = 0.2
    assert lo == pytest.approx(0.1124, abs=1e-3)
    assert hi == pytest.approx(0.3304, abs=1e-3)
