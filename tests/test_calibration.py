"""Calibration: the mapping keeps the ranking, and the metrics behave as expected."""

from __future__ import annotations

import numpy as np
import pytest

from retention.calibration import (
    Calibrator,
    calibration_metrics,
    calibration_table,
    compare_methods,
)


@pytest.fixture
def overconfident():
    rng = np.random.default_rng(7)
    true_p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < true_p).astype(int)
    logit = np.log(true_p / (1 - true_p))
    too_extreme = 1 / (1 + np.exp(-2.5 * logit))  # predictions pushed towards 0 and 1
    return y, true_p, too_extreme


def test_well_calibrated_scores_have_slope_one(overconfident):
    y, true_p, _ = overconfident
    m = calibration_metrics(y, true_p)
    assert m["slope"] == pytest.approx(1, abs=0.1)
    assert m["intercept"] == pytest.approx(0, abs=0.1)


def test_overconfident_scores_have_slope_below_one(overconfident):
    y, _, extreme = overconfident
    assert calibration_metrics(y, extreme)["slope"] == pytest.approx(0.4, abs=0.1)


@pytest.mark.parametrize("method", ["none", "platt", "isotonic"])
def test_calibrators_keep_the_order(overconfident, method):
    y, _, extreme = overconfident
    p = Calibrator(method).fit(extreme, y).predict(np.sort(extreme))
    assert np.all(np.diff(p) >= -1e-12)


def test_platt_fixes_overconfidence(overconfident):
    y, _, extreme = overconfident
    p = Calibrator("platt").fit(extreme, y).predict(extreme)
    assert calibration_metrics(y, p)["slope"] == pytest.approx(1, abs=0.1)


def test_method_comparison_prefers_a_correction(overconfident):
    y, _, extreme = overconfident
    groups = np.repeat(np.arange(10), 400)
    table, best = compare_methods(extreme, y, groups)
    assert best in ("platt", "isotonic")
    assert set(table["method"]) == {"none", "platt", "isotonic"}


def test_calibration_table_covers_every_student(overconfident):
    y, true_p, _ = overconfident
    table = calibration_table(y, true_p)
    assert table["n"].sum() == len(y)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        Calibrator("magic").fit(np.array([0.1, 0.9]), np.array([0, 1]))
