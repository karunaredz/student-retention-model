"""Dataset shift and decision analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retention.decision import capacity_curve, net_benefit
from retention.drift import label_shift_by_module, psi


def test_psi_is_zero_for_the_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)


def test_psi_is_large_for_a_shifted_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)) > 0.25


def test_psi_handles_categories_and_missing_values():
    a = pd.Series(["A"] * 50 + ["B"] * 50)
    b = pd.Series(["A"] * 90 + ["B"] * 10)
    assert psi(a, b) > 0.25
    assert psi(pd.Series([1.0, np.nan] * 50), pd.Series([1.0, np.nan] * 50)) < 1e-6


def test_label_shift_flags_a_real_change():
    train = pd.DataFrame({"code_module": ["A"] * 1000, "at_risk": [1] * 500 + [0] * 500})
    test = pd.DataFrame({"code_module": ["A"] * 1000, "at_risk": [1] * 300 + [0] * 700})
    row = label_shift_by_module(train, test).iloc[0]
    assert row["change"] == pytest.approx(-0.2)
    assert row["significant"]
    assert row["change_ci_low"] < -0.2 < row["change_ci_high"]


def test_net_benefit_of_contacting_everyone():
    y = np.array([1, 0, 0, 1])
    dc = net_benefit(y, np.ones(4), np.array([0.25]))
    # prevalence 0.5, weight 1/3: 0.5 - 0.5 / 3
    assert dc.loc[0, "model"] == pytest.approx(0.5 - 0.5 / 3, abs=1e-4)
    assert dc.loc[0, "model"] == pytest.approx(dc.loc[0, "contact_everyone"], abs=1e-4)


def test_capacity_curve_recall_grows_with_capacity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 600)
    scores = y + rng.normal(0, 1, 600)
    modules = np.array(["A", "B", "C"] * 200)
    curve = capacity_curve(y, scores, modules, n_boot=50)
    assert curve["recall"].is_monotonic_increasing
    assert (curve["precision_low"] <= curve["precision"]).all()
