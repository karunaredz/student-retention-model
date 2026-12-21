"""Model helpers: splitting, flagging and evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from retention.config import MODEL_FEATURES, TARGET
from retention.model import (
    calibration_table,
    candidate_models,
    cross_validate,
    evaluate,
    flag_students,
    group_thresholds,
    time_split,
)


def test_time_split_keeps_the_test_presentation_apart(features):
    train, test = time_split(features, "2014J")
    assert set(test["code_presentation"]) == {"2014J"}
    assert "2014J" not in set(train["code_presentation"])
    assert len(train) + len(test) == len(features)


def test_time_split_fails_for_a_missing_presentation(features):
    with pytest.raises(ValueError):
        time_split(features, "2099J")


def test_flags_the_top_share_overall():
    scores = np.arange(100) / 100
    flags = flag_students(scores, capacity=0.2)
    assert flags.sum() == 20
    assert flags[-20:].all()


def test_flags_the_top_share_within_each_group():
    # Group A has much higher scores, but each group still gets its own 20%.
    scores = np.concatenate([np.linspace(0.6, 0.9, 50), np.linspace(0.0, 0.3, 50)])
    groups = np.array(["A"] * 50 + ["B"] * 50)
    flags = flag_students(scores, capacity=0.2, groups=groups)
    assert flags[:50].sum() == 10
    assert flags[50:].sum() == 10
    assert flag_students(scores, capacity=0.2)[50:].sum() == 0  # overall: B gets none
    assert set(group_thresholds(scores, groups)) == {"A", "B"}


def test_evaluate_on_a_hand_worked_example():
    y = np.array([1, 1, 0, 0, 1])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.7])
    flags = np.array([True, False, True, False, False])
    ev = evaluate(y, scores, flags)
    assert ev.precision_at_capacity == pytest.approx(0.5)
    assert ev.recall_at_capacity == pytest.approx(1 / 3)
    assert ev.flagged_share == pytest.approx(0.4)
    assert ev.base_rate == pytest.approx(0.6)


def test_models_train_and_beat_the_baseline(features):
    train, test = time_split(features, "2014J")
    aucs = {}
    for name, model in candidate_models().items():
        model.fit(train[MODEL_FEATURES], train[TARGET])
        scores = model.predict_proba(test[MODEL_FEATURES])[:, 1]
        assert ((scores >= 0) & (scores <= 1)).all()
        aucs[name] = evaluate(test[TARGET], scores, flag_students(scores)).auc
    assert aucs["baseline"] == pytest.approx(0.5)
    assert aucs["logistic_regression"] > 0.6


def test_model_handles_an_unseen_module(features):
    model = candidate_models()["logistic_regression"]
    model.fit(features[MODEL_FEATURES], features[TARGET])
    new = features.head(3).copy()
    new["code_module"] = "ZZZ"
    assert model.predict_proba(new[MODEL_FEATURES]).shape == (3, 2)


def test_cross_validation_reports_each_model(features):
    train, _ = time_split(features, "2014J")
    cv = cross_validate(candidate_models(), train)
    assert list(cv["model"]) == ["baseline", "logistic_regression", "gradient_boosting"]
    assert cv["cv_auc_mean"].between(0, 1).all()


def test_calibration_table_covers_every_student():
    rng = np.random.default_rng(1)
    scores = rng.random(500)
    y = (rng.random(500) < scores).astype(int)
    table = calibration_table(y, scores)
    assert table["n"].sum() == 500
    assert (table["mean_predicted"] - table["observed"]).abs().max() < 0.15
