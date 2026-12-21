"""Model helpers: splitting, flagging and evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from retention import model as model_module
from retention.config import FEATURE_GROUPS, MODEL_FEATURES, TARGET
from retention.model import (
    candidate_models,
    evaluate,
    flag_students,
    group_thresholds,
    make_model,
    nested_cross_validation,
    summarise_nested,
    time_split,
    tune,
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


def test_feature_groups_cover_every_feature_once():
    grouped = [f for group in FEATURE_GROUPS.values() for f in group]
    assert sorted(grouped) == sorted(MODEL_FEATURES)


def test_model_can_use_a_subset_of_features(features):
    subset = FEATURE_GROUPS["online_activity"]
    model = make_model("gradient_boosting", subset).fit(features[subset], features[TARGET])
    assert model.predict_proba(features[subset]).shape == (len(features), 2)


def test_tuning_groups_by_presentation(features):
    train, _ = time_split(features, "2014J")
    search = tune("logistic_regression", train, folds=3)
    assert "model__alpha" in search.best_params_
    assert 0 <= search.best_score_ <= 1


def test_nested_cross_validation_reports_every_outer_fold(features, monkeypatch):
    small = {"baseline": {}, "logistic_regression": {"model__alpha": [1.0, 10.0]}}
    monkeypatch.setattr(model_module, "PARAM_GRIDS", small)
    train, _ = time_split(features, "2014J")
    nested = nested_cross_validation(train)
    assert set(nested["model"]) == set(small)
    assert nested.groupby("model")["fold"].nunique().eq(model_module.OUTER_FOLDS).all()
    summary = summarise_nested(nested).set_index("model")
    assert summary.loc["baseline", "outer_auc_mean"] == pytest.approx(0.5)
