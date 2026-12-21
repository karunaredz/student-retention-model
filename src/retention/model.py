"""Model families, tuning by nested cross-validation, flagging and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CAPACITY,
    CATEGORICAL_FEATURES,
    INNER_FOLDS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    OUTER_FOLDS,
    SEED,
    TARGET,
)


def preprocessor(
    numeric: list[str] | None = None, categorical: list[str] | None = None
) -> ColumnTransformer:
    """Impute (with a missingness indicator), scale numbers, one-hot encode categories."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    steps = []
    if numeric:
        steps.append(
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            )
        )
    if categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    return ColumnTransformer(steps, sparse_threshold=0)


# Hyperparameter grids searched in the inner loop of nested cross-validation.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "baseline": {},
    # alpha is the L2 penalty strength (alpha = 1 / C in older scikit-learn).
    "logistic_regression": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    "gradient_boosting": {
        "model__learning_rate": [0.03, 0.1],
        "model__max_leaf_nodes": [15, 31],
        "model__min_samples_leaf": [20, 100],
        "model__l2_regularization": [0.0, 1.0],
    },
}


def make_model(name: str, features: list[str] | None = None) -> Pipeline:
    """A preprocessing and model pipeline for one model family."""
    features = MODEL_FEATURES if features is None else features
    numeric = [f for f in features if f in NUMERIC_FEATURES]
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]
    estimators = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=5000),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=SEED,
        ),
    }
    return Pipeline([("prep", preprocessor(numeric, categorical)), ("model", estimators[name])])


def candidate_models() -> dict[str, Pipeline]:
    """The model families compared, with default settings."""
    return {name: make_model(name) for name in PARAM_GRIDS}


def presentation_groups(df: pd.DataFrame) -> pd.Series:
    """One group per course presentation (module and run)."""
    return df["code_module"] + "_" + df["code_presentation"]


def time_split(df: pd.DataFrame, test_presentation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier presentations, test on a later one."""
    is_test = df["code_presentation"] == test_presentation
    if not is_test.any():
        raise ValueError(f"No rows for test presentation {test_presentation}")
    return df[~is_test].copy(), df[is_test].copy()


def tune(name: str, train: pd.DataFrame, folds: int = OUTER_FOLDS) -> GridSearchCV:
    """Choose hyperparameters by grouped cross-validation on the training data."""
    search = GridSearchCV(
        make_model(name),
        PARAM_GRIDS[name] or {"model__strategy": ["prior"]},
        scoring="roc_auc",
        cv=GroupKFold(n_splits=folds),
        refit=True,
    )
    search.fit(train[MODEL_FEATURES], train[TARGET], groups=presentation_groups(train))
    return search


def nested_cross_validation(train: pd.DataFrame) -> pd.DataFrame:
    """Estimate the performance of the whole tuning procedure without optimism.

    The outer loop holds out whole course presentations. Inside each outer
    training set, an inner grouped cross-validation chooses the hyperparameters.
    The outer score is therefore never used to choose anything (Varma and
    Simon, 2006; Cawley and Talbot, 2010).
    """
    groups = presentation_groups(train)
    outer = GroupKFold(n_splits=OUTER_FOLDS)
    rows = []
    for name in PARAM_GRIDS:
        for fold, (fit_idx, val_idx) in enumerate(outer.split(train, groups=groups)):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            search = tune(name, fit, folds=INNER_FOLDS)
            scores = search.predict_proba(val[MODEL_FEATURES])[:, 1]
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "auc": roc_auc_score(val[TARGET], scores),
                    "params": search.best_params_,
                }
            )
    return pd.DataFrame(rows)


def summarise_nested(nested: pd.DataFrame) -> pd.DataFrame:
    return (
        nested.groupby("model", sort=False)["auc"]
        .agg(outer_auc_mean="mean", outer_auc_sd="std")
        .reset_index()
        .round(3)
    )


# ---------------------------------------------------------------------
# From scores to flags
# ---------------------------------------------------------------------
def threshold_for_capacity(scores: np.ndarray, capacity: float = CAPACITY) -> float:
    """The score above which the top `capacity` share of students are flagged."""
    return float(np.quantile(scores, 1 - capacity))


def group_thresholds(
    scores: np.ndarray, groups: np.ndarray, capacity: float = CAPACITY
) -> dict[str, float]:
    """A separate threshold for each group (e.g. each module)."""
    data = pd.DataFrame({"score": scores, "group": np.asarray(groups)})
    return {
        str(g): threshold_for_capacity(d["score"].to_numpy(), capacity)
        for g, d in data.groupby("group")
    }


def flag_students(
    scores: np.ndarray, capacity: float = CAPACITY, groups: np.ndarray | None = None
) -> np.ndarray:
    """Flag the top `capacity` share of students by risk.

    With `groups` (for example the module), the top share is taken WITHIN each
    group, so every module's support team gets its own list, and a change in
    one module cannot crowd out students in the others.
    """
    scores = np.asarray(scores)
    if groups is None:
        return scores >= threshold_for_capacity(scores, capacity)
    thresholds = group_thresholds(scores, groups, capacity)
    return scores >= np.array([thresholds[str(g)] for g in np.asarray(groups)])


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
@dataclass
class Evaluation:
    auc: float
    pr_auc: float
    brier: float
    base_rate: float
    flagged_share: float
    precision_at_capacity: float
    recall_at_capacity: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def evaluate(
    y_true: np.ndarray, scores: np.ndarray, flagged: np.ndarray, probs: np.ndarray | None = None
) -> Evaluation:
    """Discrimination, probability accuracy and action metrics on held-out data.

    `scores` rank the students; `probs` (calibrated probabilities, if given)
    are used for the Brier score.
    """
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged, dtype=bool)
    probs = scores if probs is None else probs
    true_pos = (flagged & (y_true == 1)).sum()
    return Evaluation(
        auc=roc_auc_score(y_true, scores),
        pr_auc=average_precision_score(y_true, scores),
        brier=brier_score_loss(y_true, probs),
        base_rate=float(y_true.mean()),
        flagged_share=float(flagged.mean()),
        precision_at_capacity=float(true_pos / max(flagged.sum(), 1)),
        recall_at_capacity=float(true_pos / max((y_true == 1).sum(), 1)),
    )
