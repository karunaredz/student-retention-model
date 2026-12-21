"""Train, compare and evaluate models with a time-based split."""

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
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CAPACITY, CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, TARGET


def preprocessor() -> ColumnTransformer:
    """Fill gaps (with a flag for each gap), scale numbers, one-hot encode text."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """The models compared. The baseline predicts the training at-risk rate for everyone."""
    return {
        "baseline": Pipeline(
            [("prep", preprocessor()), ("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic_regression": Pipeline(
            [("prep", preprocessor()), ("model", LogisticRegression(max_iter=2000))]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=300,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def time_split(df: pd.DataFrame, test_presentation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier presentations, test on a later one."""
    is_test = df["code_presentation"] == test_presentation
    if not is_test.any():
        raise ValueError(f"No rows for test presentation {test_presentation}")
    return df[~is_test].copy(), df[is_test].copy()


def cross_validate(models: dict[str, Pipeline], train: pd.DataFrame) -> pd.DataFrame:
    """Cross-validated AUC on the training data.

    Folds are grouped by presentation, so a course run is never split between
    training and validation (students in the same run are similar).
    """
    groups = train["code_module"] + "_" + train["code_presentation"]
    cv = GroupKFold(n_splits=5)
    rows = []
    for name, model in models.items():
        scores = cross_val_score(
            model, train[MODEL_FEATURES], train[TARGET], cv=cv, groups=groups, scoring="roc_auc"
        )
        rows.append({"model": name, "cv_auc_mean": scores.mean(), "cv_auc_sd": scores.std()})
    return pd.DataFrame(rows).round(3)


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


def evaluate(y_true: np.ndarray, scores: np.ndarray, flagged: np.ndarray) -> Evaluation:
    """Ranking, probability and action metrics on held-out data."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged, dtype=bool)
    true_pos = (flagged & (y_true == 1)).sum()
    return Evaluation(
        auc=roc_auc_score(y_true, scores),
        pr_auc=average_precision_score(y_true, scores),
        brier=brier_score_loss(y_true, scores),
        base_rate=float(y_true.mean()),
        flagged_share=float(flagged.mean()),
        precision_at_capacity=float(true_pos / max(flagged.sum(), 1)),
        recall_at_capacity=float(true_pos / max((y_true == 1).sum(), 1)),
    )


def calibration_table(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed risk, in equal-sized groups of students."""
    df = pd.DataFrame({"score": scores, "actual": np.asarray(y_true)})
    df["bin"] = pd.qcut(df["score"], q=bins, duplicates="drop")
    return (
        df.groupby("bin", observed=True)
        .agg(n=("actual", "size"), mean_predicted=("score", "mean"), observed=("actual", "mean"))
        .reset_index(drop=True)
        .round(3)
    )
