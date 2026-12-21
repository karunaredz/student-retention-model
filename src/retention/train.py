"""The full training run: features, comparison, evaluation, audit, final model."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from . import __version__
from .config import (
    AUDIT_ATTRIBUTES,
    CAPACITY,
    CATEGORICAL_FEATURES,
    CUTOFF_DAY,
    CUTOFF_DAYS_TO_COMPARE,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    TEST_PRESENTATION,
    Paths,
)
from .fairness import audit, largest_gaps
from .features import build_features
from .model import (
    calibration_table,
    candidate_models,
    cross_validate,
    evaluate,
    flag_students,
    group_thresholds,
    threshold_for_capacity,
    time_split,
)

log = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    n_train: int
    n_test: int
    cv: pd.DataFrame
    test_metrics: pd.DataFrame
    chosen: str
    calibration: pd.DataFrame
    calibration_by_module: pd.DataFrame
    importance: pd.DataFrame
    fairness: pd.DataFrame
    fairness_gaps: pd.DataFrame
    policy_comparison: pd.DataFrame
    by_cutoff: pd.DataFrame
    metadata: dict = field(default_factory=dict)


def module_flags(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """The policy used: flag the top CAPACITY share within each module."""
    return flag_students(scores, CAPACITY, groups=df["code_module"].to_numpy())


def compare_policies(test: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Flag across the whole university, or within each module: what changes?"""
    y = test[TARGET].to_numpy()
    policies = {
        "Top 20% across all modules": flag_students(scores, CAPACITY),
        "Top 20% within each module": module_flags(test, scores),
    }
    rows = []
    for name, flags in policies.items():
        ev = evaluate(y, scores, flags)
        fair = audit(test, ["gender"], scores, flags).set_index("group")
        rows.append(
            {
                "policy": name,
                "precision": round(ev.precision_at_capacity, 3),
                "recall": round(ev.recall_at_capacity, 3),
                "false_pos_rate_F": fair.loc["F", "false_pos_rate"],
                "false_pos_rate_M": fair.loc["M", "false_pos_rate"],
                "recall_F": fair.loc["F", "recall"],
                "recall_M": fair.loc["M", "recall"],
            }
        )
    return pd.DataFrame(rows)


def auc_by_cutoff(con: duckdb.DuckDBPyConnection, model_name: str) -> pd.DataFrame:
    """How accuracy grows as the prediction day moves later in the course."""
    rows = []
    for day in CUTOFF_DAYS_TO_COMPARE:
        df = build_features(con, day)
        train, test = time_split(df, TEST_PRESENTATION)
        model = candidate_models()[model_name]
        model.fit(train[MODEL_FEATURES], train[TARGET])
        scores = model.predict_proba(test[MODEL_FEATURES])[:, 1]
        ev = evaluate(test[TARGET], scores, module_flags(test, scores))
        rows.append(
            {
                "cutoff_day": day,
                "week": day // 7,
                "students_still_enrolled": len(df),
                "test_auc": round(ev.auc, 3),
                "recall_at_capacity": round(ev.recall_at_capacity, 3),
            }
        )
        log.info("cutoff day %d: test AUC %.3f", day, ev.auc)
    return pd.DataFrame(rows)


def run(paths: Paths, compare_cutoffs: bool = True) -> TrainingResult:
    with duckdb.connect(str(paths.warehouse), read_only=True) as con:
        df = build_features(con, CUTOFF_DAY)
        log.info("%s students enrolled at day %d", f"{len(df):,}", CUTOFF_DAY)
        train, test = time_split(df, TEST_PRESENTATION)

        # 1. Compare models with cross-validation on the TRAINING data only.
        models = candidate_models()
        cv = cross_validate(models, train)
        log.info("Cross-validation:\n%s", cv)
        chosen = cv.loc[cv["cv_auc_mean"].idxmax(), "model"]

        # 2. Fit each model on the training data; score the held-out presentation.
        rows, test_scores = [], {}
        for name, model in models.items():
            model.fit(train[MODEL_FEATURES], train[TARGET])
            scores = model.predict_proba(test[MODEL_FEATURES])[:, 1]
            test_scores[name] = scores
            ev = evaluate(test[TARGET], scores, module_flags(test, scores))
            rows.append({"model": name, **ev.as_dict()})
        test_metrics = pd.DataFrame(rows)

        best = models[chosen]
        scores = test_scores[chosen]
        flags = module_flags(test, scores)

        # 3. Calibration, importance and fairness, on the held-out presentation.
        calibration = calibration_table(test[TARGET], scores)
        calibration_by_module = (
            test.assign(score=scores)
            .groupby("code_module")
            .agg(n=(TARGET, "size"), mean_predicted=("score", "mean"), observed=(TARGET, "mean"))
            .reset_index()
            .round(3)
        )
        perm = permutation_importance(
            best,
            test[MODEL_FEATURES],
            test[TARGET],
            scoring="roc_auc",
            n_repeats=5,
            random_state=42,
        )
        importance = (
            pd.DataFrame(
                {
                    "feature": MODEL_FEATURES,
                    "auc_drop": perm.importances_mean,
                    "sd": perm.importances_std,
                }
            )
            .sort_values("auc_drop", ascending=False)
            .round(4)
        )
        fairness = audit(test, AUDIT_ATTRIBUTES, scores, flags)
        gaps = largest_gaps(fairness)
        policies = compare_policies(test, scores)

        # 4. How does accuracy change with an earlier or later prediction day?
        by_cutoff = auc_by_cutoff(con, chosen) if compare_cutoffs else pd.DataFrame()

    # 5. Final model: refit the chosen model on ALL presentations for use.
    final = candidate_models()[chosen]
    final.fit(df[MODEL_FEATURES], df[TARGET])
    all_scores = final.predict_proba(df[MODEL_FEATURES])[:, 1]

    chosen_metrics = test_metrics.set_index("model").loc[chosen].to_dict()
    metadata = {
        "model_name": chosen,
        "package_version": __version__,
        "scikit_learn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "cutoff_day": CUTOFF_DAY,
        "capacity": CAPACITY,
        "flag_policy": "top share within each module",
        "threshold": round(threshold_for_capacity(all_scores), 4),
        "module_thresholds": {
            k: round(v, 4)
            for k, v in group_thresholds(all_scores, df["code_module"].to_numpy()).items()
        },
        "target": "at_risk = final result is Fail or Withdrawn",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "training_rows": int(len(df)),
        "evaluation": {
            "test_presentation": TEST_PRESENTATION,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            **{k: round(float(v), 4) for k, v in chosen_metrics.items()},
        },
    }

    paths.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, paths.model_file)
    paths.metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("Saved %s and %s", paths.model_file, paths.metadata_file)

    return TrainingResult(
        n_train=len(train),
        n_test=len(test),
        cv=cv,
        test_metrics=test_metrics,
        chosen=chosen,
        calibration=calibration,
        calibration_by_module=calibration_by_module,
        importance=importance,
        fairness=fairness,
        fairness_gaps=gaps,
        policy_comparison=policies,
        by_cutoff=by_cutoff,
        metadata=metadata,
    )
