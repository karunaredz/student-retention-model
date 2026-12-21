"""The full study: model selection, evaluation with uncertainty, audit and final model.

Every choice (model family, hyperparameters, calibration method) is made
using the training cohorts only. The held-out cohort (2014J) is used once,
to report results.
"""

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

from . import __version__
from .calibration import (
    Calibrator,
    calibration_metrics,
    calibration_table,
    compare_methods,
    out_of_fold_scores,
)
from .config import (
    AUDIT_ATTRIBUTES,
    CAPACITY,
    CATEGORICAL_FEATURES,
    CUTOFF_DAY,
    CUTOFF_DAYS_TO_COMPARE,
    FEATURE_GROUPS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    OUTER_FOLDS,
    TARGET,
    TEST_PRESENTATION,
    Paths,
)
from .decision import capacity_curve, net_benefit
from .drift import feature_drift, label_shift_by_module, score_drift_by_module
from .explain import permutation_table, rank_agreement, shap_importance, shap_values
from .fairness import audit, gap_intervals, largest_gaps
from .features import build_features
from .model import (
    PARAM_GRIDS,
    evaluate,
    flag_students,
    group_thresholds,
    make_model,
    nested_cross_validation,
    presentation_groups,
    summarise_nested,
    threshold_for_capacity,
    time_split,
    tune,
)
from .stats import bootstrap, delong_ci, delong_test

log = logging.getLogger(__name__)

# Model families from simplest to most complex, for the one-standard-error rule.
COMPLEXITY_ORDER = ["baseline", "logistic_regression", "gradient_boosting"]


@dataclass
class TrainingResult:
    n_train: int
    n_test: int
    chosen: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    values: dict[str, float | str] = field(default_factory=dict)
    shap: pd.DataFrame | None = None
    test_frame: pd.DataFrame | None = None
    metadata: dict = field(default_factory=dict)


def module_flags(df: pd.DataFrame, scores: np.ndarray, capacity: float = CAPACITY) -> np.ndarray:
    """The policy used: flag the top `capacity` share within each module."""
    return flag_students(scores, capacity, groups=df["code_module"].to_numpy())


def one_se_choice(summary: pd.DataFrame) -> str:
    """The simplest model whose outer AUC is within one standard error of the best.

    A common guard against choosing a complex model for a gain that is
    within noise (Breiman et al., 1984; Hastie et al., 2009, section 7.10).
    """
    s = summary.set_index("model")
    se = s["outer_auc_sd"] / np.sqrt(OUTER_FOLDS)
    best = s["outer_auc_mean"].idxmax()
    bar = s.loc[best, "outer_auc_mean"] - se[best]
    for name in COMPLEXITY_ORDER:
        if name in s.index and s.loc[name, "outer_auc_mean"] >= bar:
            return name
    return str(best)


def test_metrics_with_ci(
    test: pd.DataFrame, scores: np.ndarray, probs: np.ndarray | None = None
) -> pd.DataFrame:
    """Held-out metrics, with DeLong (AUC) and bootstrap (other) 95% intervals."""
    y = test[TARGET].to_numpy()
    modules = test["code_module"].to_numpy()
    probs = scores if probs is None else probs

    def stat(idx: np.ndarray) -> dict[str, float]:
        ev = evaluate(y[idx], scores[idx], module_flags(test.iloc[idx], scores[idx]), probs[idx])
        return {
            "pr_auc": ev.pr_auc,
            "brier": ev.brier,
            "precision_at_capacity": ev.precision_at_capacity,
            "recall_at_capacity": ev.recall_at_capacity,
        }

    table = bootstrap(stat, len(y), strata=modules)
    auc, lo, hi = delong_ci(y, scores)
    auc_row = pd.DataFrame(
        [{"statistic": "auc", "estimate": auc, "se": np.nan, "ci_low": lo, "ci_high": hi}]
    )
    return pd.concat([auc_row, table], ignore_index=True).round(4)


def compare_policies(test: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Gender gaps when flagging across all modules, or within each module."""
    rows = []
    for name, within in (("Across all modules", False), ("Within each module", True)):
        gaps = gap_intervals(test, "gender", scores, within_module=within)
        gaps.insert(0, "policy", name)
        rows.append(gaps)
    return pd.concat(rows, ignore_index=True)


def ablation(train: pd.DataFrame, test: pd.DataFrame, name: str, params: dict) -> pd.DataFrame:
    """Held-out AUC for each feature group, alone and combined."""
    y = test[TARGET].to_numpy()
    sets = {
        "background only": FEATURE_GROUPS["background"],
        "online activity only": FEATURE_GROUPS["online_activity"],
        "coursework only": FEATURE_GROUPS["coursework"],
        "activity + coursework": FEATURE_GROUPS["online_activity"] + FEATURE_GROUPS["coursework"],
        "all features": MODEL_FEATURES,
    }
    full_scores = None
    rows, scores_by_set = [], {}
    for label, features in sets.items():
        model = make_model(name, features)
        usable = {k: v for k, v in params.items() if k in model.get_params()}
        model.set_params(**usable).fit(train[features], train[TARGET])
        s = model.predict_proba(test[features])[:, 1]
        scores_by_set[label] = s
        auc, lo, hi = delong_ci(y, s)
        rows.append(
            {"features": label, "n_features": len(features), "auc": auc, "auc_ci": (lo, hi)}
        )
    full_scores = scores_by_set["all features"]
    for row in rows:
        if row["features"] == "all features":
            row["vs_all_p"] = np.nan
        else:
            row["vs_all_p"] = delong_test(y, full_scores, scores_by_set[row["features"]]).p_value
        lo, hi = row.pop("auc_ci")
        row["auc_ci_low"], row["auc_ci_high"] = lo, hi
    return pd.DataFrame(rows).round(4)


def auc_by_cutoff(con: duckdb.DuckDBPyConnection, name: str, params: dict) -> pd.DataFrame:
    """How accuracy grows as the prediction day moves later in the course."""
    rows = []
    for day in CUTOFF_DAYS_TO_COMPARE:
        df = build_features(con, day)
        train, test = time_split(df, TEST_PRESENTATION)
        model = make_model(name).set_params(**params).fit(train[MODEL_FEATURES], train[TARGET])
        scores = model.predict_proba(test[MODEL_FEATURES])[:, 1]
        auc, lo, hi = delong_ci(test[TARGET].to_numpy(), scores)
        ev = evaluate(test[TARGET], scores, module_flags(test, scores))
        rows.append(
            {
                "cutoff_day": day,
                "week": day // 7,
                "students_enrolled": len(df),
                "test_auc": auc,
                "auc_ci_low": lo,
                "auc_ci_high": hi,
                "recall_at_capacity": ev.recall_at_capacity,
            }
        )
        log.info("cutoff day %d: test AUC %.3f", day, auc)
    return pd.DataFrame(rows).round(3)


def sensitivity_weighted_coursework(
    con: duckdb.DuckDBPyConnection,
    name: str,
    params: dict,
    test: pd.DataFrame,
    main_scores: np.ndarray,
) -> pd.DataFrame:
    """Post-hoc sensitivity analysis: coursework features from graded assessments only.

    This change was suggested by examining the test cohort, so its test result
    is optimistic and is NOT used as the main result.
    """
    df = build_features(con, CUTOFF_DAY, weighted_only=True)
    train_w, test_w = time_split(df, TEST_PRESENTATION)
    key = ["code_module", "code_presentation", "id_student"]
    if not test_w[key].reset_index(drop=True).equals(test[key].reset_index(drop=True)):
        raise RuntimeError("Sensitivity analysis rows do not line up with the main analysis")
    model = make_model(name).set_params(**params).fit(train_w[MODEL_FEATURES], train_w[TARGET])
    scores_w = model.predict_proba(test_w[MODEL_FEATURES])[:, 1]
    y = test[TARGET].to_numpy()
    rows = []
    for label, s in (("main analysis", main_scores), ("graded coursework only", scores_w)):
        auc, lo, hi = delong_ci(y, s)
        cal = calibration_metrics(y, s)
        bbb = test["code_module"].to_numpy() == "BBB"
        rows.append(
            {
                "features": label,
                "auc": auc,
                "auc_ci_low": lo,
                "auc_ci_high": hi,
                "calibration_slope": cal["slope"],
                "calibration_intercept": cal["intercept"],
                "bbb_mean_predicted": s[bbb].mean(),
                "bbb_observed": y[bbb].mean(),
            }
        )
    table = pd.DataFrame(rows)
    table["delong_p_vs_main"] = [np.nan, delong_test(y, scores_w, main_scores).p_value]
    return table.round(4)


def assessment_diagnostic(
    con: duckdb.DuckDBPyConnection, df: pd.DataFrame, module: str
) -> pd.DataFrame:
    """The first assignment of a module in each presentation: its weight, and how it was marked."""
    first = con.execute(
        """
        SELECT code_presentation, id_assessment, due_day, weight
        FROM staging.assessments
        WHERE code_module = ? AND assessment_type <> 'Exam' AND due_day < ?
        QUALIFY row_number() OVER (PARTITION BY code_presentation ORDER BY due_day) = 1
        ORDER BY code_presentation
        """,
        [module, CUTOFF_DAY],
    ).df()
    rows = []
    for r in first.itertuples(index=False):
        d = df[(df["code_module"] == module) & (df["code_presentation"] == r.code_presentation)]
        low = d["mean_score_to_date"] < 20
        rows.append(
            {
                "presentation": r.code_presentation,
                "due_day": r.due_day,
                "weight": r.weight,
                "share_scoring_under_20": low.mean(),
                "at_risk_if_under_20": d.loc[low, TARGET].mean() if low.any() else np.nan,
                "at_risk_overall": d[TARGET].mean(),
            }
        )
    return pd.DataFrame(rows).round(3)


def flag_overlap(test: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> float:
    """Share of students flagged by either model who are flagged by both (Jaccard)."""
    fa, fb = module_flags(test, a), module_flags(test, b)
    return float((fa & fb).sum() / max((fa | fb).sum(), 1))


def run(paths: Paths, quick: bool = False) -> TrainingResult:
    tables: dict[str, pd.DataFrame] = {}
    values: dict[str, float | str] = {}

    with duckdb.connect(str(paths.warehouse), read_only=True) as con:
        df = build_features(con, CUTOFF_DAY)
        log.info("%s students enrolled at day %d", f"{len(df):,}", CUTOFF_DAY)
        train, test = time_split(df, TEST_PRESENTATION)
        y_test = test[TARGET].to_numpy()

        # 1. Model selection by nested cross-validation (training cohorts only).
        if quick:
            searches = {name: tune(name, train) for name in PARAM_GRIDS}
            summary = pd.DataFrame(
                [
                    {
                        "model": n,
                        "outer_auc_mean": s.best_score_,
                        "outer_auc_sd": s.cv_results_["std_test_score"][s.best_index_],
                    }
                    for n, s in searches.items()
                ]
            ).round(3)
        else:
            log.info("Nested cross-validation (this takes a few minutes)")
            nested = nested_cross_validation(train)
            summary = summarise_nested(nested)
            tables["nested_folds"] = nested.assign(params=nested["params"].astype(str))
            searches = {name: tune(name, train) for name in PARAM_GRIDS}
        tables["model_selection"] = summary
        chosen = one_se_choice(summary)
        best_params = {n: s.best_params_ for n, s in searches.items()}
        params = {k: v for k, v in best_params[chosen].items() if k != "model__strategy"}
        log.info("Chosen by the one-standard-error rule: %s %s", chosen, params)

        # 2. Fit every tuned family on the training cohorts; score the test cohort.
        test_scores = {
            n: s.best_estimator_.predict_proba(test[MODEL_FEATURES])[:, 1]
            for n, s in searches.items()
        }
        best_model = searches[chosen].best_estimator_
        scores = test_scores[chosen]

        # 3. Calibration: choose the method on out-of-fold training scores.
        oof = out_of_fold_scores(best_model, train)
        cal_cv, method = compare_methods(oof, train[TARGET].to_numpy(), presentation_groups(train))
        calibrator = Calibrator(method).fit(oof, train[TARGET].to_numpy())
        probs = calibrator.predict(scores)
        tables["calibration_methods_cv"] = cal_cv.round(4)
        cal_rows = [{"scores": "model scores", **calibration_metrics(y_test, scores)}]
        if method != "none":
            cal_rows.append(
                {"scores": f"calibrated ({method})", **calibration_metrics(y_test, probs)}
            )
        tables["calibration_test"] = pd.DataFrame(cal_rows).round(4)
        tables["calibration_bins"] = calibration_table(y_test, probs).round(3)
        tables["calibration_bins_raw"] = calibration_table(y_test, scores).round(3)
        tables["calibration_by_module"] = (
            test.assign(p=probs)
            .groupby("code_module")
            .agg(n=(TARGET, "size"), mean_predicted=("p", "mean"), observed=(TARGET, "mean"))
            .reset_index()
            .round(3)
        )
        values["calibration_method"] = method

        # 4. Held-out performance with uncertainty, and formal model comparison.
        rows = []
        for name in COMPLEXITY_ORDER:
            t = test_metrics_with_ci(test, test_scores[name])
            t.insert(0, "model", name)
            rows.append(t)
        tables["test_metrics_all"] = pd.concat(rows, ignore_index=True)
        tables["test_metrics"] = test_metrics_with_ci(test, scores, probs)
        comparisons = []
        for other in COMPLEXITY_ORDER:
            if other == chosen:
                continue
            c = delong_test(y_test, scores, test_scores[other])
            comparisons.append(
                {
                    "comparison": f"{chosen} vs {other}",
                    "auc_difference": c.difference,
                    "ci_low": c.ci_low,
                    "ci_high": c.ci_high,
                    "z": c.z,
                    "p_value": c.p_value,
                }
            )
        tables["model_comparison"] = pd.DataFrame(comparisons).round(4)
        runner_up = [m for m in COMPLEXITY_ORDER if m not in ("baseline", chosen)][0]
        values["runner_up"] = runner_up
        values["flag_overlap"] = round(flag_overlap(test, scores, test_scores[runner_up]), 3)

        # 5. Usefulness: capacity curve and decision curve.
        modules = test["code_module"].to_numpy()
        tables["capacity_curve"] = capacity_curve(y_test, scores, modules)
        tables["decision_curve"] = net_benefit(
            y_test, probs, np.round(np.arange(0.05, 0.81, 0.05), 2)
        )

        # 6. Fairness: group rates, and differences with intervals.
        flags = module_flags(test, scores)
        tables["fairness"] = audit(test, AUDIT_ATTRIBUTES, probs, flags)
        tables["fairness_gaps"] = largest_gaps(tables["fairness"])
        tables["fairness_intervals"] = pd.concat(
            [gap_intervals(test, a, scores) for a in AUDIT_ATTRIBUTES], ignore_index=True
        )
        tables["policy_comparison"] = compare_policies(test, scores)

        # 7. Explanation.
        sv = shap_values(best_model, test, background=train.sample(500, random_state=0))
        tables["shap_importance"] = shap_importance(sv)
        tables["permutation_importance"] = permutation_table(best_model, test)
        values["importance_rank_agreement"] = round(
            rank_agreement(tables["shap_importance"], tables["permutation_importance"]), 3
        )

        # 8. Dataset shift between the training cohorts and the test cohort.
        tables["feature_drift"] = feature_drift(train, test, MODEL_FEATURES)
        tables["score_drift_by_module"] = score_drift_by_module(train, oof, test, scores)
        tables["label_shift_by_module"] = label_shift_by_module(train, test)
        shifted = tables["score_drift_by_module"].sort_values("score_psi").iloc[-1]["module"]
        values["most_shifted_module"] = shifted
        tables["assessment_diagnostic"] = assessment_diagnostic(con, df, shifted)

        # 9. Ablation and prediction day.
        tables["ablation"] = ablation(train, test, chosen, params)
        tables["sensitivity_graded_only"] = sensitivity_weighted_coursework(
            con, chosen, params, test, scores
        )
        if not quick:
            tables["by_cutoff"] = auc_by_cutoff(con, chosen, params)

    # 10. Final model: refit on ALL cohorts with the chosen settings.
    final = make_model(chosen).set_params(**params).fit(df[MODEL_FEATURES], df[TARGET])
    oof_all = out_of_fold_scores(final, df)
    final_calibrator = Calibrator(method).fit(oof_all, df[TARGET].to_numpy())

    ev = tables["test_metrics"].set_index("statistic")
    metadata = {
        "model_name": chosen,
        "hyperparameters": {k.removeprefix("model__"): v for k, v in params.items()},
        "calibration_method": method,
        "package_version": __version__,
        "scikit_learn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "cutoff_day": CUTOFF_DAY,
        "capacity": CAPACITY,
        "flag_policy": "top share within each module, ranked by model score",
        "threshold": round(threshold_for_capacity(oof_all), 4),
        "module_thresholds": {
            k: round(v, 4)
            for k, v in group_thresholds(oof_all, df["code_module"].to_numpy()).items()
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
            **{
                k: {
                    "estimate": round(float(ev.loc[k, "estimate"]), 4),
                    "ci_95": [
                        round(float(ev.loc[k, "ci_low"]), 4),
                        round(float(ev.loc[k, "ci_high"]), 4),
                    ],
                }
                for k in ev.index
            },
        },
    }

    paths.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, paths.model_file)
    joblib.dump(final_calibrator, paths.calibrator_file)
    paths.metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("Saved the model, calibrator and metadata to %s", paths.models)

    return TrainingResult(
        n_train=len(train),
        n_test=len(test),
        chosen=chosen,
        tables=tables,
        values=values,
        shap=sv,
        test_frame=test.assign(score=scores, prob=probs),
        metadata=metadata,
    )
