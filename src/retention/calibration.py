"""Probability calibration: checking it, and correcting it.

A score that ranks students well is not necessarily a good probability. If
the model says 0.7, about 70% of such students should go on to not pass.

Procedure
---------
1. Out-of-fold scores are produced for every training student by grouped
   cross-validation, so that no student is scored by a model that saw them.
2. Three mappings from score to probability are compared: none, Platt
   scaling on the logit of the score (Platt, 1999) and isotonic regression
   (Zadrozny and Elkan, 2002; Niculescu-Mizil and Caruana, 2005).
3. Each mapping is itself assessed by grouped cross-validation over the
   out-of-fold scores, and the one with the lowest Brier score is kept.
4. The chosen mapping is refitted on all out-of-fold scores and applied to
   the final model. The held-out cohort is used only to report the result.

Calibration is summarised by the Brier score, log loss, the expected
calibration error (ECE, equal-mass bins), and the calibration intercept and
slope (Cox, 1958; Van Calster et al., 2019). Perfect calibration has an
intercept of 0 and a slope of 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .config import MODEL_FEATURES, OUTER_FOLDS, TARGET
from .model import presentation_groups

METHODS = ("none", "platt", "isotonic")
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    """Maps a model score to a calibrated probability. Monotone, so ranks are kept."""

    method: str = "none"
    _model: object = field(default=None, repr=False)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.method not in METHODS:
            raise ValueError(f"Unknown calibration method {self.method!r}")
        if self.method == "platt":
            self._model = LogisticRegression(alpha=0.0).fit(_logit(scores).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self._model = IsotonicRegression(
                y_min=0, y_max=1, out_of_bounds="clip", increasing=True
            ).fit(scores, y)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if self.method == "platt":
            return self._model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return self._model.predict(scores)
        return scores


def out_of_fold_scores(model: Pipeline, train: pd.DataFrame) -> np.ndarray:
    """Scores for each training student from a model that did not see them."""
    return cross_val_predict(
        clone(model),
        train[MODEL_FEATURES],
        train[TARGET],
        groups=presentation_groups(train),
        cv=GroupKFold(n_splits=OUTER_FOLDS),
        method="predict_proba",
    )[:, 1]


def calibration_metrics(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Brier score, log loss, ECE, and calibration intercept and slope."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    lp = _logit(p)
    # Slope: logistic regression of the outcome on the logit of the prediction.
    slope_fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    # Intercept (calibration in the large): intercept-only model, logit as offset.
    int_fit = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit()
    table = calibration_table(y, p, bins)
    ece = float((table["n"] * (table["mean_predicted"] - table["observed"]).abs()).sum() / len(y))
    return {
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
        "ece": ece,
        "intercept": float(int_fit.params[0]),
        "slope": float(slope_fit.params[1]),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed risk, in equal-sized groups of students."""
    df = pd.DataFrame({"p": np.asarray(p, dtype=float), "y": np.asarray(y)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=bins, labels=False)
    return (
        df.groupby("bin")
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index(drop=True)
    )


def compare_methods(oof: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[pd.DataFrame, str]:
    """Cross-validated comparison of the calibration methods on out-of-fold scores."""
    y = np.asarray(y)
    rows = []
    for method in METHODS:
        calibrated = np.empty_like(oof, dtype=float)
        for fit_idx, val_idx in GroupKFold(n_splits=OUTER_FOLDS).split(oof, groups=groups):
            cal = Calibrator(method).fit(oof[fit_idx], y[fit_idx])
            calibrated[val_idx] = cal.predict(oof[val_idx])
        rows.append({"method": method, **calibration_metrics(y, calibrated)})
    table = pd.DataFrame(rows)
    best = str(table.loc[table["brier"].idxmin(), "method"])
    return table, best
