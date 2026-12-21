"""What the model relies on, measured two ways.

* **SHAP values** (Lundberg and Lee, 2017; Lundberg et al., 2020) split each
  student's score, on the log-odds scale, into a contribution from each
  feature. For tree models the values are exact. Contributions of one-hot
  columns and missing-value indicators are added back to the feature they
  came from, which keeps the values additive.
* **Permutation importance** (Breiman, 2001; Fisher et al., 2019) is the drop
  in held-out AUC when one feature is shuffled. It is model-agnostic.

The two measures answer different questions, so agreement between their
rankings (Spearman correlation) is a check on how stable the explanation is.
Neither is a causal effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from .config import CATEGORICAL_FEATURES, MODEL_FEATURES, SEED, TARGET


def _source_feature(column: str) -> str:
    """Map a transformed column name back to the input feature it came from."""
    name = column.split("__", 1)[1]
    if name.startswith("missingindicator_"):
        return name.removeprefix("missingindicator_")
    for feature in CATEGORICAL_FEATURES:
        if name.startswith(feature + "_"):
            return feature
    return name


def shap_values(model: Pipeline, X: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """SHAP values per student and input feature (log-odds scale)."""
    prep, est = model[:-1], model[-1]
    Xt = prep.transform(X[MODEL_FEATURES])
    columns = prep.get_feature_names_out()
    if hasattr(est, "decision_function") and est.__class__.__name__.startswith("HistGradient"):
        values = shap.TreeExplainer(est).shap_values(Xt)
    else:
        bg = prep.transform(background[MODEL_FEATURES])
        values = shap.LinearExplainer(est, shap.maskers.Independent(bg)).shap_values(Xt)
    wide = pd.DataFrame(values, columns=columns)
    grouped = wide.T.groupby(pd.Index([_source_feature(c) for c in columns])).sum().T
    return grouped[[f for f in MODEL_FEATURES if f in grouped.columns]]


def shap_importance(values: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, with a bootstrap interval over students."""
    rng = np.random.default_rng(SEED)
    absval = values.abs().to_numpy()
    reps = np.array(
        [absval[rng.integers(0, len(absval), len(absval))].mean(0) for _ in range(n_boot)]
    )
    table = pd.DataFrame(
        {
            "feature": values.columns,
            "mean_abs_shap": absval.mean(0),
            "ci_low": np.quantile(reps, 0.025, axis=0),
            "ci_high": np.quantile(reps, 0.975, axis=0),
        }
    )
    return table.sort_values("mean_abs_shap", ascending=False).round(4)


def permutation_table(model: Pipeline, test: pd.DataFrame) -> pd.DataFrame:
    perm = permutation_importance(
        model,
        test[MODEL_FEATURES],
        test[TARGET],
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
    )
    table = pd.DataFrame(
        {"feature": MODEL_FEATURES, "auc_drop": perm.importances_mean, "sd": perm.importances_std}
    )
    return table.sort_values("auc_drop", ascending=False).round(4)


def rank_agreement(shap_table: pd.DataFrame, perm_table: pd.DataFrame) -> float:
    merged = shap_table.merge(perm_table, on="feature")
    return float(spearmanr(merged["mean_abs_shap"], merged["auc_drop"]).statistic)
