"""Dataset shift between the training cohorts and a new cohort.

Two kinds of shift are separated, because they become visible at different
times (Moreno-Torres et al., 2012):

* **Covariate shift**, a change in the inputs. It can be seen on the
  prediction day, before any outcome is known. It is measured with the
  population stability index (PSI) for each feature, and for the model
  score within each module.
* **Prior (label) shift**, a change in the at-risk rate. It can only be
  seen once results are in. It is measured by the change in the at-risk
  rate of each module, with Wilson confidence intervals.

PSI is sum((a - e) * ln(a / e)) over bins defined by the training data.
By convention, PSI below 0.10 is read as stable, 0.10 to 0.25 as a moderate
shift and above 0.25 as a large shift (Yurdakul, 2018).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET
from .stats import wilson_ci

PSI_MODERATE, PSI_LARGE = 0.10, 0.25


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `actual` against `expected`.

    Numeric values are binned at the deciles of `expected`; missing values
    form their own bin. Text values are compared category by category.
    """
    e, a = pd.Series(expected), pd.Series(actual)
    if not pd.api.types.is_numeric_dtype(e) or pd.api.types.is_bool_dtype(e):
        cats = sorted(set(e.dropna()) | set(a.dropna()))
        e_share = e.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        a_share = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.nanquantile(e.astype(float), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf

        def shares(s: pd.Series) -> np.ndarray:
            counts = pd.cut(s.astype(float), edges, include_lowest=True).value_counts(sort=False)
            return np.append(counts.to_numpy(), s.isna().sum()) / len(s)

        e_share, a_share = shares(e), shares(a)
    e_share = np.clip(e_share, 1e-4, None)
    a_share = np.clip(a_share, 1e-4, None)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def label(value: float) -> str:
    if value >= PSI_LARGE:
        return "large"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def feature_drift(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = [{"feature": f, "psi": psi(train[f], test[f])} for f in features]
    table = pd.DataFrame(rows).sort_values("psi", ascending=False)
    table["shift"] = table["psi"].map(label)
    return table.round(3)


def score_drift_by_module(
    train: pd.DataFrame, train_scores: np.ndarray, test: pd.DataFrame, test_scores: np.ndarray
) -> pd.DataFrame:
    """Shift in the model's score distribution, module by module.

    This is available on the prediction day, so it is the check that could
    have warned of trouble before any student was contacted.
    """
    tr = pd.DataFrame({"module": train["code_module"].to_numpy(), "score": train_scores})
    te = pd.DataFrame({"module": test["code_module"].to_numpy(), "score": test_scores})
    rows = []
    for module, t in te.groupby("module"):
        ref = tr.loc[tr["module"] == module, "score"]
        if ref.empty:
            continue
        value = psi(ref.to_numpy(), t["score"].to_numpy())
        rows.append(
            {
                "module": module,
                "train_mean_score": ref.mean(),
                "test_mean_score": t["score"].mean(),
                "score_psi": value,
                "shift": label(value),
            }
        )
    return pd.DataFrame(rows).round(3)


def label_shift_by_module(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Change in the at-risk rate of each module.

    Rates have Wilson intervals; the change has a Newcombe hybrid score
    interval (Newcombe, 1998, method 10).
    """
    rows = []
    for module, t in test.groupby("code_module"):
        ref = train[train["code_module"] == module]
        if ref.empty:
            continue
        k_tr, n_tr = int(ref[TARGET].sum()), len(ref)
        k_te, n_te = int(t[TARGET].sum()), len(t)
        p_tr, p_te = k_tr / n_tr, k_te / n_te
        lo_tr, hi_tr = wilson_ci(k_tr, n_tr)
        lo_te, hi_te = wilson_ci(k_te, n_te)
        change = p_te - p_tr
        ch_lo = change - np.sqrt((p_te - lo_te) ** 2 + (hi_tr - p_tr) ** 2)
        ch_hi = change + np.sqrt((hi_te - p_te) ** 2 + (p_tr - lo_tr) ** 2)
        rows.append(
            {
                "module": module,
                "train_rate": p_tr,
                "test_rate": p_te,
                "change": change,
                "change_ci_low": ch_lo,
                "change_ci_high": ch_hi,
                "significant": bool(ch_hi < 0 or ch_lo > 0),
            }
        )
    return pd.DataFrame(rows).round(3)
