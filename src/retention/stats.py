"""Statistical inference for model evaluation.

* DeLong's test for the difference between two correlated AUCs, and a
  DeLong confidence interval for a single AUC (DeLong et al., 1988), using
  the fast midrank algorithm of Sun and Xu (2014).
* A stratified nonparametric bootstrap (Efron and Tibshirani, 1993) for
  metrics that have no simple variance formula, such as precision at a
  fixed capacity or differences between groups.
* Wilson score intervals for proportions (Wilson, 1927).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .config import CI_LEVEL, N_BOOTSTRAP, SEED


# ---------------------------------------------------------------------
# DeLong
# ---------------------------------------------------------------------
def _structural_components(
    y: np.ndarray, scores: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """AUC and the placement values V10 (positives) and V01 (negatives)."""
    y = np.asarray(y).astype(bool)
    pos, neg = scores[y], scores[~y]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise ValueError("Both classes are needed to compute an AUC")
    rank_all = rankdata(np.concatenate([pos, neg]))
    rank_pos, rank_neg = rankdata(pos), rankdata(neg)
    auc = (rank_all[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (rank_all[:m] - rank_pos) / n  # share of negatives below each positive
    v01 = 1 - (rank_all[m:] - rank_neg) / m  # share of positives above each negative
    return auc, v10, v01


@dataclass
class AUCComparison:
    auc_a: float
    auc_b: float
    difference: float
    ci_low: float
    ci_high: float
    z: float
    p_value: float


def delong_test(y: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> AUCComparison:
    """Two-sided DeLong test of H0: AUC_a = AUC_b for scores on the same students."""
    auc_a, v10_a, v01_a = _structural_components(y, np.asarray(scores_a))
    auc_b, v10_b, v01_b = _structural_components(y, np.asarray(scores_b))
    m, n = len(v10_a), len(v01_a)
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = auc_a - auc_b
    se = float(np.sqrt(max(var, 1e-300)))
    z = diff / se
    q = norm.ppf(0.5 + CI_LEVEL / 2)
    return AUCComparison(
        auc_a=auc_a,
        auc_b=auc_b,
        difference=diff,
        ci_low=diff - q * se,
        ci_high=diff + q * se,
        z=z,
        p_value=float(2 * norm.sf(abs(z))),
    )


def delong_ci(y: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    """AUC with a DeLong confidence interval (on the logit scale, kept within 0 and 1)."""
    auc, v10, v01 = _structural_components(y, np.asarray(scores))
    var = v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01)
    q = norm.ppf(0.5 + CI_LEVEL / 2)
    logit = np.log(auc / (1 - auc))
    se_logit = np.sqrt(var) / (auc * (1 - auc))
    lo, hi = logit - q * se_logit, logit + q * se_logit
    return auc, float(1 / (1 + np.exp(-lo))), float(1 / (1 + np.exp(-hi)))


# ---------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------
def stratified_indices(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One bootstrap sample, resampling students within each stratum."""
    strata = np.asarray(strata)
    parts = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def bootstrap(
    statistic: Callable[[np.ndarray], dict[str, float]],
    n: int,
    strata: np.ndarray | None = None,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> pd.DataFrame:
    """Run `statistic(indices)` on the full sample and on `n_boot` resamples.

    Returns one row per statistic: the full-sample estimate, the bootstrap
    standard error and a percentile confidence interval.
    """
    rng = np.random.default_rng(seed)
    strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
    estimate = statistic(np.arange(n))
    reps = pd.DataFrame([statistic(stratified_indices(strata, rng)) for _ in range(n_boot)])
    alpha = (1 - CI_LEVEL) / 2
    return pd.DataFrame(
        {
            "statistic": list(estimate),
            "estimate": [estimate[k] for k in estimate],
            "se": [reps[k].std(ddof=1) for k in estimate],
            "ci_low": [reps[k].quantile(alpha) for k in estimate],
            "ci_high": [reps[k].quantile(1 - alpha) for k in estimate],
        }
    )


# ---------------------------------------------------------------------
# Proportions
# ---------------------------------------------------------------------
def wilson_ci(successes: int, n: int) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    q = norm.ppf(0.5 + CI_LEVEL / 2)
    p = successes / n
    centre = (p + q**2 / (2 * n)) / (1 + q**2 / n)
    half = q * np.sqrt(p * (1 - p) / n + q**2 / (4 * n**2)) / (1 + q**2 / n)
    return float(centre - half), float(centre + half)


def format_ci(estimate: float, low: float, high: float, digits: int = 3) -> str:
    return f"{estimate:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"
