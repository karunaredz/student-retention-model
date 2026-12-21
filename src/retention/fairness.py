"""Fairness audit: does the model work equally well across student groups?

Personal characteristics are not model inputs, but a model can still treat
groups differently through other features. For each group this module reports:

* base_rate      share of students who were actually at risk
* flag_rate      share flagged by the model
* recall         share of at-risk students who were flagged (true positive rate)
* false_pos_rate share of not-at-risk students who were flagged anyway
* precision      share of flagged students who were actually at risk
* mean_score vs base_rate, a simple check of calibration within the group

Differences from a reference group (the largest group) are given with
bootstrap confidence intervals. The flags are recomputed inside every
bootstrap sample, so the intervals include the uncertainty in the thresholds.

Equal recall corresponds to "equal opportunity" (Hardt et al., 2016); equal
recall and equal false positive rate together to "equalised odds"; equal
precision to "predictive parity". When base rates differ between groups, a
calibrated model cannot satisfy all of these at once (Kleinberg et al., 2017;
Chouldechova, 2017), so the trade-off is reported, not hidden.

Small groups (fewer than MIN_GROUP students) are reported without rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CAPACITY, N_BOOTSTRAP
from .model import flag_students
from .stats import bootstrap

MIN_GROUP = 50

# Reference group for differences. Default: the largest group. For area
# deprivation the least deprived band is the usual reference in equity work.
REFERENCE = {"imd_band": "90-100%"}
RATES = ("recall", "false_pos_rate", "precision", "flag_rate")


def _rates(y: np.ndarray, flag: np.ndarray) -> dict[str, float]:
    pos, neg = y == 1, y == 0
    return {
        "recall": (flag & pos).sum() / max(pos.sum(), 1),
        "false_pos_rate": (flag & neg).sum() / max(neg.sum(), 1),
        "precision": (flag & pos).sum() / max(flag.sum(), 1),
        "flag_rate": flag.mean() if len(flag) else np.nan,
    }


def group_metrics(
    df: pd.DataFrame,
    attribute: str,
    scores: np.ndarray,
    flags: np.ndarray,
    target: str = "at_risk",
) -> pd.DataFrame:
    data = pd.DataFrame(
        {
            "group": df[attribute].astype(str).to_numpy(),
            "y": df[target].to_numpy(),
            "score": scores,
            "flag": np.asarray(flags, dtype=bool),
        }
    )
    rows = []
    for group, g in data.groupby("group"):
        n = len(g)
        row = {"attribute": attribute, "group": group, "n": n}
        if n >= MIN_GROUP:
            row.update(
                base_rate=g["y"].mean(),
                mean_score=g["score"].mean(),
                **_rates(g["y"].to_numpy(), g["flag"].to_numpy()),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def audit(
    df: pd.DataFrame, attributes: list[str], scores: np.ndarray, flags: np.ndarray
) -> pd.DataFrame:
    """Group metrics for every attribute, with the gap in recall from the overall value."""
    flags = np.asarray(flags, dtype=bool)
    overall_pos = df["at_risk"].to_numpy() == 1
    overall_recall = (flags & overall_pos).sum() / max(overall_pos.sum(), 1)
    table = pd.concat([group_metrics(df, a, scores, flags) for a in attributes], ignore_index=True)
    table["recall_gap"] = table["recall"] - overall_recall
    return table.round(3)


def largest_gaps(table: pd.DataFrame) -> pd.DataFrame:
    """For each attribute, the largest difference between groups in recall and false positives."""
    rows = []
    for attribute, t in table.dropna(subset=["recall"]).groupby("attribute"):
        rows.append(
            {
                "attribute": attribute,
                "recall_range": t["recall"].max() - t["recall"].min(),
                "false_pos_rate_range": t["false_pos_rate"].max() - t["false_pos_rate"].min(),
                "calibration_gap_max": (t["mean_score"] - t["base_rate"]).abs().max(),
            }
        )
    return pd.DataFrame(rows).round(3)


def gap_intervals(
    df: pd.DataFrame,
    attribute: str,
    scores: np.ndarray,
    within_module: bool = True,
    capacity: float = CAPACITY,
    n_boot: int = N_BOOTSTRAP,
) -> pd.DataFrame:
    """Each group's difference from the reference group, with bootstrap intervals.

    The reference is set in REFERENCE, or else the largest group. Groups
    under MIN_GROUP are left out.
    """
    groups = df[attribute].astype(str).to_numpy()
    counts = pd.Series(groups).value_counts()
    keep = counts[counts >= MIN_GROUP].index.tolist()
    reference = REFERENCE.get(attribute, keep[0])
    if reference not in keep:
        reference = keep[0]
    keep = [reference] + sorted(g for g in keep if g != reference)
    y = df["at_risk"].to_numpy()
    modules = df["code_module"].to_numpy()
    scores = np.asarray(scores)

    def stat(idx: np.ndarray) -> dict[str, float]:
        flags = flag_students(scores[idx], capacity, groups=modules[idx] if within_module else None)
        g, yy = groups[idx], y[idx]
        ref = _rates(yy[g == reference], flags[g == reference])
        out = {}
        for group in keep[1:]:
            rates = _rates(yy[g == group], flags[g == group])
            for r in RATES:
                out[f"{group}|{r}"] = rates[r] - ref[r]
        return out

    boot = bootstrap(stat, len(df), strata=modules, n_boot=n_boot)
    boot[["group", "rate"]] = boot["statistic"].str.split("|", expand=True)
    boot.insert(0, "reference", reference)
    boot.insert(0, "attribute", attribute)
    boot["excludes_zero"] = (boot["ci_low"] > 0) | (boot["ci_high"] < 0)
    return boot.drop(columns="statistic")[
        [
            "attribute",
            "group",
            "reference",
            "rate",
            "estimate",
            "ci_low",
            "ci_high",
            "excludes_zero",
        ]
    ].round(3)
