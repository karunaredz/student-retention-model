"""Fairness audit: does the model work equally well across student groups?

Personal characteristics are not model inputs, but a model can still treat
groups differently through other features. For each group this module reports:

* base_rate      share of students who were actually at risk
* flag_rate      share flagged by the model
* recall         share of at-risk students who were flagged (missed = 1 - recall)
* false_pos_rate share of not-at-risk students who were flagged anyway
* precision      share of flagged students who were actually at risk
* mean_score vs base_rate, a simple check of calibration within the group

Small groups (fewer than MIN_GROUP students) are reported without rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_GROUP = 50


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
            pos, neg = g["y"] == 1, g["y"] == 0
            row.update(
                base_rate=g["y"].mean(),
                mean_score=g["score"].mean(),
                flag_rate=g["flag"].mean(),
                recall=(g["flag"] & pos).sum() / max(pos.sum(), 1),
                false_pos_rate=(g["flag"] & neg).sum() / max(neg.sum(), 1),
                precision=(g["flag"] & pos).sum() / max(g["flag"].sum(), 1),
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
