"""The fairness audit on small hand-made examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retention.fairness import MIN_GROUP, audit, group_metrics, largest_gaps


def toy(n_per_group: int = 100) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Group F: half at risk, all at-risk students flagged, no false positives.
    Group M: half at risk, none flagged."""
    half = n_per_group // 2
    df = pd.DataFrame(
        {
            "gender": ["F"] * n_per_group + ["M"] * n_per_group,
            "at_risk": ([1] * half + [0] * half) * 2,
        }
    )
    flags = np.array([True] * half + [False] * half + [False] * n_per_group)
    scores = np.where(flags, 0.9, 0.3)
    return df, scores, flags


def test_group_rates():
    df, scores, flags = toy()
    m = group_metrics(df, "gender", scores, flags).set_index("group")
    assert m.loc["F", "recall"] == 1.0
    assert m.loc["F", "false_pos_rate"] == 0.0
    assert m.loc["F", "precision"] == 1.0
    assert m.loc["M", "recall"] == 0.0
    assert m.loc["M", "flag_rate"] == 0.0


def test_small_groups_get_no_rates():
    df, scores, flags = toy()
    df.loc[: MIN_GROUP - 2, "gender"] = "X"  # a group smaller than MIN_GROUP
    m = group_metrics(df, "gender", scores, flags).set_index("group")
    assert m.loc["X", "n"] < MIN_GROUP
    assert pd.isna(m.loc["X", "recall"])


def test_audit_and_largest_gaps():
    df, scores, flags = toy()
    table = audit(df, ["gender"], scores, flags)
    assert table["recall_gap"].tolist() == pytest.approx([0.5, -0.5])
    gaps = largest_gaps(table).set_index("attribute")
    assert gaps.loc["gender", "recall_range"] == 1.0
    assert gaps.loc["gender", "false_pos_rate_range"] == 0.0
