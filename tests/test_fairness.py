"""The fairness audit on small hand-made examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retention.fairness import MIN_GROUP, audit, gap_intervals, group_metrics, largest_gaps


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


def test_gap_intervals_find_a_built_in_difference():
    rng = np.random.default_rng(5)
    n = 2000
    df = pd.DataFrame(
        {
            "gender": rng.choice(["F", "M"], n, p=[0.4, 0.6]),
            "code_module": rng.choice(["AAA", "BBB"], n),
            "at_risk": rng.integers(0, 2, n),
        }
    )
    # Scores are higher for women at the same risk: more false positives for F.
    scores = df["at_risk"] + 0.8 * (df["gender"] == "F") + rng.normal(0, 1, n)
    gaps = gap_intervals(df, "gender", scores.to_numpy(), n_boot=200).set_index("rate")
    assert gaps.loc["false_pos_rate", "reference"] == "M"
    assert gaps.loc["false_pos_rate", "estimate"] > 0
    assert gaps.loc["false_pos_rate", "excludes_zero"]


def test_reference_group_for_deprivation_is_least_deprived():
    rng = np.random.default_rng(6)
    n = 1200
    df = pd.DataFrame(
        {
            "imd_band": rng.choice(["0-10%", "50-60%", "90-100%"], n, p=[0.5, 0.3, 0.2]),
            "code_module": "AAA",
            "at_risk": rng.integers(0, 2, n),
        }
    )
    gaps = gap_intervals(df, "imd_band", rng.random(n), n_boot=20)
    assert set(gaps["reference"]) == {"90-100%"}
