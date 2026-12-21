"""The features must use only what is known on the prediction day."""

from __future__ import annotations

import pandas as pd
import pytest

from retention.features import build_features

from .conftest import CUTOFF


def by_student(con) -> pd.DataFrame:
    return build_features(con, CUTOFF).set_index("id_student")


def test_population_excludes_late_registrations_and_early_withdrawals(warehouse):
    df = by_student(warehouse)
    assert sorted(df.index) == [1, 2, 5]  # 3 registered late, 4 withdrew early


def test_activity_is_counted_only_before_the_cutoff(warehouse):
    s1 = by_student(warehouse).loc[1]
    assert s1["clicks_before_start"] == 5
    assert s1["clicks_to_date"] == 15  # 10 + 4 + 1
    assert s1["active_days_to_date"] == 2  # days 2 and 20
    assert s1["days_since_last_active"] == CUTOFF - 20
    assert s1["clicks_last_2_weeks"] == 5  # day 20 only


def test_later_activity_does_not_change_features(warehouse):
    before = build_features(warehouse, CUTOFF)
    warehouse.execute(
        "INSERT INTO staging.student_vle VALUES ('AAA', '2013J', 2, 9, 30, 500), "
        "('AAA', '2013J', 1, 9, 28, 999)"
    )
    warehouse.execute("INSERT INTO staging.student_assessments VALUES (101, 2, 29, false, 99)")
    after = build_features(warehouse, CUTOFF)
    pd.testing.assert_frame_equal(before, after)


def test_coursework_counts_only_what_was_due_and_submitted_before_the_cutoff(warehouse):
    df = by_student(warehouse)
    assert (df["n_due_to_date"] == 1).all()  # assessment 101 only; 102 is later, 103 is an exam
    assert df.loc[1, "n_submitted_to_date"] == 1
    assert df.loc[1, "mean_score_to_date"] == 80  # the later score of 30 is ignored
    assert df.loc[2, "n_missing_to_date"] == 1
    assert df.loc[5, "n_late_to_date"] == 1
    assert pd.isna(df.loc[2, "mean_score_to_date"])


def test_inactive_student_gets_zero_activity(warehouse):
    s2 = by_student(warehouse).loc[2]
    assert s2["clicks_to_date"] == 0
    assert pd.isna(s2["days_since_last_active"])


def test_target_is_not_passing(warehouse):
    df = by_student(warehouse)
    assert df.loc[1, "at_risk"] == 0
    assert df.loc[2, "at_risk"] == 1  # withdrew after the cutoff
    assert df.loc[5, "at_risk"] == 1  # failed


def test_unknown_deprivation_band_is_labelled(warehouse):
    assert by_student(warehouse).loc[2, "imd_band"] == "Unknown"


@pytest.mark.parametrize("bad", [0, -5, 2.5])
def test_bad_cutoff_is_rejected(warehouse, bad):
    with pytest.raises(ValueError):
        build_features(warehouse, bad)


def test_graded_only_ignores_practice_assignments(warehouse):
    warehouse.execute("UPDATE staging.assessments SET weight = 0 WHERE id_assessment = 101")
    df = build_features(warehouse, CUTOFF, weighted_only=True).set_index("id_student")
    assert (df["n_due_to_date"] == 0).all()
    assert df["mean_score_to_date"].isna().all()
    # The default still counts it.
    assert (build_features(warehouse, CUTOFF)["n_due_to_date"] == 1).all()
