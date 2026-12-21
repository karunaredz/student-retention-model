"""Leakage-safe features at a prediction day.

THE RULE: a feature may only use information that would be known on the
prediction day (`cutoff`). So:

* online activity is counted only before the cutoff,
* only assessments DUE before the cutoff are counted, and only submissions
  made before the cutoff,
* students who registered after the cutoff, or had already withdrawn before
  it, are left out: on the prediction day they are not students to support.

The final result is used only as the TARGET (what we predict), never as an
input. The SQL reads the clean tables built by learning-analytics-pipeline.
"""

from __future__ import annotations

import duckdb
import pandas as pd

FEATURES_SQL = """
WITH population AS (
    -- Students enrolled on the prediction day.
    SELECT *
    FROM mart.student_outcomes
    WHERE coalesce(registration_day, -999) < $cutoff
      AND (unregistration_day IS NULL OR unregistration_day >= $cutoff)
),
activity AS (
    SELECT
        code_module, code_presentation, id_student,
        sum(clicks) FILTER (WHERE activity_day < 0)              AS clicks_before_start,
        sum(clicks) FILTER (WHERE activity_day >= 0)             AS clicks_to_date,
        count(DISTINCT activity_day) FILTER (WHERE activity_day >= 0) AS active_days_to_date,
        count(DISTINCT id_site)                                  AS resources_to_date,
        max(activity_day)                                        AS last_active_day,
        sum(clicks) FILTER (WHERE activity_day >= $cutoff - 14)  AS clicks_last_2_weeks
    FROM staging.student_vle
    WHERE activity_day < $cutoff
    GROUP BY ALL
),
due AS (
    -- Coursework due before the prediction day.
    SELECT code_module, code_presentation, id_assessment, due_day
    FROM staging.assessments
    WHERE assessment_type <> 'Exam' AND due_day < $cutoff
      AND (NOT $weighted_only OR weight > 0)
),
n_due AS (
    SELECT code_module, code_presentation, count(*) AS n_due_to_date
    FROM due GROUP BY ALL
),
submissions AS (
    SELECT
        d.code_module, d.code_presentation, s.id_student,
        count(*)                                                 AS n_submitted_to_date,
        avg(s.score)                                             AS mean_score_to_date,
        count(*) FILTER (WHERE s.submitted_day > d.due_day)      AS n_late_to_date
    FROM due AS d
    JOIN staging.student_assessments AS s USING (id_assessment)
    WHERE s.submitted_day < $cutoff
    GROUP BY ALL
)
SELECT
    p.code_module,
    p.code_presentation,
    p.id_student,
    -- personal characteristics: for the fairness audit only
    p.gender,
    p.age_band,
    coalesce(p.imd_band, 'Unknown')                              AS imd_band,
    CASE WHEN p.has_disability THEN 'Yes' ELSE 'No' END          AS has_disability,
    -- model inputs
    p.highest_education,
    p.num_of_prev_attempts,
    p.studied_credits,
    p.registration_day,
    coalesce(a.clicks_before_start, 0)                           AS clicks_before_start,
    coalesce(a.clicks_to_date, 0)                                AS clicks_to_date,
    coalesce(a.active_days_to_date, 0)                           AS active_days_to_date,
    coalesce(a.resources_to_date, 0)                             AS resources_to_date,
    $cutoff - a.last_active_day                                  AS days_since_last_active,
    coalesce(a.clicks_last_2_weeks, 0)                           AS clicks_last_2_weeks,
    coalesce(n.n_due_to_date, 0)                                 AS n_due_to_date,
    coalesce(s.n_submitted_to_date, 0)                           AS n_submitted_to_date,
    coalesce(n.n_due_to_date, 0) - coalesce(s.n_submitted_to_date, 0) AS n_missing_to_date,
    s.mean_score_to_date,
    coalesce(s.n_late_to_date, 0)                                AS n_late_to_date,
    -- outcome: the target, and the detail behind it
    p.final_result,
    NOT p.is_pass                                                AS at_risk
FROM population AS p
LEFT JOIN activity AS a USING (code_module, code_presentation, id_student)
LEFT JOIN submissions AS s USING (code_module, code_presentation, id_student)
LEFT JOIN n_due AS n USING (code_module, code_presentation)
ORDER BY p.code_module, p.code_presentation, p.id_student
"""


def build_features(
    con: duckdb.DuckDBPyConnection, cutoff: int, weighted_only: bool = False
) -> pd.DataFrame:
    """Return one row per enrolled student, with features known at day `cutoff`.

    With `weighted_only`, coursework features use only assessments that count
    towards the grade (weight above zero). This is used in a sensitivity
    analysis: practice (formative) assignments can be marked on a different
    scale, which changes what a low score means.
    """
    if not isinstance(cutoff, int) or cutoff < 1:
        raise ValueError("cutoff must be a positive whole number of days")
    df = con.execute(FEATURES_SQL, {"cutoff": cutoff, "weighted_only": weighted_only}).df()
    df["at_risk"] = df["at_risk"].astype(int)
    return df
