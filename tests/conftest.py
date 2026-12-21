"""Shared test fixtures: a tiny warehouse and a small synthetic feature table.

The tiny warehouse has the same tables and columns that
learning-analytics-pipeline builds, with a handful of hand-made students whose
correct features are easy to work out by hand.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from retention.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

WAREHOUSE_SQL = """
CREATE SCHEMA mart;
CREATE SCHEMA staging;

CREATE TABLE mart.student_outcomes (
    code_module VARCHAR, code_presentation VARCHAR, id_student INTEGER,
    gender VARCHAR, highest_education VARCHAR, imd_band VARCHAR, age_band VARCHAR,
    num_of_prev_attempts INTEGER, studied_credits INTEGER, has_disability BOOLEAN,
    registration_day INTEGER, unregistration_day INTEGER,
    final_result VARCHAR, is_pass BOOLEAN
);
INSERT INTO mart.student_outcomes VALUES
    -- 1: active, submitted the first assignment on time, passed
    ('AAA', '2013J', 1, 'F', 'A Level or Equivalent', '50-60%', '0-35',  0,  60, false, -30, NULL, 'Pass', true),
    -- 2: never active, missed the first assignment, withdrew later (day 60)
    ('AAA', '2013J', 2, 'M', 'Lower Than A Level',    NULL,     '35-55', 1, 120, true,  -10, 60,   'Withdrawn', false),
    -- 3: registered after the prediction day: NOT in the population
    ('AAA', '2013J', 3, 'F', 'HE Qualification',      '90-100%', '0-35', 0,  60, false,  40, NULL, 'Pass', true),
    -- 4: withdrew before the prediction day: NOT in the population
    ('AAA', '2013J', 4, 'M', 'A Level or Equivalent', '20-30%', '0-35',  0,  60, false, -20, 10,   'Withdrawn', false),
    -- 5: submitted late (after the due day, before the cutoff), failed
    ('AAA', '2013J', 5, 'F', 'Lower Than A Level',    '0-10%',  '55<=',  0,  60, false, -5,  NULL, 'Fail', false);

CREATE TABLE staging.assessments (
    id_assessment INTEGER, code_module VARCHAR, code_presentation VARCHAR,
    assessment_type VARCHAR, due_day INTEGER, weight DOUBLE
);
INSERT INTO staging.assessments VALUES
    (101, 'AAA', '2013J', 'TMA',  20,  20),  -- due before the cutoff (28)
    (102, 'AAA', '2013J', 'TMA',  50,  30),  -- due after the cutoff
    (103, 'AAA', '2013J', 'Exam', 25, 100);  -- exams are never counted

CREATE TABLE staging.student_assessments (
    id_assessment INTEGER, id_student INTEGER, submitted_day INTEGER,
    is_banked BOOLEAN, score DOUBLE
);
INSERT INTO staging.student_assessments VALUES
    (101, 1, 18, false, 80),
    (102, 1, 48, false, 30),   -- after the cutoff: must be ignored
    (101, 5, 24, false, 55);   -- late (due day 20)

CREATE TABLE staging.student_vle (
    code_module VARCHAR, code_presentation VARCHAR, id_student INTEGER,
    id_site INTEGER, activity_day INTEGER, clicks HUGEINT
);
INSERT INTO staging.student_vle VALUES
    ('AAA', '2013J', 1, 1, -3,  5),   -- before the course starts
    ('AAA', '2013J', 1, 2,  2, 10),
    ('AAA', '2013J', 1, 3, 20,  4),   -- inside the last two weeks
    ('AAA', '2013J', 1, 3, 20,  1),   -- same day, same resource
    ('AAA', '2013J', 5, 2,  5,  7);
"""

CUTOFF = 28


@pytest.fixture
def warehouse() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(WAREHOUSE_SQL)
    yield con
    con.close()


def synthetic_features(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A feature table shaped like the real one, where risk depends on activity."""
    rng = np.random.default_rng(seed)
    modules = rng.choice(["AAA", "BBB", "CCC"], size=n)
    df = pd.DataFrame(
        {
            "code_module": modules,
            "code_presentation": rng.choice(["2013J", "2014B", "2014J"], size=n),
            "id_student": np.arange(n),
            "gender": rng.choice(["F", "M"], size=n),
            "age_band": rng.choice(["0-35", "35-55"], size=n),
            "imd_band": rng.choice(["0-10%", "50-60%"], size=n),
            "has_disability": rng.choice(["No", "Yes"], size=n, p=[0.9, 0.1]),
            "highest_education": rng.choice(
                ["Lower Than A Level", "A Level or Equivalent", "HE Qualification"], size=n
            ),
        }
    )
    for col in NUMERIC_FEATURES:
        df[col] = rng.poisson(5, size=n).astype(float)
    df["active_days_to_date"] = rng.poisson(8, size=n)
    df.loc[rng.random(n) < 0.2, "mean_score_to_date"] = np.nan
    logit = 1.0 - 0.3 * df["active_days_to_date"] + 0.5 * df["n_missing_to_date"].clip(0, 3)
    df["at_risk"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    assert set(CATEGORICAL_FEATURES) <= set(df.columns)
    return df


@pytest.fixture
def features() -> pd.DataFrame:
    return synthetic_features()
