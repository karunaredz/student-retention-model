"""Settings for the model: prediction date, features, data split and paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------
# The prediction question
# ---------------------------------------------------------------------
# At day CUTOFF_DAY of a course presentation, which students currently
# enrolled are at risk of NOT passing (they will fail or withdraw)?
CUTOFF_DAY = 28  # end of week 4

# Earlier and later prediction days compared in the report.
CUTOFF_DAYS_TO_COMPARE = (14, 28, 56, 84, 112)

# ---------------------------------------------------------------------
# Honest evaluation: train on earlier presentations, test on a later one
# ---------------------------------------------------------------------
# The model is trained on the 2013 and February 2014 presentations and
# tested on the October 2014 presentations, which it never sees. This
# copies real use: a model built on past cohorts, applied to a new one.
TEST_PRESENTATION = "2014J"

# ---------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------
NUMERIC_FEATURES = [
    "num_of_prev_attempts",
    "studied_credits",
    "registration_day",
    "clicks_before_start",
    "clicks_to_date",
    "active_days_to_date",
    "resources_to_date",
    "days_since_last_active",
    "clicks_last_2_weeks",
    "n_due_to_date",
    "n_submitted_to_date",
    "n_missing_to_date",
    "mean_score_to_date",
    "n_late_to_date",
]
CATEGORICAL_FEATURES = ["highest_education", "code_module"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Personal characteristics are NOT used as model inputs. They are used only
# to check that the model works fairly across groups.
AUDIT_ATTRIBUTES = ["gender", "age_band", "imd_band", "has_disability"]

TARGET = "at_risk"

# ---------------------------------------------------------------------
# Turning scores into action
# ---------------------------------------------------------------------
# Support teams can contact only so many students. The model flags the
# CAPACITY share of students with the highest risk.
CAPACITY = 0.20

# Capacities shown in the capacity curve (share of students contacted).
CAPACITY_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)

# ---------------------------------------------------------------------
# Feature groups, for the ablation study
# ---------------------------------------------------------------------
FEATURE_GROUPS = {
    "background": [
        "num_of_prev_attempts",
        "studied_credits",
        "registration_day",
        "highest_education",
        "code_module",
    ],
    "online_activity": [
        "clicks_before_start",
        "clicks_to_date",
        "active_days_to_date",
        "resources_to_date",
        "days_since_last_active",
        "clicks_last_2_weeks",
    ],
    "coursework": [
        "n_due_to_date",
        "n_submitted_to_date",
        "n_missing_to_date",
        "mean_score_to_date",
        "n_late_to_date",
    ],
}

# ---------------------------------------------------------------------
# Statistical settings
# ---------------------------------------------------------------------
SEED = 20141001  # fixed for reproducibility
N_BOOTSTRAP = 1000  # bootstrap replicates for confidence intervals
CI_LEVEL = 0.95
OUTER_FOLDS = 5  # nested cross-validation: outer folds (model assessment)
INNER_FOLDS = 3  # nested cross-validation: inner folds (tuning)


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def warehouse(self) -> Path:
        return self.root / "data" / "warehouse.duckdb"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def model_file(self) -> Path:
        return self.models / "model.joblib"

    @property
    def calibrator_file(self) -> Path:
        return self.models / "calibrator.joblib"

    @property
    def metadata_file(self) -> Path:
        return self.models / "metadata.json"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"


def default_paths() -> Paths:
    return Paths(root=Path.cwd())
