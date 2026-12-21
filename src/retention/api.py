"""A FastAPI service that scores students with the trained model.

Run locally:    uv run srm serve
Then open:      http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import MODEL_FEATURES

MODEL_DIR = Path(os.environ.get("SRM_MODEL_DIR", "models"))


@lru_cache(maxsize=1)
def load_model():
    """The model, its probability calibrator and its metadata."""
    model_path, meta_path = MODEL_DIR / "model.joblib", MODEL_DIR / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Run `srm train` first.")
    calibrator_path = MODEL_DIR / "calibrator.joblib"
    calibrator = joblib.load(calibrator_path) if calibrator_path.exists() else None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return joblib.load(model_path), calibrator, meta


class StudentFeatures(BaseModel):
    """What is known about a student on the prediction day."""

    highest_education: Literal[
        "No Formal quals",
        "Lower Than A Level",
        "A Level or Equivalent",
        "HE Qualification",
        "Post Graduate Qualification",
    ]
    code_module: str = Field(description="Module code, e.g. 'BBB'")
    num_of_prev_attempts: int = Field(ge=0, le=20)
    studied_credits: int = Field(gt=0, le=1000)
    registration_day: int | None = Field(
        default=None,
        description="Day registered, counted from the course start (negative = before)",
    )
    clicks_before_start: int = Field(ge=0)
    clicks_to_date: int = Field(ge=0)
    active_days_to_date: int = Field(ge=0)
    resources_to_date: int = Field(ge=0)
    days_since_last_active: int | None = Field(
        default=None, ge=0, description="Leave empty if the student has never been active"
    )
    clicks_last_2_weeks: int = Field(ge=0)
    n_due_to_date: int = Field(ge=0)
    n_submitted_to_date: int = Field(ge=0)
    n_missing_to_date: int = Field(ge=0)
    mean_score_to_date: float | None = Field(default=None, ge=0, le=100)
    n_late_to_date: int = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "highest_education": "A Level or Equivalent",
                "code_module": "BBB",
                "num_of_prev_attempts": 0,
                "studied_credits": 60,
                "registration_day": -40,
                "clicks_before_start": 25,
                "clicks_to_date": 60,
                "active_days_to_date": 6,
                "resources_to_date": 12,
                "days_since_last_active": 9,
                "clicks_last_2_weeks": 8,
                "n_due_to_date": 1,
                "n_submitted_to_date": 0,
                "n_missing_to_date": 1,
                "mean_score_to_date": None,
                "n_late_to_date": 0,
            }
        }
    }


class RiskScore(BaseModel):
    risk: float = Field(description="Calibrated probability of not passing")
    score: float = Field(description="Model score used to rank students")
    flagged: bool = Field(
        description="True if the risk is in the top band for the student's module"
    )
    threshold: float = Field(description="Score threshold for the student's module")


app = FastAPI(
    title="Student early-warning model",
    description=(
        "Scores students on the prediction day for the risk of not passing. "
        "For use alongside staff judgement to offer support, never to disadvantage a student."
    ),
    version="0.2.0",
)


@app.get("/health")
def health() -> dict:
    try:
        load_model()
        return {"status": "ok"}
    except FileNotFoundError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err


@app.get("/model-info")
def model_info() -> dict:
    _, _, meta = load_model()
    keys = (
        "model_name",
        "hyperparameters",
        "calibration_method",
        "cutoff_day",
        "capacity",
        "flag_policy",
        "module_thresholds",
        "evaluation",
    )
    return {k: meta[k] for k in keys}


def _score(students: list[StudentFeatures]) -> list[RiskScore]:
    model, calibrator, meta = load_model()
    frame = pd.DataFrame([s.model_dump() for s in students])[MODEL_FEATURES]
    scores = model.predict_proba(frame)[:, 1]
    risks = calibrator.predict(scores) if calibrator is not None else scores
    # Students are flagged against their own module's threshold (the top share
    # within each module). Unknown modules fall back to the overall threshold.
    thresholds = [meta["module_thresholds"].get(s.code_module, meta["threshold"]) for s in students]
    return [
        RiskScore(
            risk=round(float(r), 4), score=round(float(s), 4), flagged=bool(s >= t), threshold=t
        )
        for r, s, t in zip(risks, scores, thresholds, strict=True)
    ]


@app.post("/predict", response_model=RiskScore)
def predict(student: StudentFeatures) -> RiskScore:
    return _score([student])[0]


@app.post("/predict/batch", response_model=list[RiskScore])
def predict_batch(students: list[StudentFeatures]) -> list[RiskScore]:
    if len(students) > 10_000:
        raise HTTPException(status_code=413, detail="Send at most 10,000 students per request")
    return _score(students)
