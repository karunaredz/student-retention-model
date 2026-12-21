"""The API, with a small model trained on synthetic data."""

from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from retention import api
from retention.calibration import Calibrator
from retention.config import MODEL_FEATURES, TARGET
from retention.model import candidate_models, group_thresholds, threshold_for_capacity

EXAMPLE = api.StudentFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture
def client(tmp_path, monkeypatch, features):
    model = candidate_models()["logistic_regression"]
    model.fit(features[MODEL_FEATURES], features[TARGET])
    scores = model.predict_proba(features[MODEL_FEATURES])[:, 1]
    joblib.dump(model, tmp_path / "model.joblib")
    joblib.dump(Calibrator("platt").fit(scores, features[TARGET]), tmp_path / "calibrator.joblib")
    meta = {
        "model_name": "logistic_regression",
        "hyperparameters": {},
        "calibration_method": "platt",
        "cutoff_day": 28,
        "capacity": 0.2,
        "flag_policy": "top share within each module",
        "threshold": threshold_for_capacity(scores),
        "module_thresholds": group_thresholds(scores, features["code_module"].to_numpy()),
        "evaluation": {"auc": 0.7},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api.load_model.cache_clear()
    yield TestClient(api.app), meta
    api.load_model.cache_clear()


def test_health(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}


def test_health_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api.load_model.cache_clear()
    assert TestClient(api.app).get("/health").status_code == 503
    api.load_model.cache_clear()


def test_model_info(client):
    c, meta = client
    info = c.get("/model-info").json()
    assert info["model_name"] == "logistic_regression"
    assert info["module_thresholds"].keys() == meta["module_thresholds"].keys()


def test_predict_uses_the_module_threshold(client):
    c, meta = client
    out = c.post("/predict", json={**EXAMPLE, "code_module": "BBB"}).json()
    assert 0 <= out["risk"] <= 1
    assert out["threshold"] == pytest.approx(meta["module_thresholds"]["BBB"])
    assert out["flagged"] == (out["score"] >= out["threshold"])


def test_unknown_module_falls_back_to_the_overall_threshold(client):
    c, meta = client
    out = c.post("/predict", json={**EXAMPLE, "code_module": "ZZZ"}).json()
    assert out["threshold"] == pytest.approx(meta["threshold"])


def test_batch(client):
    c, _ = client
    out = c.post("/predict/batch", json=[EXAMPLE] * 3).json()
    assert len(out) == 3


@pytest.mark.parametrize(
    "change",
    [
        {"clicks_to_date": -1},
        {"highest_education": "Doctorate"},
        {"mean_score_to_date": 120},
    ],
)
def test_bad_input_is_rejected(client, change):
    c, _ = client
    assert c.post("/predict", json={**EXAMPLE, **change}).status_code == 422
