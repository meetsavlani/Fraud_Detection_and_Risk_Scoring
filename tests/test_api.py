"""API tests: valid input, validation errors, batch behaviour, restart.

Run:  pytest -q
Requires the trained model at models/fraud_model.joblib (python -m src.train).
"""
from __future__ import annotations

import copy
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app as api

ROOT = Path(__file__).resolve().parents[1]

VALID = {
    "transaction_id": "T1",
    "transaction_amount": 249.50, "account_balance": 1200.00,
    "merchant_category": "Crypto Exchange", "payment_method": "Credit Card",
    "device_type": "Mobile", "hour_of_day": 2, "is_weekend": False,
    "customer_age": 29, "credit_score": 640, "account_age_years": 0.5,
    "num_prev_transactions": 140, "transaction_freq_monthly": 22,
    "distance_from_home_km": 85.0, "time_since_last_txn_hrs": 0.3,
    "is_international": True, "failed_attempts": 3, "pin_changed_recently": True,
}
LOW_RISK = {**VALID, "transaction_id": "T2", "merchant_category": "Grocery", "hour_of_day": 14,
            "is_international": False, "failed_attempts": 0, "pin_changed_recently": False,
            "time_since_last_txn_hrs": 12.0, "transaction_amount": 35.0}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:  # "with" runs the startup (model loading)
        yield c


# ---------------------------------------------------------------- health ---
def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["thresholds"]["review_threshold"] <= body["thresholds"]["high_risk_threshold"]


# ---------------------------------------------------------- single valid ---
def test_predict_valid_transaction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"transaction_id", "fraud_probability", "risk_band", "decision"}
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["risk_band"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["decision"] in {"APPROVE", "REVIEW"}
    assert body["transaction_id"] == "T1"


def test_prediction_comes_from_model_not_constant(client):
    """Many red flags must score higher than a plain daytime grocery purchase."""
    risky = client.post("/predict", json=VALID).json()
    safe = client.post("/predict", json=LOW_RISK).json()
    assert risky["fraud_probability"] > safe["fraud_probability"]
    assert risky["decision"] == "REVIEW"
    assert safe["decision"] == "APPROVE"


def test_band_and_decision_follow_documented_thresholds(client):
    th = client.get("/health").json()["thresholds"]
    for payload in (VALID, LOW_RISK):
        p = client.post("/predict", json=payload).json()
        expected = ("HIGH" if p["fraud_probability"] >= th["high_risk_threshold"]
                    else "MEDIUM" if p["fraud_probability"] >= th["review_threshold"] else "LOW")
        assert p["risk_band"] == expected
        assert p["decision"] == ("APPROVE" if expected == "LOW" else "REVIEW")


def test_api_matches_offline_pipeline(client):
    """Serving must apply exactly the training-time preprocessing."""
    import pandas as pd
    from src import config
    row = {k: v for k, v in VALID.items() if k != "transaction_id"}
    for col in config.BINARY_FEATURES:
        row[col] = int(row[col])
    offline = api.STATE["model"].predict_proba(pd.DataFrame([row])[config.RAW_FEATURES])[0, 1]
    online = client.post("/predict", json=VALID).json()["fraud_probability"]
    assert online == pytest.approx(offline, abs=1e-4)


def test_transaction_id_is_optional(client):
    payload = {k: v for k, v in VALID.items() if k != "transaction_id"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200 and r.json()["transaction_id"] is None


# ------------------------------------------------------ validation errors ---
@pytest.mark.parametrize("field", ["transaction_amount", "merchant_category", "hour_of_day", "failed_attempts"])
def test_missing_field_returns_422(client, field):
    payload = {k: v for k, v in VALID.items() if k != field}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert any(e["loc"][-1] == field and e["type"] == "missing" for e in r.json()["errors"])


@pytest.mark.parametrize("field,value", [
    ("transaction_amount", "two hundred"),   # string instead of number
    ("transaction_amount", "249.50"),        # numeric string is not silently coerced
    ("hour_of_day", 2.5),                    # float instead of int
    ("is_international", "yes"),             # string instead of bool
    ("is_weekend", 1),                       # int instead of bool
    ("merchant_category", 123),              # number instead of string
])
def test_wrong_type_returns_422(client, field, value):
    r = client.post("/predict", json={**VALID, field: value})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("field,value", [
    ("transaction_amount", -10), ("transaction_amount", 0), ("hour_of_day", 24),
    ("credit_score", 900), ("customer_age", 12), ("failed_attempts", -1),
])
def test_out_of_range_returns_422(client, field, value):
    assert client.post("/predict", json={**VALID, field: value}).status_code == 422


def test_unknown_category_returns_422(client):
    r = client.post("/predict", json={**VALID, "merchant_category": "Casino"})
    assert r.status_code == 422
    assert "allowed" in r.text


def test_unknown_extra_field_returns_422(client):
    assert client.post("/predict", json={**VALID, "amout": 10}).status_code == 422


def test_malformed_json_returns_400(client):
    r = client.post("/predict", content=b'{"transaction_amount": 12,', headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_null_value_returns_422(client):
    assert client.post("/predict", json={**VALID, "credit_score": None}).status_code == 422


# ------------------------------------------------------------------ batch ---
def test_batch_prediction(client):
    r = client.post("/predict-batch", json={"transactions": [VALID, LOW_RISK, VALID]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3 and len(body["predictions"]) == 3
    assert [p["transaction_id"] for p in body["predictions"]] == ["T1", "T2", "T1"]
    assert sum(body["summary"].values()) == 3


def test_batch_matches_single_predictions(client):
    batch = client.post("/predict-batch", json={"transactions": [VALID, LOW_RISK]}).json()["predictions"]
    singles = [client.post("/predict", json=t).json() for t in (VALID, LOW_RISK)]
    assert batch == singles


def test_empty_batch_returns_422(client):
    r = client.post("/predict-batch", json={"transactions": []})
    assert r.status_code == 422


@pytest.mark.parametrize("body", [{}, [], {"transactions": "nope"}, {"transactions": [1, 2]}, {"items": [VALID]}])
def test_malformed_batch_returns_422(client, body):
    assert client.post("/predict-batch", json=body).status_code == 422


def test_batch_with_one_invalid_item_points_at_index(client):
    bad = copy.deepcopy(VALID)
    del bad["credit_score"]
    r = client.post("/predict-batch", json={"transactions": [VALID, bad]})
    assert r.status_code == 422
    assert any(e["loc"][:3] == ["body", "transactions", 1] for e in r.json()["errors"])


def test_batch_too_large_returns_422(client):
    r = client.post("/predict-batch", json={"transactions": [VALID] * (api.MAX_BATCH_SIZE + 1)})
    assert r.status_code == 422


# ------------------------------------------------------- model unavailable ---
def test_missing_model_gives_503(client, tmp_path):
    """If the model file cannot be loaded the service stays up and says so."""
    api.load_model(tmp_path / "does_not_exist.joblib")
    try:
        health = client.get("/health")
        assert health.status_code == 503 and health.json()["model_loaded"] is False
        assert client.post("/predict", json=VALID).status_code == 503
        assert client.post("/predict-batch", json={"transactions": [VALID]}).status_code == 503
    finally:
        api.load_model()  # restore the real model for the remaining tests
    assert client.get("/health").status_code == 200


# ---------------------------------------------------------------- restart ---
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(port: int) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("server did not become healthy")


def test_api_works_after_restart():
    """Start a real uvicorn process, stop it, start it again: the model is
    reloaded from disk and gives identical predictions (no retraining)."""
    port = _free_port()
    results = []
    for _ in range(2):
        proc = _start_server(port)
        try:
            r = httpx.post(f"http://127.0.0.1:{port}/predict", json=VALID, timeout=10)
            assert r.status_code == 200
            results.append(r.json())
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    assert results[0] == results[1]
