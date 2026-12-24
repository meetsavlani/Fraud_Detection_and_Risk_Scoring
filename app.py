"""Fraud risk scoring REST API.

Run:   uvicorn app:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs

The trained pipeline (feature engineering + preprocessing + calibrated model)
is loaded ONCE at startup. Requests only call predict_proba, so serving uses
exactly the transformations fitted during training and never retrains.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import config

log = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_PATH = Path(os.getenv("MODEL_PATH", config.MODEL_PATH))
MAX_BATCH_SIZE = 1000

# Populated at startup from the saved model bundle.
STATE: dict = {"model": None, "metadata": None, "error": None}


def load_model(path: Path = MODEL_PATH) -> None:
    try:
        bundle = joblib.load(path)
        STATE.update(model=bundle["model"], metadata=bundle["metadata"], error=None)
        log.info("model loaded from %s (%s)", path, bundle["metadata"]["model_family"])
    except Exception as exc:  # keep the service up so /health can report the problem
        STATE.update(model=None, metadata=None, error=f"{type(exc).__name__}: {exc}")
        log.error("could not load model from %s: %s", path, exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Fraud Detection & Risk Scoring API",
    version="1.0.0",
    description=(
        "Scores card / bank transactions with a calibrated fraud probability.\n\n"
        "Risk bands (thresholds chosen on the 2023 validation year, see /health):\n"
        "* **LOW**: p < review_threshold, decision **APPROVE**\n"
        "* **MEDIUM**: review_threshold <= p < high_risk_threshold, decision **REVIEW** (step-up check)\n"
        "* **HIGH**: p >= high_risk_threshold, decision **REVIEW** (priority manual review)"
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    """One transaction. All model inputs are required: for a risk decision we
    prefer an explicit 422 over silently imputing a missing value."""

    # strict: no silent type coercion ("250" is not a number, 1 is not a bool);
    # forbid: unknown / misspelled fields are rejected instead of ignored.
    model_config = ConfigDict(strict=True, extra="forbid", json_schema_extra={"example": {
        "transaction_id": "TXN-DEMO-1",
        "transaction_amount": 249.50, "account_balance": 1200.00,
        "merchant_category": "Crypto Exchange", "payment_method": "Credit Card",
        "device_type": "Mobile", "hour_of_day": 2, "is_weekend": False,
        "customer_age": 29, "credit_score": 640, "account_age_years": 0.5,
        "num_prev_transactions": 140, "transaction_freq_monthly": 22,
        "distance_from_home_km": 85.0, "time_since_last_txn_hrs": 0.3,
        "is_international": True, "failed_attempts": 3, "pin_changed_recently": True,
    }})

    transaction_id: Optional[str] = Field(None, max_length=64, description="Echoed back; not used by the model")
    transaction_amount: float = Field(..., gt=0, le=1_000_000, description="Amount of this transaction")
    account_balance: float = Field(..., ge=0, description="Balance before the transaction")
    merchant_category: str
    payment_method: str
    device_type: str
    hour_of_day: int = Field(..., ge=0, le=23)
    is_weekend: bool
    customer_age: int = Field(..., ge=18, le=120, description="Customer age in years")
    credit_score: int = Field(..., ge=300, le=850)
    account_age_years: float = Field(..., ge=0, le=100)
    num_prev_transactions: int = Field(..., ge=0)
    transaction_freq_monthly: int = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0, le=25_000)
    time_since_last_txn_hrs: float = Field(..., ge=0)
    is_international: bool
    failed_attempts: int = Field(..., ge=0, le=100, description="Failed attempts before this one")
    pin_changed_recently: bool

    @field_validator("merchant_category", "payment_method", "device_type")
    @classmethod
    def known_category(cls, value: str, info):
        meta = STATE["metadata"]
        if meta is None:  # no model -> endpoint answers 503 anyway
            return value
        allowed = meta["categories"][info.field_name]
        if value not in allowed:
            raise ValueError(f"unknown {info.field_name} {value!r}; allowed: {allowed}")
        return value


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    transaction_id: Optional[str] = None
    fraud_probability: float
    risk_band: str
    decision: str


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]
    summary: dict


# ---------------------------------------------------------------------------
# Error handling: 400 for unparseable JSON, 422 for schema violations
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    errors = jsonable_encoder(exc.errors())
    if any(e.get("type") == "json_invalid" for e in errors):
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"detail": "Malformed JSON body", "errors": errors})
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        content={"detail": "Invalid request", "errors": errors})


def model_unavailable() -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        content={"detail": "Model not loaded", "error": STATE["error"]})


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def assign_risk(probability: float, thresholds: dict) -> tuple[str, str]:
    if probability >= thresholds["high_risk_threshold"]:
        return "HIGH", "REVIEW"
    if probability >= thresholds["review_threshold"]:
        return "MEDIUM", "REVIEW"
    return "LOW", "APPROVE"


def score(transactions: list[Transaction]) -> list[Prediction]:
    rows = [t.model_dump(exclude={"transaction_id"}) for t in transactions]
    frame = pd.DataFrame(rows, columns=config.RAW_FEATURES)
    for col in config.BINARY_FEATURES:
        frame[col] = frame[col].astype(int)  # model was trained on 0/1
    probabilities = STATE["model"].predict_proba(frame)[:, 1]
    thresholds = STATE["metadata"]["thresholds"]
    out = []
    for t, p in zip(transactions, probabilities):
        band, decision = assign_risk(float(p), thresholds)
        out.append(Prediction(transaction_id=t.transaction_id, fraud_probability=round(float(p), 4),
                              risk_band=band, decision=decision))
    return out


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    meta = STATE["metadata"]
    if STATE["model"] is None:
        return JSONResponse(status_code=503, content={
            "status": "unavailable", "model_loaded": False, "error": STATE["error"]})
    return {
        "status": "ok",
        "model_loaded": True,
        "model_family": meta["model_family"],
        "trained_at": meta["trained_at"],
        "thresholds": {"review_threshold": meta["thresholds"]["review_threshold"],
                       "high_risk_threshold": meta["thresholds"]["high_risk_threshold"]},
    }


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    if STATE["model"] is None:
        return model_unavailable()
    return score([transaction])[0]


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    """All-or-nothing: if any transaction is invalid the whole batch is rejected
    with 422 and the error `loc` points at the offending index."""
    if STATE["model"] is None:
        return model_unavailable()
    predictions = score(batch.transactions)
    bands = pd.Series([p.risk_band for p in predictions]).value_counts().to_dict()
    return BatchResponse(count=len(predictions), predictions=predictions,
                         summary={band: int(bands.get(band, 0)) for band in ("LOW", "MEDIUM", "HIGH")})
