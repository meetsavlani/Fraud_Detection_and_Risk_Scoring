"""Live demo against a running API.

    uvicorn app:app --port 8000        # terminal 1
    python scripts/demo.py             # terminal 2

Sends: health check, a high-risk and a low-risk transaction, a batch of real
2024 test rows (if the CSV is present), and a few invalid requests.
"""
import json
import sys
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]

RISKY = {
    "transaction_id": "DEMO-RISKY", "transaction_amount": 249.50, "account_balance": 1200.00,
    "merchant_category": "Crypto Exchange", "payment_method": "Credit Card", "device_type": "Mobile",
    "hour_of_day": 2, "is_weekend": False, "customer_age": 29, "credit_score": 640,
    "account_age_years": 0.5, "num_prev_transactions": 140, "transaction_freq_monthly": 22,
    "distance_from_home_km": 85.0, "time_since_last_txn_hrs": 0.3, "is_international": True,
    "failed_attempts": 3, "pin_changed_recently": True,
}
SAFE = {**RISKY, "transaction_id": "DEMO-SAFE", "merchant_category": "Grocery", "hour_of_day": 14,
        "is_international": False, "failed_attempts": 0, "pin_changed_recently": False,
        "time_since_last_txn_hrs": 12.0, "transaction_amount": 35.0}


def show(title, response):
    print(f"\n=== {title}  ->  HTTP {response.status_code}")
    body = response.json()
    text = json.dumps(body, indent=2)
    print(text if len(text) < 1500 else text[:1500] + "\n  ...")


def real_rows(n=8):
    csv = ROOT / "data" / "bank_fraud.csv"
    if not csv.exists():
        return None
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from src import config
    df = pd.read_csv(csv, nrows=200_000)
    df = df[df.transaction_date >= config.TEST_START]
    sample = pd.concat([df[df.is_fraud == 1].head(n // 2), df[df.is_fraud == 0].head(n // 2)])
    rows = []
    for _, r in sample.iterrows():
        row = {c: r[c].item() if hasattr(r[c], "item") else r[c] for c in config.RAW_FEATURES}
        for b in config.BINARY_FEATURES:
            row[b] = bool(row[b])
        row["transaction_id"] = f"{r.transaction_id} (true label: {'FRAUD' if r.is_fraud else 'legit'})"
        rows.append(row)
    return rows


with httpx.Client(base_url=BASE, timeout=30) as c:
    show("GET /health", c.get("/health"))
    show("POST /predict  (night, crypto, 3 failed attempts, international)", c.post("/predict", json=RISKY))
    show("POST /predict  (daytime grocery, no red flags)", c.post("/predict", json=SAFE))
    rows = real_rows()
    if rows:
        show("POST /predict-batch  (real 2024 test transactions)", c.post("/predict-batch", json={"transactions": rows}))
    show("POST /predict  missing field", c.post("/predict", json={k: v for k, v in RISKY.items() if k != "credit_score"}))
    show("POST /predict  wrong type", c.post("/predict", json={**RISKY, "transaction_amount": "lots"}))
    show("POST /predict-batch  empty", c.post("/predict-batch", json={"transactions": []}))
    show("POST /predict  malformed JSON", c.post("/predict", content=b"{bad json", headers={"Content-Type": "application/json"}))
