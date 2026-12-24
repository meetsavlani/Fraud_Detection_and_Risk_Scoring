# Fraud Detection & Risk Scoring Platform

An end-to-end machine learning system that scores bank transactions for fraud risk. It covers data
cleaning, leakage checks, EDA, a reusable preprocessing pipeline, model training and comparison, a
calibrated probability with decision thresholds, a FastAPI service, and automated tests.

| | |
|---|---|
| **Dataset** | [Bank Transaction Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/nafiulislam490/bank-transaction-fraud-detection-dataset): 1,000,000 transactions, 2020-2024, 5.53% fraud |
| **Selected model** | HistGradientBoosting (class-weighted, Platt-calibrated) |
| **Test year 2024 (unseen)** | ROC-AUC **0.729**, PR-AUC **0.126** (baseline 0.055), recall **50.6%** at the REVIEW threshold |
| **API** | `GET /health`, `POST /predict`, `POST /predict-batch` |
| **Tests** | 43 passing (API, validation, batch, restart, preprocessing / leakage) |

**Supporting documents**
* [`reports/evaluation_report.md`](reports/evaluation_report.md): full metrics, confusion matrices, threshold justification, failure analysis.
* [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): exploratory data analysis with visualisations and findings.

---

## 1. Architecture

```
 data/bank_fraud.csv
        │
        ▼
 src/data.py ── clean (dedupe, invalid → NaN) ── time split: train 2020-22 │ validation 2023 │ test 2024
        │
        ▼
 src/preprocessing.py   one sklearn Pipeline, fitted on TRAIN only
   FeatureEngineer (is_night, amount_to_balance_ratio, log_amount, multiple_failed_attempts,
                    rapid_succession, risk_signal_count, ...)
   → ColumnTransformer (median impute [+ scale]  |  most-frequent impute + one-hot)
        │
        ▼
 src/train.py   LR / RF / HGB, tuned on VALIDATION by PR-AUC → best calibrated (sigmoid) on VALIDATION
                → thresholds chosen on VALIDATION → models/fraud_model.joblib + model_metadata.json
        │
        ▼
 src/evaluate.py   every model scored ONCE on TEST 2024 → reports/evaluation_report.md, metrics.json, figures/
        │
        ▼
 app.py (FastAPI)   loads the pipeline + thresholds at startup → /predict, /predict-batch
```

Preprocessing and the model are saved as **one object**, so the API runs exactly the training-time
transformations, and no statistic is ever learned from validation or test data.

## 2. Project structure

```
├── app.py                      FastAPI service
├── src/
│   ├── config.py               paths, feature lists, dropped columns, split dates
│   ├── data.py                 loading, cleaning, time-based split
│   ├── preprocessing.py        FeatureEngineer + ColumnTransformer pipeline
│   ├── train.py                tuning, model selection, calibration, thresholds, saving
│   ├── evaluate.py             one-time test evaluation, report and figures
│   └── make_processed_data.py  writes the final processed dataset to data/processed_data.csv
├── notebooks/01_eda.ipynb      EDA (executed, with outputs)
├── models/
│   ├── fraud_model.joblib      selected model + preprocessing + metadata (93 KB)
│   ├── model_metadata.json     thresholds, categories, ranges, hyperparameters (human-readable)
│   └── candidates/             best model of each family (+ dummy baseline) for comparison
├── reports/
│   ├── evaluation_report.md    metrics, confusion matrices, threshold justification
│   ├── metrics.json, training_summary.json, train_log.txt
│   └── figures/                EDA + evaluation plots
├── tests/
│   ├── test_api.py             endpoints, validation, batch, 503, restart
│   └── test_preprocessing.py   cleaning, leakage guards, split, feature engineering
├── scripts/demo.py             live demo against a running API
├── data/
│   ├── README.md               dataset download instructions (data files not committed)
│   ├── bank_fraud.csv          raw Kaggle CSV (you download it)
│   └── processed_data.csv      generated: cleaned + engineered data with a train/validation/test column
└── requirements.txt
```

This differs from the suggested layout in two ways. `config.py` and `data.py` were added so that every
script shares one definition of features, dropped columns and split dates. `models/candidates/` keeps
the runner-up models so the comparison can be reproduced without retraining.

## 3. Setup

Requires Python 3.12 (tested on 3.12.1, Windows 11).

```bash
git clone https://github.com/meetsavlani/Fraud_Detection_and_Risk_Scoring.git
cd Fraud_Detection_and_Risk_Scoring
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset and save it as `data/bank_fraud.csv` (see [`data/README.md`](data/README.md)).
The trained model is already committed, so **the API and the API tests work without the dataset.**

## 4. Running everything

| Step | Command | Time | Needs CSV |
|---|---|---|---|
| EDA notebook | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` (run from `notebooks/`, or open it in Jupyter) | ~1 min | yes |
| Train + tune + save | `python -m src.train` | ~4 min | yes |
| Evaluate on test 2024 | `python -m src.evaluate` | ~2 min | yes |
| Save processed data | `python -m src.make_processed_data` → `data/processed_data.csv` | ~1 min | yes |
| Run tests | `pytest -q` | ~20 s | no (preprocessing and API tests use the committed model) |
| Start API | `uvicorn app:app --host 0.0.0.0 --port 8000` | | no |
| Live demo | `python scripts/demo.py` (with the API running) | | optional |

Interactive API docs (Swagger UI) are at **http://localhost:8000/docs**.

Training is deterministic (`random_state=42`). Re-running `python -m src.train` reproduces the same
model, metrics and thresholds.

## 5. Data and preprocessing decisions (summary)

| Decision | Reason |
|---|---|
| Drop `fraud_type` | **Target leakage**: it is set only for fraud rows and is known only after an investigation. |
| Drop `transaction_id`, `customer_id` | Identifiers. No customer-level fraud clustering (3.28% repeat-fraud customers vs 3.20% expected by chance). |
| Drop `country`, `city` | Inconsistent: every city appears in every country (synthetic). `is_international` keeps the geographic signal. |
| Drop raw date/time; re-derive `is_night` from `hour_of_day` | No day-of-week or seasonal effect; the API then needs only the hour. |
| Time-based split 2020-22 / 2023 / 2024 | Mimics production (score the future). Fraud rate is stable per year (5.49-5.58%), so no stratification is needed. |
| Keep outliers; `log1p` amounts | Extreme amounts can be the fraud signal. Trees are scale-invariant. |
| Engineered features | `is_night`, `multiple_failed_attempts` (≥ 2), `rapid_succession` (< 1 h), `amount_to_balance_ratio`, log amounts, `risk_signal_count`. Step effects that the EDA found on the training years. |
| One-hot encoding, `handle_unknown="ignore"` | Low cardinality and no target information involved (unlike target encoding). |
| Scaling only for logistic regression | LR's optimiser and L2 penalty are scale-sensitive; trees are not. |
| `class_weight="balanced"` instead of SMOTE | No synthetic rows, so no resampling leakage. SMOTE interpolation is meaningless for one-hot and binary features. Nothing is resampled in validation or test. |
| Sigmoid calibration on validation | Class weights inflate scores (raw mean 0.43 vs true rate 0.056). The API returns a real probability. |

**Top fraud indicators** (training data): ≥ 2 failed attempts (14.6% vs 4.5% fraud), international (9.9% vs 4.8%),
night 22-06 h (8.0% vs 4.1%), Crypto Exchange / Jewelry / ATM Withdrawal (8.7% vs 4.7%), PIN changed recently
(8.3% vs 5.3%), < 1 h since the last transaction (8.0% vs 5.3%).

## 6. Model results

Selection rule: **highest validation (2023) PR-AUC**. Accuracy was not used: a model that never flags
fraud is 94.5% accurate.

| Model (test 2024, REVIEW threshold) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Baseline (always prior) | 0.500 | 0.055 | 0.945 | 0.000 | 0.000 | 0.000 |
| Logistic Regression (C = 0.01) | 0.725 | 0.124 | 0.766 | 0.118 | 0.504 | 0.191 |
| Random Forest (depth 12, leaf 200) | 0.727 | 0.124 | 0.773 | 0.121 | 0.500 | 0.195 |
| **HistGradientBoosting (lr 0.05, 15 leaves)** | **0.729** | **0.126** | 0.773 | 0.122 | 0.506 | 0.197 |

Confusion matrix (HGB, test, p ≥ 0.0896): TN 148,607 · FP 39,769 · FN 5,411 · TP 5,538.

**Why HistGradientBoosting:** it has the best validation PR-AUC, captures the step-shaped, interacting
risk factors without manual binning, needs no scaling, trains in ~12 s on 600k rows and is a 93 KB file.
The three learners are within 0.002 PR-AUC of each other. A lookup table of fraud rates over the six red
flags already reaches ROC-AUC 0.726, so the models are at the **information ceiling** of this
(synthetic) dataset. Better results need better features (device and IP fingerprinting, per-card
velocity, merchant history), not a more complex algorithm. Details are in
[`reports/evaluation_report.md`](reports/evaluation_report.md).

## 7. Decision threshold and risk bands

Both thresholds were chosen on the **validation** year and only reported on test.

| Band | Calibrated probability | Decision | Test: fraud rate in band | Test: share of fraud | Test: share of traffic |
|---|---|---|---|---|---|
| LOW | p < **0.0896** | `APPROVE` | 3.5% | 49.4% | 77.3% |
| MEDIUM | 0.0896 ≤ p < **0.1483** | `REVIEW` (step-up check: OTP / call-back) | 10.9% | 34.9% | 17.6% |
| HIGH | p ≥ 0.1483 | `REVIEW` (priority manual review) | 16.6% | 15.6% | 5.2% |

* **REVIEW threshold 0.0896**: the highest threshold that catches ≥ 50% of fraud on validation. A missed fraud
  is lost money; a MEDIUM false alarm costs only a cheap automated step-up. Test recall was 50.6%.
* **HIGH threshold 0.1483**: the lowest threshold at which validation precision is ≥ 3× the fraud rate. This gives
  a small queue (~5% of traffic) for scarce analysts.
* **No automatic BLOCK**: even in HIGH, ~83% of transactions are legitimate.
* Thresholds live in `models/model_metadata.json` and are returned by `/health`.

## 8. API

### `GET /health`
```json
{"status": "ok", "model_loaded": true, "model_family": "hist_gradient_boosting",
 "trained_at": "2026-12-24T15:53:14", "thresholds": {"review_threshold": 0.0896, "high_risk_threshold": 0.1483}}
```
It returns `503` with `"model_loaded": false` and the load error if the model file is missing or corrupt.

### `POST /predict`
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_id": "TXN-DEMO-1",
  "transaction_amount": 249.50, "account_balance": 1200.00,
  "merchant_category": "Crypto Exchange", "payment_method": "Credit Card", "device_type": "Mobile",
  "hour_of_day": 2, "is_weekend": false, "customer_age": 29, "credit_score": 640,
  "account_age_years": 0.5, "num_prev_transactions": 140, "transaction_freq_monthly": 22,
  "distance_from_home_km": 85.0, "time_since_last_txn_hrs": 0.3, "is_international": true,
  "failed_attempts": 3, "pin_changed_recently": true}'
```
```json
{"transaction_id": "TXN-DEMO-1", "fraud_probability": 0.2139, "risk_band": "HIGH", "decision": "REVIEW"}
```
(This is a real model output. A daytime grocery purchase with no red flags returns `0.0104`, `LOW`, `APPROVE`.)

PowerShell:
```powershell
$body = Get-Content request.json -Raw
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

### `POST /predict-batch`
```json
{"transactions": [ {...transaction...}, {...transaction...} ]}
```
It returns `{"count": n, "predictions": [...], "summary": {"LOW": .., "MEDIUM": .., "HIGH": ..}}`, in request order.
A batch holds 1 to 1000 items. It is **all-or-nothing**: one invalid item rejects the batch, and the error
`loc` names its index, e.g. `["body", "transactions", 1, "credit_score"]`.

### Input fields (all required except `transaction_id`)

| Field | Type | Rule | Field | Type | Rule |
|---|---|---|---|---|---|
| `transaction_amount` | number | > 0 | `customer_age` | int | 18-120 |
| `account_balance` | number | ≥ 0 | `credit_score` | int | 300-850 |
| `merchant_category` | string | one of 15 trained categories | `account_age_years` | number | ≥ 0 |
| `payment_method` | string | one of 6 | `num_prev_transactions` | int | ≥ 0 |
| `device_type` | string | one of 5 | `transaction_freq_monthly` | int | ≥ 0 |
| `hour_of_day` | int | 0-23 | `distance_from_home_km` | number | ≥ 0 |
| `is_weekend` | bool | | `time_since_last_txn_hrs` | number | ≥ 0 |
| `is_international` | bool | | `failed_attempts` | int | ≥ 0 |
| `pin_changed_recently` | bool | | `transaction_id` | string | optional, echoed back |

The allowed categories are listed in `models/model_metadata.json` and in the 422 error message.

**Mapping from the brief's example request:** `amount` → `transaction_amount`, `transaction_hour` →
`hour_of_day`, `previous_declines_24h` → `failed_attempts` (closest equivalent), `merchant_category` →
`merchant_category`. `customer_age_days` has no equivalent in this dataset, which has `customer_age` in
years and `account_age_years`.

### Error codes

| Code | When |
|---|---|
| 200 | Success |
| 400 | Body is not valid JSON |
| 422 | Missing field, wrong type (strict: `"250"` is not a number, `1` is not a boolean), out of range, unknown category, unknown extra field, `null`, or an empty / oversized / malformed batch |
| 503 | Model not loaded |

## 9. Tests

```bash
pytest -q        # 43 passed
```
* **Valid input:** response shape, probability in [0, 1], a risky transaction scores higher than a safe one, the band
  and decision follow the documented thresholds, and **API output equals the offline pipeline** (no train/serve skew).
* **Invalid input:** missing fields, wrong types, out-of-range values, unknown category, extra field, `null`, malformed JSON.
* **Batch:** multiple items, results equal single predictions, empty batch, malformed bodies, the invalid item's index is reported, size limit.
* **Reliability:** 503 when the model is missing; **restart test** that starts a real `uvicorn` process, predicts,
  stops it, starts it again and gets the identical prediction (the model is reloaded from disk, never retrained).
* **Preprocessing:** leakage columns never become features, the split is chronological and disjoint, engineered
  values are correct, imputer statistics come only from fit data, and unseen categories or NaNs don't crash.

## 10. Monitoring model drift and retraining safely

**What to monitor**

1. **Input drift (daily):** Population Stability Index per feature against the training distribution
   (alert if PSI > 0.2), category frequencies (a new `merchant_category` shows up as 422s), and the
   share of missing or invalid inputs.
2. **Score drift (real time):** daily share of LOW / MEDIUM / HIGH and the mean predicted probability. The
   validation baselines are 77 / 18 / 5% and 0.056. A sudden jump in REVIEW volume is the earliest warning,
   because fraud labels (chargebacks) arrive weeks later.
3. **Outcome performance (weekly, on matured labels):** precision and recall at both thresholds, PR-AUC, and
   calibration (predicted vs observed fraud rate). Alert if recall at the REVIEW threshold drops below ~45%.
4. **Service health:** latency (~15 ms per single prediction today), error-rate split by 4xx / 5xx, `/health` status.

**How to retrain safely**

1. Retrain on a rolling window using the same protocol (`python -m src.train`): older data for training, the most
   recent complete period for validation, calibration and thresholds, and a newer untouched period for testing.
2. Compare the challenger with the current model on the **same newest holdout**. Promote it only if PR-AUC is not worse
   and recall at the REVIEW threshold holds.
3. **Shadow mode:** score live traffic with both models for 1-2 weeks and act only on the old one. Compare alert
   volumes and outcomes.
4. Deploy by swapping `models/fraud_model.joblib` (or setting the `MODEL_PATH` env var) and restarting. Keep the
   previous file for instant rollback. Version the model together with `model_metadata.json` and the scikit-learn version.
5. Re-check the thresholds whenever the fraud rate changes: they are probability thresholds, and calibration is tied
   to the period it was fitted on.

## 11. Limitations

* **Synthetic data:** random city/country pairs, identical profiles across fraud types, and mostly flat continuous
  features. Real fraud is adversarial and drifts.
* **Modest discriminative power** (ROC-AUC 0.73, PR-AUC 2.3× baseline). The model is a triage tool. About 49% of
  fraud falls in the LOW band, mostly fraud with 0-1 red flags, which looks like normal spending in this data.
* Labels are assumed complete and immediate. In reality chargebacks lag and some fraud is never reported.
* No per-customer behavioural history, device or IP data, which are the strongest real-world signals.
* A joblib model must be loaded with the same scikit-learn version (pinned in `requirements.txt`).
