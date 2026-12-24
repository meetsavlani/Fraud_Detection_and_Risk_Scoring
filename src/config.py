"""Central configuration: paths, column groups, split dates, random seed.

Keeping these in one place guarantees that EDA, training, evaluation and the
API all agree on which columns are features, which are dropped, and where the
train / validation / test boundaries are.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank_fraud.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TARGET = "is_fraud"

# ---------------------------------------------------------------------------
# Columns removed before modelling (see DECISION_LOG.md for the reasoning)
# ---------------------------------------------------------------------------
# fraud_type is only filled in AFTER a transaction is confirmed as fraud
# ("None" <=> is_fraud == 0). It is a perfect proxy for the target -> leakage.
LEAKAGE_COLUMNS = ["fraud_type"]
# Pure identifiers: no generalisable signal, would let a model memorise rows.
ID_COLUMNS = ["transaction_id", "customer_id"]
# country/city pairs are generated independently in this synthetic dataset
# (e.g. "London" appears under "USA"), so they are unreliable; geographic risk
# is already captured by is_international.
UNRELIABLE_COLUMNS = ["country", "city"]
# Raw timestamp fields: hour_of_day / is_weekend already encode the useful
# part; the calendar date itself does not generalise to future periods.
# is_night_transaction is re-derived from hour_of_day inside the pipeline so
# that training and the API compute it identically.
REDERIVED_COLUMNS = ["transaction_date", "transaction_time", "is_night_transaction"]

# ---------------------------------------------------------------------------
# Raw model inputs (exactly what the API must receive)
# ---------------------------------------------------------------------------
CATEGORICAL_FEATURES = ["merchant_category", "payment_method", "device_type"]
NUMERIC_FEATURES = [
    "transaction_amount",
    "account_balance",
    "hour_of_day",
    "customer_age",
    "credit_score",
    "account_age_years",
    "num_prev_transactions",
    "transaction_freq_monthly",
    "distance_from_home_km",
    "time_since_last_txn_hrs",
    "failed_attempts",
]
BINARY_FEATURES = ["is_weekend", "is_international", "pin_changed_recently"]
RAW_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Time-based split (dataset covers 2020-01-01 .. 2024-12-30)
#   train      : 2020-2022  -> fit model parameters
#   validation : 2023       -> hyper-parameter tuning, model selection,
#                              probability calibration, threshold choice
#   test       : 2024       -> touched exactly once, for the final report
# ---------------------------------------------------------------------------
VALID_START = "2023-01-01"
TEST_START = "2024-01-01"

# Night window used by the data generator (verified in EDA: hours 22-06).
NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5, 6}
