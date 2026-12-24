"""Unit tests for cleaning, splitting and feature engineering (no CSV needed)."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import clean, time_split, xy
from src.preprocessing import ENGINEERED_FEATURES, FeatureEngineer, build_preprocessor


def make_rows(n=6):
    base = {
        "transaction_id": [f"T{i}" for i in range(n)], "customer_id": "C1",
        "transaction_date": ["2021-05-01", "2022-12-31", "2023-01-01", "2023-06-01", "2024-01-01", "2024-03-03"][:n],
        "transaction_time": "10:00:00", "hour_of_day": [2, 14, 23, 7, 6, 12][:n], "is_weekend": 0,
        "is_night_transaction": [1, 0, 1, 0, 1, 0][:n], "country": "UK", "city": "London",
        "merchant_category": "Grocery", "payment_method": "Debit Card", "device_type": "Mobile",
        "customer_age": 40, "credit_score": 700, "account_age_years": 3.0, "account_balance": 1000.0,
        "transaction_amount": 100.0, "num_prev_transactions": 150, "transaction_freq_monthly": 20,
        "distance_from_home_km": 10.0, "time_since_last_txn_hrs": [0.5, 5, 5, 5, 0.2, 5][:n],
        "is_international": 0, "failed_attempts": [0, 2, 1, 3, 0, 0][:n], "pin_changed_recently": 0,
        "is_fraud": [0, 1, 0, 1, 0, 0][:n], "fraud_type": ["None", "Phishing", "None", "Phishing", "None", "None"][:n],
    }
    return pd.DataFrame(base)


def test_leakage_and_id_columns_are_not_model_inputs():
    for col in config.LEAKAGE_COLUMNS + config.ID_COLUMNS + config.UNRELIABLE_COLUMNS + [config.TARGET]:
        assert col not in config.RAW_FEATURES
    X, _ = xy(clean(make_rows())[0])
    assert "fraud_type" not in X.columns and "is_fraud" not in X.columns


def test_clean_removes_duplicates_and_nulls_invalid_values():
    df = make_rows()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)          # exact duplicate
    df.loc[1, "transaction_amount"] = -5                             # impossible
    df.loc[2, "hour_of_day"] = 30                                    # impossible
    df["credit_score"] = df["credit_score"].astype(object)          # dirty CSV column
    df.loc[3, "credit_score"] = "abc"                                # junk
    out, report = clean(df)
    assert report["duplicates_removed"] == 1 and len(out) == 6
    assert out[["transaction_amount", "hour_of_day", "credit_score"]].isna().sum().sum() == 3


def test_time_split_is_chronological_and_disjoint():
    train, valid, test = time_split(clean(make_rows())[0])
    assert train.transaction_date.max() < valid.transaction_date.min()
    assert valid.transaction_date.max() < test.transaction_date.min()
    ids = [set(p.transaction_id) for p in (train, valid, test)]
    assert not (ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])
    assert len(train) + len(valid) + len(test) == 6


def test_engineered_features():
    X, _ = xy(clean(make_rows())[0])
    F = FeatureEngineer().transform(X)
    assert F["is_night"].tolist() == [1, 0, 1, 0, 1, 0]   # recomputed from hour, matches source flag
    assert F["multiple_failed_attempts"].tolist() == [0, 1, 0, 1, 0, 0]
    assert F["rapid_succession"].tolist() == [1, 0, 0, 0, 1, 0]
    assert F["amount_to_balance_ratio"].iloc[0] == pytest.approx(100 / 1001)
    assert F["risk_signal_count"].tolist() == [2, 1, 1, 1, 2, 0]
    assert set(ENGINEERED_FEATURES) <= set(F.columns)


def test_preprocessor_statistics_come_from_fit_data_only():
    """Imputer medians must be learned on the data passed to fit, never on later data."""
    X, _ = xy(clean(make_rows())[0])
    pre = build_preprocessor(scale=True).fit(X.iloc[:3])
    num = pre.named_steps["columns"].named_transformers_["num"]
    cols = list(num.feature_names_in_)
    median_amount = num.named_steps["impute"].statistics_[cols.index("transaction_amount")]
    assert median_amount == 100.0
    # transforming data with NaNs and unseen categories must not fail
    X_new = X.iloc[3:].copy()
    X_new.loc[X_new.index[0], "transaction_amount"] = np.nan
    X_new["merchant_category"] = "Never Seen Before"
    out = pre.transform(X_new)
    assert not np.isnan(out).any()
