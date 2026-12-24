"""Loading, cleaning and splitting the raw transaction data."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

# Physically valid ranges. Values outside are treated as data errors and set to
# NaN, so the pipeline's imputer handles them exactly like missing values.
VALID_RANGES = {
    "transaction_amount": (0.01, None),
    "account_balance": (0, None),
    "hour_of_day": (0, 23),
    "customer_age": (18, 120),
    "credit_score": (300, 850),
    "account_age_years": (0, None),
    "num_prev_transactions": (0, None),
    "transaction_freq_monthly": (0, None),
    "distance_from_home_km": (0, None),
    "time_since_last_txn_hrs": (0, None),
    "failed_attempts": (0, None),
}
BINARY_COLUMNS = config.BINARY_FEATURES + ["is_night_transaction", config.TARGET]


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV as UTF-8 (the file is UTF-8 encoded, e.g. 'São Paulo')."""
    return pd.read_csv(path, encoding="utf-8")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove duplicates / unusable rows and null-out impossible values.

    Returns the cleaned frame and a report of what was changed, so that the
    cleaning step is auditable (printed by EDA and train scripts).
    """
    report: dict = {"rows_in": len(df)}
    df = df.copy()

    # Normalise text columns (stray whitespace would create fake categories).
    # Only known text columns, and only actual strings: a numeric column that
    # contains some junk text must keep its real numbers (handled in step 3).
    text_cols = config.CATEGORICAL_FEATURES + config.ID_COLUMNS + config.LEAKAGE_COLUMNS
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # 1) Exact duplicate rows, then duplicate transaction ids (keep first).
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="transaction_id", keep="first")
    report["duplicates_removed"] = before - len(df)

    # 2) Rows without a valid label or date cannot be used for training/splitting.
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    bad = df[config.TARGET].isna() | ~df[config.TARGET].isin([0, 1]) | df["transaction_date"].isna()
    report["rows_without_valid_label_or_date"] = int(bad.sum())
    df = df[~bad]

    # 3) Impossible feature values -> NaN (imputed later, fitted on train only).
    invalid_counts = {}
    for col, (lo, hi) in VALID_RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        mask = values.isna() & df[col].notna()  # non-numeric junk
        if lo is not None:
            mask |= values < lo
        if hi is not None:
            mask |= values > hi
        invalid_counts[col] = int(mask.sum())
        df[col] = values.mask(mask)
    for col in BINARY_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        mask = ~values.isin([0, 1]) & values.notna()
        invalid_counts[col] = int(mask.sum())
        df[col] = values.mask(mask)
    report["invalid_values_set_to_nan"] = {k: v for k, v in invalid_counts.items() if v}

    df[config.TARGET] = df[config.TARGET].astype(int)
    report["missing_values_after_cleaning"] = {
        k: int(v) for k, v in df.isna().sum().items() if v and k not in config.LEAKAGE_COLUMNS
    }
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: train (2020-22), validation (2023), test (2024).

    A time-based split mimics production: the model is always scored on
    transactions that happen *after* everything it learned from.
    """
    date = df["transaction_date"]
    train = df[date < config.VALID_START]
    valid = df[(date >= config.VALID_START) & (date < config.TEST_START)]
    test = df[date >= config.TEST_START]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Select the raw model inputs and the target."""
    return df[config.RAW_FEATURES].copy(), df[config.TARGET].to_numpy()


def load_splits():
    """Convenience wrapper used by train / evaluate / EDA."""
    df, report = clean(load_raw())
    train, valid, test = time_split(df)
    return train, valid, test, report
