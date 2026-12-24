"""Reusable preprocessing + feature engineering.

Everything that turns a raw transaction into model inputs lives inside one
scikit-learn Pipeline. That pipeline is saved together with the model, so the
API applies *exactly* the same transformations as training did, and every
statistic (medians, scaling, category lists) is learned from the training
split only -- `fit` is never called on validation or test data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

# Columns created by FeatureEngineer (in addition to the raw numeric ones).
ENGINEERED_FEATURES = [
    "is_night",                   # hour in 22:00-06:59 (fraud rate ~2x daytime)
    "amount_to_balance_ratio",    # share of the balance spent in one go
    "log_amount",                 # tames the heavy right tail of amounts
    "log_balance",
    "multiple_failed_attempts",   # >= 2 failed attempts (fraud rate ~3x)
    "rapid_succession",           # < 1h since previous transaction
    "risk_signal_count",          # how many independent red flags fire at once
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-wise derived features.

    Stateless by design: each feature depends only on the row itself, so there
    is nothing to "fit" and therefore nothing that can leak from test data.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in config.NUMERIC_FEATURES + config.BINARY_FEATURES:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

        hour = X["hour_of_day"]
        X["is_night"] = hour.isin(config.NIGHT_HOURS).astype(float).where(hour.notna())
        # +1 avoids division by zero; balance is >= 0 after cleaning.
        X["amount_to_balance_ratio"] = X["transaction_amount"] / (X["account_balance"] + 1.0)
        X["log_amount"] = np.log1p(X["transaction_amount"])
        X["log_balance"] = np.log1p(X["account_balance"])
        X["multiple_failed_attempts"] = (X["failed_attempts"] >= 2).astype(float).where(
            X["failed_attempts"].notna()
        )
        X["rapid_succession"] = (X["time_since_last_txn_hrs"] < 1.0).astype(float).where(
            X["time_since_last_txn_hrs"].notna()
        )
        X["risk_signal_count"] = (
            X[["is_night", "multiple_failed_attempts", "rapid_succession",
               "is_international", "pin_changed_recently"]].fillna(0).sum(axis=1)
        )
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(config.RAW_FEATURES) + ENGINEERED_FEATURES, dtype=object)


def build_preprocessor(scale: bool = True) -> Pipeline:
    """FeatureEngineer -> impute -> (scale) numerics, impute -> one-hot categoricals.

    scale=True is needed for Logistic Regression (gradient-based, penalty is
    scale-sensitive). Tree models are scale-invariant, so scaling is skipped
    for them to keep the pipeline minimal.
    """
    numeric_cols = config.NUMERIC_FEATURES + config.BINARY_FEATURES + ENGINEERED_FEATURES
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore": an unseen category becomes an all-zero vector
        # instead of crashing (the API additionally validates categories).
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    columns = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # anything not explicitly listed never reaches the model
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FeatureEngineer()), ("columns", columns)])


def build_model_pipeline(estimator, scale: bool) -> Pipeline:
    """Full pipeline: preprocessing + classifier, fitted as a single object."""
    return Pipeline([("preprocess", build_preprocessor(scale=scale)), ("model", estimator)])
