"""Save the final processed dataset to data/processed_data.csv.

Run:  python -m src.make_processed_data

One file with every row after cleaning and feature engineering:
  transaction_id, transaction_date   kept only for traceability (not model inputs)
  17 raw model inputs                as fed to the model
  7 engineered features              computed by FeatureEngineer
  is_fraud                           target
  split                              train (2020-22, used to fit the model),
                                     validation (2023, tuning / calibration /
                                     thresholds), test (2024, final evaluation)

Columns removed from the raw data: fraud_type (leakage), customer_id,
country, city, transaction_time, is_night_transaction (re-derived as is_night).
"""
import pandas as pd

from src import config
from src.data import load_splits, xy
from src.preprocessing import ENGINEERED_FEATURES, FeatureEngineer

OUT_PATH = config.ROOT / "data" / "processed_data.csv"
INT_FEATURES = ["is_night", "multiple_failed_attempts", "rapid_succession", "risk_signal_count"]


def main() -> None:
    train, valid, test, _ = load_splits()
    parts = []
    for name, part in (("train", train), ("validation", valid), ("test", test)):
        X, y = xy(part)
        engineered = FeatureEngineer().transform(X)[ENGINEERED_FEATURES]
        engineered[INT_FEATURES] = engineered[INT_FEATURES].astype("Int64")
        frame = pd.concat([part[["transaction_id"]], part["transaction_date"].dt.date, X, engineered], axis=1)
        frame[config.TARGET] = y
        frame["split"] = name
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(OUT_PATH, index=False)
    print(f"{OUT_PATH.name}: {len(data):,} rows x {data.shape[1]} columns")
    print(data["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
