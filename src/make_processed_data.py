"""Save the preprocessed data to data/processed/.

Run:  python -m src.make_processed_data        (after python -m src.train)

Writes, for each split (train 2020-22, validation 2023, test 2024):
  {split}_clean.csv           cleaned rows: ids + raw model inputs + engineered
                              features + target (human-readable, no scaling/encoding)
  {split}_model_input.parquet exactly the matrix the model receives: output of the
                              saved, train-fitted preprocessor (imputed + one-hot)
                              + target. Parquet keeps it compact and typed.

The model-input matrices are produced by the preprocessor inside
models/fraud_model.joblib, which was fitted on the training years only. Nothing
is refitted here, so validation and test are transformed with training
statistics, as in production.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from src import config
from src.data import load_splits, xy
from src.preprocessing import ENGINEERED_FEATURES, FeatureEngineer

OUT_DIR = config.ROOT / "data" / "processed"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, valid, test, clean_report = load_splits()

    bundle = joblib.load(config.MODEL_PATH)
    # CalibratedClassifierCV -> FrozenEstimator -> fitted Pipeline -> "preprocess" step
    preprocessor = bundle["model"].estimator.estimator.named_steps["preprocess"]
    columns = list(preprocessor.get_feature_names_out())

    summary = {"cleaning_report": clean_report, "files": {}}
    for name, part in (("train", train), ("validation", valid), ("test", test)):
        X, y = xy(part)

        engineered = FeatureEngineer().transform(X)[ENGINEERED_FEATURES]
        engineered[ENGINEERED_FEATURES[:1] + ENGINEERED_FEATURES[4:]] = (  # flags / counts as ints
            engineered[ENGINEERED_FEATURES[:1] + ENGINEERED_FEATURES[4:]].astype("Int64"))
        readable = pd.concat([X, engineered], axis=1)  # raw inputs keep their original dtypes
        readable.insert(0, "transaction_date", part["transaction_date"].dt.date)
        readable.insert(0, "transaction_id", part["transaction_id"])
        readable[config.TARGET] = y
        clean_path = OUT_DIR / f"{name}_clean.csv"
        readable.to_csv(clean_path, index=False)

        matrix = pd.DataFrame(preprocessor.transform(X), columns=columns)
        matrix[config.TARGET] = y
        model_path = OUT_DIR / f"{name}_model_input.parquet"
        matrix.to_parquet(model_path, index=False)

        summary["files"][name] = {
            "rows": len(part), "fraud_rate": round(float(y.mean()), 5),
            "date_range": f"{part.transaction_date.min().date()}..{part.transaction_date.max().date()}",
            clean_path.name: f"{readable.shape[1]} columns",
            model_path.name: f"{matrix.shape[1]} columns",
        }
        print(f"{name:10s} {len(part):>7,} rows -> {clean_path.name}, {model_path.name}")

    summary["model_input_columns"] = columns
    (OUT_DIR / "processed_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
