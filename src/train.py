"""Train, tune, compare and save fraud models.

Run:  python -m src.train

Workflow (the 2024 test year is never touched here):
  1. Clean data, split by time: train 2020-22 | validation 2023 | test 2024.
  2. For every model family, fit each hyper-parameter setting on TRAIN and
     score it on VALIDATION with Average Precision (PR-AUC).
  3. Keep the best setting per family, calibrate its probabilities on
     VALIDATION (Platt / sigmoid), and choose decision thresholds on VALIDATION.
  4. Select the overall model with the highest validation PR-AUC and save it,
     together with its thresholds and input schema, to models/.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src import config
from src.data import VALID_RANGES, load_splits, xy
from src.preprocessing import build_model_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

CANDIDATES_DIR = config.MODELS_DIR / "candidates"

# Threshold policy (applied to calibrated validation probabilities):
#   REVIEW threshold : highest threshold that still catches >= TARGET_RECALL of
#                      fraud. Missing fraud (FN) is direct money lost, while a
#                      false alarm only costs a step-up check (OTP / call).
#   HIGH threshold   : lowest threshold whose alerts are at least
#                      HIGH_PRECISION_LIFT x more likely to be fraud than an
#                      average transaction -> a small, sharp queue for scarce
#                      human analysts (priority manual review).
TARGET_RECALL = 0.50
HIGH_PRECISION_LIFT = 3.0


@dataclass
class Family:
    name: str
    make: callable            # params -> estimator
    grid: list[dict]
    scale: bool               # does the algorithm need standardised inputs?
    results: list = field(default_factory=list)


def families() -> list[Family]:
    # class_weight="balanced" re-weights each fraud case by ~17x (n_legit/n_fraud)
    # so the loss is not dominated by the 94.5% legitimate majority. Unlike
    # SMOTE it creates no synthetic rows, so nothing can leak across splits.
    return [
        Family(
            "logistic_regression",
            lambda p: LogisticRegression(class_weight="balanced", max_iter=2000, **p),
            grid=[{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],  # inverse regularisation strength
            scale=True,
        ),
        Family(
            "random_forest",
            lambda p: RandomForestClassifier(
                n_estimators=200, max_samples=0.25, class_weight="balanced_subsample",
                n_jobs=-1, random_state=config.RANDOM_STATE, **p),
            grid=[{"max_depth": d, "min_samples_leaf": l} for d in (12, None) for l in (50, 200)],
            scale=False,
        ),
        Family(
            "hist_gradient_boosting",
            lambda p: HistGradientBoostingClassifier(
                max_iter=500, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=20, class_weight="balanced",
                random_state=config.RANDOM_STATE, **p),
            grid=[{"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (15, 31)],
            scale=False,
        ),
    ]


def choose_thresholds(y: np.ndarray, proba: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds

    ok = np.where(recall >= TARGET_RECALL)[0]
    i_review = ok[-1]  # last index = highest threshold that still meets the recall target

    target_precision = HIGH_PRECISION_LIFT * y.mean()
    sharp = np.where((precision >= target_precision) & (thresholds > thresholds[i_review]))[0]
    # among thresholds that are precise enough, take the one catching most fraud
    i_high = int(sharp[np.argmax(recall[sharp])]) if len(sharp) else i_review
    t_review, t_high = float(thresholds[i_review]), float(thresholds[i_high])

    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i_f1 = int(np.argmax(f1))
    return {
        "review_threshold": round(t_review, 4),
        "high_risk_threshold": round(t_high, 4),
        "policy": {
            "review_threshold": f"highest threshold with validation recall >= {TARGET_RECALL:.0%}",
            "high_risk_threshold": (f"lowest threshold with validation precision >= {HIGH_PRECISION_LIFT:g}x "
                                    f"the fraud rate (>= {target_precision:.3f})"),
        },
        "validation_f1_optimum_for_reference": {
            "threshold": round(float(thresholds[i_f1]), 4), "f1": round(float(f1[i_f1]), 4),
            "precision": round(float(precision[i_f1]), 4), "recall": round(float(recall[i_f1]), 4)},
        "validation_at_review_threshold": {
            "precision": round(float(precision[i_review]), 4),
            "recall": round(float(recall[i_review]), 4),
            "alert_rate": round(float((proba >= t_review).mean()), 4),
        },
        "validation_at_high_threshold": {
            "precision": round(float(precision[i_high]), 4),
            "recall": round(float(recall[i_high]), 4),
            "alert_rate": round(float((proba >= t_high).mean()), 4),
        },
    }


def main() -> None:
    t0 = time.time()
    train, valid, test, clean_report = load_splits()
    log.info("cleaning report: %s", clean_report)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        log.info("%-5s rows=%d fraud_rate=%.4f  %s..%s", name, len(part), part[config.TARGET].mean(),
                 part.transaction_date.min().date(), part.transaction_date.max().date())
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(valid)

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"tuning": {}, "selected_per_family": {}}

    # Baseline: always predicts the training fraud rate -> PR-AUC == prevalence.
    dummy = build_model_pipeline(DummyClassifier(strategy="prior"), scale=False).fit(X_tr, y_tr)
    p = dummy.predict_proba(X_va)[:, 1]
    summary["baseline_dummy"] = {"val_pr_auc": round(average_precision_score(y_va, p), 4),
                                 "val_roc_auc": round(roc_auc_score(y_va, p), 4)}
    joblib.dump(dummy, CANDIDATES_DIR / "baseline_dummy.joblib")

    best_overall = None
    for fam in families():
        for params in fam.grid:
            start = time.time()
            pipe = build_model_pipeline(fam.make(params), scale=fam.scale).fit(X_tr, y_tr)
            proba = pipe.predict_proba(X_va)[:, 1]
            res = {"params": params,
                   "val_pr_auc": round(average_precision_score(y_va, proba), 5),
                   "val_roc_auc": round(roc_auc_score(y_va, proba), 5),
                   "fit_seconds": round(time.time() - start, 1)}
            log.info("%s %s -> %s", fam.name, params, res)
            fam.results.append((res, pipe))

        best_res, best_pipe = max(fam.results, key=lambda r: r[0]["val_pr_auc"])
        summary["tuning"][fam.name] = [r for r, _ in fam.results]

        # Calibrate on validation: class weights inflate raw scores, so we map
        # them back to real probabilities. FrozenEstimator keeps the fitted
        # pipeline untouched; only the 2-parameter sigmoid is learned.
        calibrated = CalibratedClassifierCV(FrozenEstimator(best_pipe), method="sigmoid")
        calibrated.fit(X_va, y_va)
        cal_proba = calibrated.predict_proba(X_va)[:, 1]
        thresholds = choose_thresholds(y_va, cal_proba)

        entry = {**best_res, "thresholds": thresholds, "file": f"candidates/{fam.name}.joblib"}
        summary["selected_per_family"][fam.name] = entry
        joblib.dump({"model": calibrated, "thresholds": thresholds, "family": fam.name},
                    CANDIDATES_DIR / f"{fam.name}.joblib", compress=3)
        log.info("best %s: %s | thresholds %s", fam.name, best_res, thresholds)

        if best_overall is None or best_res["val_pr_auc"] > best_overall[1]["val_pr_auc"]:
            best_overall = (fam.name, best_res, calibrated, thresholds)

    name, res, model, thresholds = best_overall
    encoder = model.estimator.estimator.named_steps["preprocess"].named_steps["columns"] \
        .named_transformers_["cat"].named_steps["onehot"]
    metadata = {
        "model_family": name,
        "hyperparameters": res["params"],
        "selection_metric": "validation average precision (PR-AUC)",
        "validation_pr_auc": res["val_pr_auc"],
        "validation_roc_auc": res["val_roc_auc"],
        "calibration": "sigmoid (Platt) fitted on validation year 2023",
        "thresholds": thresholds,
        "risk_bands": {
            "LOW": f"p < {thresholds['review_threshold']} -> APPROVE",
            "MEDIUM": f"{thresholds['review_threshold']} <= p < {thresholds['high_risk_threshold']} -> REVIEW",
            "HIGH": f"p >= {thresholds['high_risk_threshold']} -> REVIEW (priority)",
        },
        "features": config.RAW_FEATURES,
        "categories": {col: [str(c) for c in cats]
                       for col, cats in zip(config.CATEGORICAL_FEATURES, encoder.categories_)},
        "valid_ranges": VALID_RANGES,
        "data_splits": {
            "train": f"{train.transaction_date.min().date()}..{train.transaction_date.max().date()} ({len(train)} rows)",
            "validation": f"{valid.transaction_date.min().date()}..{valid.transaction_date.max().date()} ({len(valid)} rows)",
            "test": f"{test.transaction_date.min().date()}..{test.transaction_date.max().date()} ({len(test)} rows)",
        },
        "train_fraud_rate": round(float(y_tr.mean()), 5),
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "sklearn_version": __import__("sklearn").__version__,
    }
    joblib.dump({"model": model, "metadata": metadata}, config.MODEL_PATH, compress=3)
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    summary["selected_model"] = name
    (config.REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("selected %s -> %s (%.0fs total)", name, config.MODEL_PATH.relative_to(config.ROOT), time.time() - t0)


if __name__ == "__main__":
    main()
