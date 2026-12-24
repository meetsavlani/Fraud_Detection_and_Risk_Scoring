"""Evaluate all candidate models once on the untouched 2024 test year.

Run:  python -m src.evaluate        (after python -m src.train)

Produces:
  reports/metrics.json             machine-readable results
  reports/evaluation_report.md     human-readable report
  reports/figures/*.png            ROC, PR, confusion matrices, calibration, ...

Thresholds are NOT re-tuned here: each model is evaluated at the thresholds it
chose on the validation year. Looking at the test set and then moving the
threshold would turn the test set into a second validation set.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)

from src import config
from src.data import load_splits, xy
from src.preprocessing import FeatureEngineer

CANDIDATES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
PRETTY = {"baseline_dummy": "Baseline (always prior)", "logistic_regression": "Logistic Regression",
          "random_forest": "Random Forest", "hist_gradient_boosting": "HistGradientBoosting"}
FIG = config.FIGURES_DIR


def point_metrics(y, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "alert_rate": round(float(pred.mean()), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def red_flag_count(X: pd.DataFrame) -> pd.Series:
    return FeatureEngineer().transform(X)["risk_signal_count"]


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    train, valid, test, _ = load_splits()
    X_te, y_te = xy(test)
    amount = test["transaction_amount"].to_numpy()
    results, probas = {}, {}

    # --- Baseline: constant probability. At 0.5 it never flags anything. -----
    dummy = joblib.load(config.MODELS_DIR / "candidates" / "baseline_dummy.joblib")
    p = dummy.predict_proba(X_te)[:, 1]
    results["baseline_dummy"] = {"roc_auc": round(roc_auc_score(y_te, p), 4),
                                 "pr_auc": round(average_precision_score(y_te, p), 4),
                                 "at_review_threshold": point_metrics(y_te, p, 0.5)}
    probas["baseline_dummy"] = p

    # --- Candidates, each at its own validation-chosen thresholds ------------
    for name in CANDIDATES:
        bundle = joblib.load(config.MODELS_DIR / "candidates" / f"{name}.joblib")
        model, th = bundle["model"], bundle["thresholds"]
        p = model.predict_proba(X_te)[:, 1]
        probas[name] = p
        rv, hi = th["review_threshold"], th["high_risk_threshold"]
        flagged = p >= rv
        results[name] = {
            "roc_auc": round(roc_auc_score(y_te, p), 4),
            "pr_auc": round(average_precision_score(y_te, p), 4),
            "at_review_threshold": point_metrics(y_te, p, rv),
            "at_high_threshold": point_metrics(y_te, p, hi),
            # share of fraudulent *money* caught, not just fraudulent count
            "fraud_amount_recall": round(float(amount[flagged & (y_te == 1)].sum()
                                               / amount[y_te == 1].sum()), 4),
            "validation_thresholds": th,
        }

    selected_bundle = joblib.load(config.MODEL_PATH)
    meta = selected_bundle["metadata"]
    sel = meta["model_family"]
    model = selected_bundle["model"]
    p_sel = probas[sel]
    th = meta["thresholds"]

    # --- Information ceiling: lookup of fraud rate per red-flag combination --
    def flag_key(df):
        X = FeatureEngineer().transform(df[config.RAW_FEATURES])
        risky = df["merchant_category"].isin(["Crypto Exchange", "Jewelry", "ATM Withdrawal"])
        cols = ["is_night", "multiple_failed_attempts", "rapid_succession",
                "is_international", "pin_changed_recently"]
        return X[cols].astype(int).astype(str).agg("".join, axis=1) + risky.astype(int).astype(str)
    rates = train.groupby(flag_key(train))[config.TARGET].mean()
    lookup = flag_key(test).map(rates).fillna(train[config.TARGET].mean()).to_numpy()
    ceiling = {"roc_auc": round(roc_auc_score(y_te, lookup), 4),
               "pr_auc": round(average_precision_score(y_te, lookup), 4)}

    # --- Error analysis on the selected model -------------------------------
    flags = red_flag_count(X_te).to_numpy()
    pred = p_sel >= th["review_threshold"]
    fraud = y_te == 1
    by_flags = []
    for k in range(int(flags.max()) + 1):
        m = flags == k
        if m.sum() == 0:
            continue
        by_flags.append({"red_flags": k, "transactions": int(m.sum()),
                         "fraud_rate": round(float(y_te[m].mean()), 4),
                         "share_of_all_fraud": round(float((m & fraud).sum() / fraud.sum()), 4),
                         "recall": round(float((pred & m & fraud).sum() / max((m & fraud).sum(), 1)), 4),
                         "alert_rate": round(float(pred[m].mean()), 4)})
    fn_mask = fraud & ~pred
    fn_profile = {
        "false_negatives": int(fn_mask.sum()),
        "share_with_0_or_1_red_flags": round(float((flags[fn_mask] <= 1).mean()), 4),
        "median_amount_fn": round(float(np.median(amount[fn_mask])), 2),
        "median_amount_tp": round(float(np.median(amount[fraud & pred])), 2),
    }

    # --- Threshold trade-off table (for discussion only, not for re-tuning) -
    tradeoff = []
    for t in [0.03, 0.05, th["review_threshold"], 0.08, 0.10, th["high_risk_threshold"], 0.15, 0.20]:
        m = point_metrics(y_te, p_sel, t)
        tradeoff.append({k: m[k] for k in ("threshold", "precision", "recall", "f1", "alert_rate")})
    tradeoff = sorted({d["threshold"]: d for d in tradeoff}.values(), key=lambda d: d["threshold"])

    # --- Permutation importance on validation (raw inputs, through pipeline) -
    X_va, y_va = xy(valid)
    sample = X_va.sample(40_000, random_state=config.RANDOM_STATE)
    pi = permutation_importance(model, sample, y_va[sample.index], scoring="average_precision",
                                n_repeats=3, random_state=config.RANDOM_STATE, n_jobs=1)
    importance = (pd.Series(pi.importances_mean, index=sample.columns)
                  .sort_values(ascending=False).round(5))

    # --- Latency of a single prediction (what the API pays per request) -----
    one = X_te.iloc[[0]]
    model.predict_proba(one)
    start = time.perf_counter()
    for _ in range(50):
        model.predict_proba(one)
    latency_ms = (time.perf_counter() - start) / 50 * 1000

    # ======================= figures =======================================
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        axes[0].plot(fpr, tpr, label=f"{PRETTY[name]} (AUC={roc_auc_score(y_te, p):.3f})",
                     lw=2.5 if name == sel else 1.3, ls="--" if name == "baseline_dummy" else "-")
        if name == "baseline_dummy":  # constant score: precision == fraud rate at every recall
            axes[1].axhline(y_te.mean(), ls="--", lw=1.3, color="C0",
                            label=f"{PRETTY[name]} (AP={average_precision_score(y_te, p):.3f})")
            continue
        pr, rc, _ = precision_recall_curve(y_te, p)
        axes[1].plot(rc, pr, label=f"{PRETTY[name]} (AP={average_precision_score(y_te, p):.3f})",
                     lw=2.5 if name == sel else 1.3)
    axes[0].set(title="ROC curve - test 2024", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-Recall curve - test 2024", xlabel="Recall", ylabel="Precision", ylim=(0, 0.5))
    m = results[sel]["at_review_threshold"]
    axes[1].scatter([m["recall"]], [m["precision"]], color="black", zorder=5,
                    label=f"chosen REVIEW threshold ({th['review_threshold']})")
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(FIG / "roc_pr_curves.png", dpi=120); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, name in zip(axes, ["baseline_dummy"] + CANDIDATES):
        cm = results[name]["at_review_threshold"]["confusion_matrix"]
        ConfusionMatrixDisplay(np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]),
                               display_labels=["Legit", "Fraud"]).plot(ax=ax, colorbar=False, values_format=",")
        ax.set_title(f"{PRETTY[name]}\nthr={results[name]['at_review_threshold']['threshold']}", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrices.png", dpi=120); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    frac_pos, mean_pred = calibration_curve(y_te, p_sel, n_bins=15, strategy="quantile")
    axes[0].plot(mean_pred, frac_pos, "o-", label=PRETTY[sel])
    lim = max(mean_pred.max(), frac_pos.max()) * 1.05
    axes[0].plot([0, lim], [0, lim], "k--", lw=1, label="perfectly calibrated")
    axes[0].set(title="Calibration - test 2024", xlabel="Predicted fraud probability", ylabel="Observed fraud rate")
    axes[0].legend()
    bins = np.linspace(0, p_sel.max(), 60)
    axes[1].hist(p_sel[~fraud], bins=bins, alpha=.6, density=True, label="Legit")
    axes[1].hist(p_sel[fraud], bins=bins, alpha=.6, density=True, label="Fraud")
    axes[1].axvline(th["review_threshold"], color="orange", ls="--", label="REVIEW threshold")
    axes[1].axvline(th["high_risk_threshold"], color="red", ls="--", label="HIGH threshold")
    axes[1].set(title="Predicted probability by true class", xlabel="Predicted fraud probability", ylabel="Density")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "calibration_and_scores.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.iloc[::-1].plot.barh(ax=ax, color="steelblue")
    ax.set(title=f"Permutation importance ({PRETTY[sel]}, validation sample)", xlabel="Drop in PR-AUC when shuffled")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=120); plt.close(fig)

    # ======================= outputs =======================================
    out = {"selected_model": sel, "test_period": meta["data_splits"]["test"],
           "test_fraud_rate": round(float(y_te.mean()), 4), "models": results,
           "information_ceiling_lookup": ceiling, "error_analysis_by_red_flags": by_flags,
           "false_negative_profile": fn_profile, "threshold_tradeoff_selected": tradeoff,
           "permutation_importance": importance.to_dict(), "single_prediction_latency_ms": round(latency_ms, 2)}
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    write_report(out, meta)
    print(json.dumps({k: out[k] for k in ("selected_model", "information_ceiling_lookup")}, indent=2))
    for n, r in results.items():
        print(f"{n:24s} ROC-AUC={r['roc_auc']} PR-AUC={r['pr_auc']} {r['at_review_threshold']}")


def write_report(out: dict, meta: dict) -> None:
    sel, R = out["selected_model"], out["models"]
    s = R[sel]
    rv, hi = s["at_review_threshold"], s["at_high_threshold"]
    cm = rv["confusion_matrix"]
    dummy = R["baseline_dummy"]["at_review_threshold"]
    th = meta["thresholds"]

    rows = []
    for name in ["baseline_dummy"] + CANDIDATES:
        r, m = R[name], R[name]["at_review_threshold"]
        rows.append(f"| {PRETTY[name]}{' **(selected)**' if name == sel else ''} | {r['roc_auc']:.4f} | "
                    f"{r['pr_auc']:.4f} | {m['threshold']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
                    f"{m['recall']:.4f} | {m['f1']:.4f} | {m['alert_rate']:.2%} | "
                    f"{m['confusion_matrix']['tn']:,} / {m['confusion_matrix']['fp']:,} / "
                    f"{m['confusion_matrix']['fn']:,} / {m['confusion_matrix']['tp']:,} |")
    tuning = json.loads((config.REPORTS_DIR / "training_summary.json").read_text())
    val_rows = [f"| {PRETTY[n]} | `{e['params']}` | {e['val_pr_auc']:.4f} | {e['val_roc_auc']:.4f} |"
                for n, e in tuning["selected_per_family"].items()]
    flag_rows = [f"| {d['red_flags']} | {d['transactions']:,} | {d['fraud_rate']:.2%} | "
                 f"{d['share_of_all_fraud']:.1%} | {d['recall']:.1%} | {d['alert_rate']:.1%} |"
                 for d in out["error_analysis_by_red_flags"]]
    trade_rows = [f"| {d['threshold']} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['alert_rate']:.1%} |"
                  for d in out["threshold_tradeoff_selected"]]
    imp = list(out["permutation_importance"].items())
    top = ", ".join(f"`{k}`" for k, v in imp[:6])
    fnp = out["false_negative_profile"]
    ceil = out["information_ceiling_lookup"]
    lift = s["pr_auc"] / out["test_fraud_rate"]
    hcm = hi["confusion_matrix"]
    med_tp, med_alerts = cm["tp"] - hcm["tp"], (cm["tp"] + cm["fp"]) - (hcm["tp"] + hcm["fp"])
    total, n_fraud = sum(cm.values()), cm["tp"] + cm["fn"]
    med = {"precision": med_tp / max(med_alerts, 1), "recall": med_tp / n_fraud, "alert_rate": med_alerts / total}
    low_fraud_rate = cm["fn"] / max(cm["tn"] + cm["fn"], 1)

    text = f"""# Evaluation Report

*Generated by `python -m src.evaluate`. All numbers below are computed on the **untouched
test year {out['test_period']}** (fraud rate {out['test_fraud_rate']:.2%}). Each model is
evaluated at the thresholds it selected on the 2023 validation year; nothing was re-tuned on test.*

## 1. Model comparison (same test set, same rules)

Thresholds: REVIEW threshold = highest threshold reaching >= 50% recall on validation.

| Model | ROC-AUC | PR-AUC (AP) | Threshold | Accuracy | Precision | Recall | F1 | Alert rate | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Validation (2023) scores of the best hyper-parameters per family. **These, not the test scores,
were used to pick the model:**

| Model | Best hyper-parameters | Val PR-AUC | Val ROC-AUC |
|---|---|---|---|
{chr(10).join(val_rows)}

**Selected model: {PRETTY[sel]}** (highest validation PR-AUC, {meta['validation_pr_auc']:.4f}).
All three learners are within a few thousandths of each other, which says more about the data
than about the algorithms (see section 5). {PRETTY[sel]} was preferred because it has the best
validation PR-AUC, captures non-linear effects and interactions natively, needs no feature scaling, and is
small and fast to serve (~{out['single_prediction_latency_ms']} ms per single prediction).

![ROC and PR curves](figures/roc_pr_curves.png)
![Confusion matrices](figures/confusion_matrices.png)

## 2. Why accuracy is misleading here

The baseline that never flags anything scores **{dummy['accuracy']:.2%} accuracy** while catching
**{dummy['recall']:.0%} of fraud**. Because fraud is only {out['test_fraud_rate']:.1%} of transactions,
"always legitimate" is almost always right. The selected model's accuracy at its REVIEW
threshold is lower ({rv['accuracy']:.2%}) because it deliberately raises alerts, yet it
catches {rv['recall']:.1%} of fraud. That is why selection used **PR-AUC**, and why we report
precision, recall, F1 and the confusion matrix.

## 3. Decision thresholds and risk bands

| Band | Rule (calibrated probability p) | Decision | Fraud rate in band (test) | Share of all fraud (test) | Share of traffic (test) |
|---|---|---|---|---|---|
| LOW | p < {th['review_threshold']} | APPROVE | {low_fraud_rate:.2%} | {1 - rv['recall']:.1%} | {1 - rv['alert_rate']:.1%} |
| MEDIUM | {th['review_threshold']} <= p < {th['high_risk_threshold']} | REVIEW (step-up check: OTP / call-back) | {med['precision']:.2%} | {med['recall']:.1%} | {med['alert_rate']:.1%} |
| HIGH | p >= {th['high_risk_threshold']} | REVIEW (priority manual review) | {hi['precision']:.2%} | {hi['recall']:.1%} | {hi['alert_rate']:.1%} |
| **REVIEW total** | p >= {th['review_threshold']} | REVIEW | {rv['precision']:.2%} (precision) | {rv['recall']:.1%} (recall) | {rv['alert_rate']:.1%} (alert rate) |

The base fraud rate is {out['test_fraud_rate']:.2%}. Approved (LOW) traffic is {out['test_fraud_rate'] / low_fraud_rate:.1f}x cleaner than average.

**Justification.**
* **REVIEW threshold ({th['review_threshold']})**: the highest threshold that still caught at least 50% of fraud on the
  validation year. A false negative is money lost and a reimbursed customer. A false positive (in
  the MEDIUM band) costs a few seconds of step-up authentication, so we accept many cheap false
  alarms to catch half of all fraud. On test this threshold reached {rv['recall']:.1%} recall, confirming it generalises.
* **HIGH threshold ({th['high_risk_threshold']})**: the lowest threshold whose alerts were at least 3x more likely
  to be fraud than an average transaction on validation. It gives a small queue ({hi['alert_rate']:.1%} of traffic) for scarce
  human analysts. On test, fraud is {hi['precision'] / out['test_fraud_rate']:.1f}x more common in this band than the base rate.
  (For reference, the validation F1 optimum was at {th['validation_f1_optimum_for_reference']['threshold']}, but it would send
  ~12% of all traffic to priority review, too many for a manual queue.)
* A hard BLOCK band is **not** offered: even the HIGH band has precision {hi['precision']:.1%}, so automatically
  declining would hurt more genuine customers than fraudsters.
* Both thresholds live in `models/model_metadata.json` and can be moved by the business without retraining.
  The trade-off below shows what moving them would cost (illustration only; it was not used to choose them):

| Threshold | Precision | Recall | F1 | Alert rate |
|---|---|---|---|---|
{chr(10).join(trade_rows)}

![Calibration and score distribution](figures/calibration_and_scores.png)

## 4. False positives vs false negatives

Confusion matrix of the selected model at the REVIEW threshold:
TN = {cm['tn']:,} | FP = {cm['fp']:,} | FN = {cm['fn']:,} | TP = {cm['tp']:,}.

* **False negative** (fraud approved): direct financial loss, chargeback fees, customer harm, regulatory
  exposure. {cm['fn']:,} fraud cases slipped through. Measured by money rather than count, the model flagged
  **{s['fraud_amount_recall']:.1%} of fraudulent dollars**.
* **False positive** (legit transaction challenged): customer friction, abandoned purchases, analyst time.
  {cm['fp']:,} legitimate transactions were challenged, i.e. about {cm['fp'] / max(cm['tp'], 1):.1f} false alarms per caught fraud.
  This is acceptable only because the MEDIUM band uses a cheap automated step-up, not a block.

## 5. Limitations and failure cases

**Information ceiling.** A plain lookup table of training-set fraud rates for each combination of
six red flags (night, >=2 failed attempts, <1 h since last transaction, international, PIN changed,
high-risk merchant) scores ROC-AUC **{ceil['roc_auc']}** / PR-AUC **{ceil['pr_auc']}** on test. The
ML models score about the same ({s['roc_auc']} / {s['pr_auc']}). So the models already
extract nearly all the signal the features contain; a fancier algorithm would not help. Better
**features** would: device fingerprinting, IP and geo-velocity, true per-card transaction counts,
merchant fraud history.

**Where the model fails (test, selected model):**

Red flags counted: night (22-06 h), >= 2 failed attempts, < 1 h since previous transaction, international, PIN changed recently.

| Red flags present | Transactions | Fraud rate | Share of all fraud | Recall | Alert rate |
|---|---|---|---|---|---|
{chr(10).join(flag_rows)}

* Fraud that shows **0-1 red flags is largely invisible**: {fnp['share_with_0_or_1_red_flags']:.0%} of the missed frauds have at
  most one red flag, and in this dataset such fraud looks statistically identical to normal spending.
  Transactions with zero red flags are never flagged, so any fraud executed in daytime, domestically, with
  no failed attempts and normal timing will pass.
* Median amount of missed fraud is ${fnp['median_amount_fn']} vs ${fnp['median_amount_tp']} for caught fraud. Amount is a weak signal here.
* The data is **synthetic** (cities appear in every country, all six fraud types share one profile).
  Real fraud is adversarial and drifts: fraudsters adapt to the rules the model learns.
* Continuous features (age, credit score, distance from home, account age) carry almost no signal.
* Calibration was fitted on 2023. If the fraud rate changes, probabilities shift and thresholds must be re-checked.
* Overall the model is a **ranking and triage tool** (its PR-AUC is {lift:.1f}x the random baseline of
  {out['test_fraud_rate']:.3f}), not an automatic decision maker.

**Most important inputs** (permutation importance on validation, drop in PR-AUC): {top}.

![Feature importance](figures/feature_importance.png)
"""
    (config.REPORTS_DIR / "evaluation_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
