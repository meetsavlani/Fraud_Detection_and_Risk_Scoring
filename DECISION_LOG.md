# Decision Log

Every key decision made while building this project, with the reason behind it.
Entries are in the order the decisions were made. Numbers quoted here come from
the scripts in this repository (EDA notebook, `src/train.py`, `src/evaluate.py`).

---

## Phase 0: Dataset

### D01. Use the Kaggle "Bank Transaction Fraud Detection" dataset
- **Source:** https://www.kaggle.com/datasets/nafiulislam490/bank-transaction-fraud-detection-dataset
- **What it is:** 1,000,000 transactions, 26 columns, 2020-01-01 to 2024-12-30, binary target `is_fraud`.
- **Why:** public, legitimate source; it has a target column, a timestamp (which enables a realistic time-based split), and the feature types the assignment asks for (amount, time, merchant, age, previous transactions, failed attempts, location).
- **Caveat:** profiling (D06) shows it is **synthetically generated**. That is acceptable for the assignment, but it caps achievable performance. This is stated openly in every report.

### D02. Do not commit the CSV to GitHub
- **Why:** the file is 154 MB, above GitHub's 100 MB per-file limit, and the dataset licence belongs to the Kaggle author. The README gives download steps and the expected path `data/bank_fraud.csv`.

### D03. Read the CSV explicitly as UTF-8
- **Why:** a quick byte check showed "São Paulo" is stored as UTF-8. Being explicit avoids platform-dependent mojibake (the Windows console showed `S�o Paulo`).

---

## Phase 1: Data understanding and quality

### D04. Cleaning rules (in `src/data.py`)
- Strip whitespace on text columns, so `"Grocery "` and `"Grocery"` cannot become two categories.
- Drop exact duplicates, then duplicate `transaction_id`s (keep first).
- Drop rows with no valid label or date, because they can be neither trained on nor placed in time.
- Physically impossible values (negative amount, hour outside 0-23, credit score outside 300-850, age under 18, a binary flag that is not 0/1) are **set to NaN, not dropped**. The pipeline's imputer then handles them like any missing value.
- **Why:** this dataset has 0 nulls, 0 duplicates and 0 invalid values, but the API and future data may not. The same rules make the pipeline robust, and the cleaning report is printed on every training run, so the step is auditable.

### D05. Outliers are kept, not removed
- `transaction_amount` is heavily right-skewed (median $73, max $46,130). `amount / balance` reaches 31×.
- **Why keep them:** in fraud, extreme values are often the signal itself. Removing them would remove fraud. Instead:
  - a `log1p` transform tames the tail for the linear model;
  - tree models are insensitive to monotone scale;
  - the top amount decile does have a slightly higher fraud rate (6.1% vs 5.3%).

### D06. Flag the dataset as synthetic and adjust expectations
Evidence:
- Every city appears in every country ("London" under "USA").
- `fraud_type` profiles are identical across all six types.
- Fraud risk moves in clean steps: night hours, failed attempts ≥ 2, 3 merchant categories, international, PIN changed, < 1 h since last transaction.
- Continuous features (age, credit score, distance, account age, balance) are essentially flat versus fraud rate.

**Consequence:** expect modest ROC-AUC (~0.7) and treat it honestly instead of chasing inflated scores.

---

## Phase 2: Leakage control

### D07. Drop `fraud_type`: target leakage
- It is `"None"` exactly when `is_fraud = 0` and a fraud type exactly when `is_fraud = 1` (perfect cross-tab).
- In reality this label is only known after an investigation, so it is never available at prediction time. Keeping it would give a fake ~100% accuracy.

### D08. Drop `transaction_id` and `customer_id`
- **Why:** identifiers carry no generalisable signal. A model could memorise them, and they make no sense for new customers.
- **Checked:** whether customers repeat fraud (which would justify leak-safe customer-history features). 3.28% of customers have ≥ 2 frauds against 3.20% expected under independent random labelling, so there is no customer-level signal to exploit.

### D09. Drop `country` and `city`
- **Why:** the pairs are generated independently, so the location data is internally contradictory and unreliable. Fraud rate differences between countries and cities are within ±0.1 pp, which is noise.
- Geographic risk is still represented by `is_international` (9.9% vs 4.8% fraud), which is consistent and meaningful.

### D10. Re-derive time flags inside the pipeline
- Drop the raw `transaction_date` and `transaction_time`. The calendar date does not generalise to future periods, and day-of-week and month showed no signal.
- `is_night_transaction` is dropped and **recomputed from `hour_of_day`** in the pipeline (verified: it equals hour ∈ {22..6} on all 1M rows).
- **Why:** the API then only needs the hour, and training and serving compute the flag with the same code.

### D11. EDA relationships to the target are computed on the training split only
- **Why:** the assignment forbids using test data for feature selection. Overall structure (types, nulls, duplicates, class balance) is checked on the full data. Every "is this feature predictive?" plot uses training years only.

---

## Phase 3: Splitting strategy

### D12. Time-based split: train 2020-22, validation 2023, test 2024
- **Sizes:** train 601,002, validation 199,673, test 199,325 rows. Fraud rates: 5.52%, 5.58%, 5.49%.
- **Why time-based rather than random stratified:**
  - production scoring is always on the future, and a chronological split measures exactly that;
  - a random split can leak future patterns into training.
- Stratification is not needed: the yearly fraud rate is stable (5.49%-5.58%), so every split already has the same class balance.

### D13. A separate validation year instead of cross-validation on test
- **Why:** hyperparameter tuning, model selection, probability calibration and threshold choice all happen on 2023. The 2024 test set is used **once**, for the final report, so the reported numbers are an unbiased estimate.
- With 600k training rows a single large holdout is statistically stable (±0.002 AP between neighbouring configs) and far cheaper than k-fold. Random k-fold would also break time order.

---

## Phase 4: Preprocessing and feature engineering

### D14. One sklearn `Pipeline` for everything, saved together with the model
- **Steps:** `FeatureEngineer` → `ColumnTransformer` (numerics: median impute (+ scale); categoricals: most-frequent impute + one-hot).
- **Why:**
  - `fit` is only ever called on training data, so imputer medians, scaler means and category lists never see validation or test data;
  - the API loads the same object, so serving cannot drift from training.

### D15. Engineered features (all stateless and row-wise, so nothing to leak)

| Feature | Reason |
| --- | --- |
| `is_night` | Hours 22-06 have ~2× fraud rate (7.96% vs 4.06% on train). |
| `amount_to_balance_ratio` | Draining a large share of the balance is a classic fraud pattern. Makes amount relative to the customer. |
| `log_amount`, `log_balance` | Linearise heavy-tailed money columns for logistic regression. |
| `multiple_failed_attempts` | Fraud jumps from 4.5% to 14.6% exactly at ≥ 2 attempts (train), a step a linear model cannot fit from the raw count. |
| `rapid_succession` | < 1 h since the previous transaction: 8.0% vs 5.3% fraud on train (velocity signal). |
| `risk_signal_count` | Number of red flags firing together. Train data: 0 flags 1.8%, 1 flag 6.4%, 2 flags 11.5%, 3 flags 16.5%, 4 flags 22.0% fraud. |

- Thresholds such as "≥ 2 attempts" and "< 1 h" were read from training-data EDA only.

### D16. One-hot encoding for categoricals, `handle_unknown="ignore"`
- **Why:**
  - low cardinality (15 merchants, 6 payment methods, 5 devices), so one-hot is cheap and needs no target information (unlike target encoding, which can leak);
  - `ignore` turns an unseen category into all-zeros instead of crashing.
- The API additionally rejects unknown categories with a 422, so bad input is visible rather than silent.

### D17. Scale only for logistic regression
- **Why:** LR uses gradient-based optimisation and an L2 penalty, both sensitive to feature scale. Trees split on order, so scaling is unnecessary for them.

### D18. Median / most-frequent imputation
- **Why:** median is robust to the heavy tails (D05). There are no nulls today, but the imputers protect the API and future data. They are fitted on train only.

---

## Phase 5: Class imbalance

### D19. Use `class_weight="balanced"`, not SMOTE
- Fraud is 5.5%, an imbalance of ~17:1.
- **Why class weights:**
  - each fraud row counts ~17× in the loss, so the model cannot win by predicting "legit" for everything;
  - no synthetic rows are created, so there is no risk of resampled points leaking across splits;
  - it works natively with all three algorithms;
  - it adds no training time on 1M rows.
- **Why not SMOTE:** it interpolates between neighbours, which is meaningless for one-hot categoricals and binary flags. It must also be applied strictly inside training folds only.
- **Resampling is never applied to validation or test data.**
- **Honest observation:** in an experiment, HistGradientBoosting with and without class weights reached almost the same validation PR-AUC (0.1265 vs 0.1253). Ranking quality is limited by the data, not by the imbalance. Class weights mainly shift probabilities, which is why calibration (D22) is needed.

---

## Phase 6: Models and selection

### D20. Baselines and candidates
- **Baseline:** `DummyClassifier(strategy="prior")`. Its PR-AUC equals the fraud rate (~0.055); any useful model must beat it.
- **Candidates:**
  - Logistic Regression: linear, interpretable, also acts as a strong simple baseline;
  - Random Forest: bagged trees, captures interactions, robust;
  - HistGradientBoosting: boosted trees, usually the strongest on tabular data, fast on 1M rows, small model file.

### D21. Hyperparameters tuned, metric used to select
- **LR:** `C` ∈ {0.01, 0.1, 1, 10}.
- **RF:** `max_depth` ∈ {12, None} × `min_samples_leaf` ∈ {50, 200}.
- **HGB:** `learning_rate` ∈ {0.05, 0.1} × `max_leaf_nodes` ∈ {15, 31}, with early stopping.
- **Selection metric: Average Precision (PR-AUC) on validation**, not accuracy.
  - Accuracy is 94.5% for a model that never flags anything.
  - PR-AUC focuses on the minority class and is threshold-free, so model choice and threshold choice stay separate decisions.

### D22. Calibrate probabilities (Platt / sigmoid) on the validation year
- **Why:** class weighting inflates raw scores. On validation the raw HGB scores average 0.43, while the true fraud rate is 5.6%. The API promises a `fraud_probability`, so it should be a real probability.
- Sigmoid calibration is monotonic, so ranking (ROC-AUC, PR-AUC) is unchanged. It is fitted on validation with the underlying pipeline frozen (`FrozenEstimator`).

### D23. Check the "information ceiling"
- A 64-cell lookup table of empirical fraud rates over the six red flags, learned on train, scores validation ROC-AUC 0.722 and PR-AUC 0.122. The ML models score about the same.
- **Conclusion:** the models extract nearly all the signal these features contain. Better performance needs better data (device fingerprinting, true velocity counts, merchant risk history), not a more complex algorithm.


### D24. Final selection: HistGradientBoosting (`learning_rate=0.05`, `max_leaf_nodes=15`)

Validation (2023) results:

| Model | Best params | Val PR-AUC | Val ROC-AUC |
| --- | --- | --- | --- |
| Dummy (prior) | - | 0.0558 | 0.500 |
| Logistic Regression | C = 0.01 | 0.1249 | 0.7197 |
| Random Forest | max_depth = 12, min_samples_leaf = 200 | 0.1253 | 0.7224 |
| **HistGradientBoosting** | lr = 0.05, max_leaf_nodes = 15 | **0.1271** | **0.7237** |

- **Why HGB:**
  - highest validation PR-AUC, the stated selection objective;
  - handles non-linear step effects and interactions natively and needs no scaling;
  - trains in ~12 s and saves to a 93 KB model file, versus 3.4 MB for the RF;
  - early stopping limits overfitting.
- **Honest note:** the three learners differ by only 0.002 PR-AUC. That says more about the data (D23) than the algorithms.
- **Observation:** LR was insensitive to `C` (0.01 to 10 changed PR-AUC by 0.00001). With 600k rows and 47 encoded features (21 numeric + 26 one-hot), regularisation hardly matters.
- The test set (2024) confirmed the same ranking: HGB ROC-AUC 0.729 / PR-AUC 0.126, RF 0.727 / 0.124, LR 0.725 / 0.124. **The test set was not used for the choice.**

---

## Phase 7: Decision threshold and risk bands

### D25. Thresholds are chosen on validation and only reported on test
- **Why:** moving a threshold after looking at test results would turn the test set into a tuning set and inflate the reported numbers. That is forbidden by the assessment rules and is bad practice.

### D26. REVIEW threshold = highest threshold that still catches ≥ 50% of fraud on validation (p ≥ 0.0896)
- **Why a recall target:**
  - a false negative is lost money plus a reimbursement;
  - a false positive in the MEDIUM band costs a step-up check (OTP / call-back), which is cheap and automated;
  - so we accept many cheap false alarms to catch at least half of all fraud.
- **Result on test:** recall 50.6% (it generalised), precision 12.2%, 22.7% of transactions get a step-up.
- **Why not a pure cost formula:** with an average fraud of ~$225 and a review cost of ~$10, the cost-optimal threshold sits below the base rate, so it would challenge almost everyone. Review capacity is the real constraint.

### D27. HIGH threshold = lowest threshold where validation precision ≥ 3× the fraud rate (p ≥ 0.1483)
- **Why:** human analysts are scarce. HIGH must be a small, sharp queue: about 5% of traffic in which fraud is ~3× more common than average.
- **First attempt:** the F1-optimal threshold (0.110). Rejected, because it would send ~12.5% of all traffic to priority manual review, too many for a manual queue.
- **Result on test:** HIGH band precision 16.6% (3.0× the base rate), 15.6% of all fraud, 5.2% of traffic.

### D28. No automatic BLOCK decision
- **Why:** even in the HIGH band ~83% of transactions are legitimate. Auto-declining would hurt more genuine customers than fraudsters.
- Decisions are therefore APPROVE (LOW) or REVIEW (MEDIUM: step-up, HIGH: priority analyst). This matches the example response in the brief (`HIGH` → `REVIEW`).
- Thresholds are stored in `models/model_metadata.json`, so the business can move them without retraining.

---

## Phase 8: API design

### D29. FastAPI, model loaded once at startup (lifespan hook)
- **Why:** requests only call `predict_proba` on an already-fitted pipeline, so there is no retraining, low latency (~15 ms single prediction), and the same transformations as training.
- If the model file is missing or corrupt, the service still starts. `/health` and `/predict` then return **503** with the reason, so orchestrators can detect it instead of the process crash-looping.

### D30. Strict input validation (Pydantic `strict=True`, `extra="forbid"`)
- **All 17 model inputs are required.** For a risk decision an explicit 422 is safer than silently imputing a missing field.
- **Strict types:** `"250"` is not a number, `1` is not a boolean, `2.5` is not an hour. Silent coercion hides client bugs.
- **Ranges:** amount > 0, hour 0-23, credit score 300-850, age 18-120, and so on.
- **Categories:** checked against the categories the model was trained on (read from the saved model), so an unknown merchant returns 422 with the allowed list.
- **Unknown fields** are rejected (a misspelled `amout` is not ignored).
- `transaction_id` is optional and only echoed back, so batch results can be matched.

### D31. HTTP status codes
- **200:** success.
- **400:** body is not valid JSON.
- **422:** valid JSON but violates the schema (missing field, wrong type, out of range, empty or oversized batch).
- **503:** model not loaded.
- **Why distinguish 400 and 422:** "I could not parse your request" is different from "I parsed it but it is invalid".

### D32. Batch endpoint: `{"transactions": [...]}`, 1-1000 items, all-or-nothing
- **Why all-or-nothing:** partial results are easy to misread. If one item is invalid, the 422 error `loc` points at its index (e.g. `["body","transactions",1,"credit_score"]`).
- **Why a cap of 1000:** protects the service from huge payloads. One vectorised `predict_proba` call per batch is far faster than looping over singles.
- The response adds a summary count per risk band.

### D33. Field mapping from the brief's example request
The brief's example fields map to dataset columns as follows:

| Brief example field | Dataset column |
| --- | --- |
| `amount` | `transaction_amount` |
| `merchant_category` | `merchant_category` |
| `transaction_hour` | `hour_of_day` |
| `previous_declines_24h` | `failed_attempts` (closest equivalent) |
| `customer_age_days` | no exact equivalent; the dataset has `customer_age` (years) and `account_age_years` |

The API uses the dataset's real column names, so there is no translation layer that could drift. The mapping is documented in the README.

---

## Phase 9: Testing and reliability

### D34. Test strategy
- **API tests (`tests/test_api.py`):**
  - valid single prediction, and that the prediction comes from the model (a risky transaction scores higher than a safe one);
  - risk band and decision are consistent with the documented thresholds;
  - API output equals the offline pipeline, which guards against train/serve skew;
  - missing fields, wrong types, out-of-range values, unknown category, extra field, `null`, malformed JSON (400);
  - batch: valid, matches single predictions, empty batch, malformed batch bodies, one bad item (index reported), batch too large;
  - model missing gives 503;
  - **restart test:** launch a real `uvicorn` process, predict, stop it, launch again, and get the identical prediction.
- **Unit tests (`tests/test_preprocessing.py`):**
  - leakage columns are never features;
  - the split is chronological and disjoint;
  - engineered feature values are correct;
  - imputer statistics come only from the data passed to `fit`;
  - unseen categories and NaNs do not crash.

### D35. A bug caught by the tests and fixed
- The first `clean()` stripped whitespace with `.str.strip()` on every object column. In a numeric column containing some junk text, that turned **every real number into NaN**.
- **Fix:** strip only the known text columns, and only values that are actually strings.
- **Impact on results:** none on the real CSV, which has no such values. The cleaning report shows 0 changes. The models were still retrained from the final code so every artifact matches it.

### D36. Commit the trained model (93 KB) but not the data
- **Why:** reviewers can run the API and tests immediately after cloning. `python -m src.train` reproduces the model exactly (fixed `random_state`, deterministic pipeline).

---

## Phase 10: Monitoring and retraining (planned, documented in README)

### D37. Monitor inputs, scores and outcomes separately
- **Input drift:** PSI per feature (alert above 0.2) and category frequency shifts.
- **Score drift:** alert-rate per band per day. A sudden jump in REVIEW volume is the earliest warning.
- **Outcome metrics:** precision and recall per week once chargeback labels arrive (they lag by weeks).
- **Why all three:** labels are delayed, so input and score drift are the only real-time signals.

### D38. Safe retraining
- Retrain on a rolling window, keep the same time-based train/validation/test protocol, and compare against the current model on the same newest holdout.
- Promote only if PR-AUC is not worse and recall at the REVIEW threshold holds.
- Shadow-deploy first: score live traffic in parallel without acting on it.
- Keep the previous `fraud_model.joblib` for one-step rollback.
