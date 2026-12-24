# Data

The dataset is not committed (154 MB, above GitHub's 100 MB file limit).

1. Download **Bank Transaction Fraud Detection Dataset** from Kaggle:
   https://www.kaggle.com/datasets/nafiulislam490/bank-transaction-fraud-detection-dataset
2. Unzip it and save the CSV as `data/bank_fraud.csv`.

Expected: 1,000,000 rows, 26 columns, `transaction_date` from 2020-01-01 to 2024-12-30, target `is_fraud`.

## Processed data: `data/processed_data.csv`

Created by `python -m src.make_processed_data`. It is the final dataset after cleaning and feature engineering,
with 1,000,000 rows and 28 columns:

* `transaction_id`, `transaction_date`: kept only for traceability; they are not model inputs.
* The 17 model inputs: amount, balance, hour, age, credit score, account age, previous transactions, monthly
  frequency, distance from home, hours since last transaction, failed attempts, weekend / international /
  PIN-changed flags, merchant category, payment method, device type.
* The 7 engineered features: `is_night`, `amount_to_balance_ratio`, `log_amount`, `log_balance`,
  `multiple_failed_attempts`, `rapid_succession`, `risk_signal_count`.
* `is_fraud`: the target.
* `split`: `train` (2020-22, 601,002 rows, used to fit the model), `validation` (2023, 199,673 rows, used for
  tuning, calibration and thresholds) or `test` (2024, 199,325 rows, used for the final evaluation).

Removed from the raw data: `fraud_type` (target leakage), `customer_id`, `country`, `city`, `transaction_time`,
and `is_night_transaction` (re-derived as `is_night`). The file is not committed (183 MB).

## Download with the Kaggle CLI (optional)


```bash
kaggle datasets download -d nafiulislam490/bank-transaction-fraud-detection-dataset -p data --unzip
# then rename the extracted CSV to data/bank_fraud.csv
```
