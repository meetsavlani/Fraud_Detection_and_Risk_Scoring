# Data

The dataset is not committed (154 MB, above GitHub's 100 MB file limit).

1. Download **Bank Transaction Fraud Detection Dataset** from Kaggle:
   https://www.kaggle.com/datasets/nafiulislam490/bank-transaction-fraud-detection-dataset
2. Unzip it and save the CSV as `data/bank_fraud.csv`.

Expected: 1,000,000 rows, 26 columns, `transaction_date` from 2020-01-01 to 2024-12-30, target `is_fraud`.

## Preprocessed data

After training, run `python -m src.make_processed_data` to write `data/processed/`:

| File | Content |
|---|---|
| `{split}_clean.csv` | Cleaned rows: `transaction_id`, `transaction_date`, the 17 raw model inputs, the 7 engineered features, `is_fraud`. Not scaled or encoded, so it is human-readable. |
| `{split}_model_input.parquet` | The exact matrix the model receives: the saved preprocessor's output (median-imputed, one-hot encoded; 47 features) plus `is_fraud`. |
| `processed_summary.json` | Row counts, fraud rates, date ranges, column list. |

Splits: `train` (2020-22, 601,002 rows), `validation` (2023, 199,673), `test` (2024, 199,325).
The preprocessor was fitted on the training years only; validation and test are transformed with those
training statistics (nothing is refitted). Files are regenerated rather than committed (~250 MB in total).

## Download with the Kaggle CLI (optional)


```bash
kaggle datasets download -d nafiulislam490/bank-transaction-fraud-detection-dataset -p data --unzip
# then rename the extracted CSV to data/bank_fraud.csv
```
