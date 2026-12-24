# Data

The dataset is not committed (154 MB, above GitHub's 100 MB file limit).

1. Download **Bank Transaction Fraud Detection Dataset** from Kaggle:
   https://www.kaggle.com/datasets/nafiulislam490/bank-transaction-fraud-detection-dataset
2. Unzip it and save the CSV as `data/bank_fraud.csv`.

Expected: 1,000,000 rows, 26 columns, `transaction_date` from 2020-01-01 to 2024-12-30, target `is_fraud`.

Optional, with the Kaggle CLI configured:

```bash
kaggle datasets download -d nafiulislam490/bank-transaction-fraud-detection-dataset -p data --unzip
# then rename the extracted CSV to data/bank_fraud.csv
```
