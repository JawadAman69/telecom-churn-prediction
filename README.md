# Telecom Customer Churn: Data Audit, EDA and Baseline Models

Introduction to Data Science (CSC-487), Assignment 2: Complex Computing Problem
Muhammad Jawad, 02-134211-015, Bahria University Karachi Campus

The project audits a public telecom churn dataset, explores it, and compares Logistic Regression with K-Nearest Neighbors on customers the models have not seen.

## Files

| Path | Content |
|---|---|
| `notebooks/churn_analysis.ipynb` | Full analysis with all outputs: audit, cleaning, split, EDA, models, error analysis |
| `figures/` | Charts created by the notebook |
| `outputs/metrics.json` | Every number used in the report |
| `outputs/test_results.csv` | Test-set results of both models |
| `data/README.md` | How to get the dataset |
| `demo/Demonstration_Video.mp4` | Narrated demonstration video with captions: data audit, charts, a full run, metrics and recommendation |
| `requirements.txt` | Package versions used |

## Dataset

IBM *Telco Customer Churn*: 7,043 customers, 21 columns, target column `Churn`.
Source: https://github.com/IBM/telco-customer-churn-on-icp4d (Apache License 2.0), file `data/Telco-Customer-Churn.csv`.

The CSV is not stored in this repository. The notebook downloads it on the first run and checks its SHA-256 checksum. Manual steps are in `data/README.md`. IBM describes the company as fictional, and the file has no names or contact details.

## How to run

Tested with Python 3.14 on Windows. A full run takes about one minute.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
python -m nbconvert --to notebook --execute --inplace churn_analysis.ipynb
```

On Linux or macOS, activate with `source .venv/bin/activate`. You can also open the notebook in VS Code or Jupyter and choose **Run All**.

All random steps use seed 42, so a new run gives the same numbers.

## Main results (test set: 1,409 customers, 374 churners)

| Model | Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.50 | 0.640 | 0.551 | 0.592 | 0.839 |
| KNN (K = 51) | 0.50 | 0.595 | 0.570 | 0.582 | 0.835 |
| Logistic Regression | 0.32 | 0.533 | 0.722 | 0.613 | 0.839 |
| KNN (K = 51) | 0.38 | 0.533 | 0.717 | 0.611 | 0.835 |

Thresholds and K were chosen with cross-validation on the training set only. The two models are almost equal. Both miss most churners who have one-year or two-year contracts (4 of 45 found), so the model should not be used alone for that group.

## Leakage prevention

The data is split before any scaler, encoder or imputer is fitted, and these steps run inside a scikit-learn `Pipeline`. Section 10 of the notebook shows what happens when oversampling is done before the split: the F1-score of KNN (K = 1) rises falsely from 0.49 to 0.87.
