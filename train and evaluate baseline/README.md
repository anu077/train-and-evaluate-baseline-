# Task 03 – Train and Evaluate Baseline Models

**Project:** Simulated Customer Churn (SWYNEX Data Science Internship)  
**Assignment:** Train and evaluate baseline models  
**Date:** 2026-12-29  

---

## 1. Objective

Demonstrate a correct, reproducible baseline modeling workflow:

- Perform the **train/test split before any preprocessing**
- Train and compare:
  - **Majority-class baseline** (DummyClassifier with `strategy="most_frequent"`)
  - **Logistic Regression**
- Produce clear metrics, validation evidence, and documentation

---

## 2. Inputs

| File | Description |
|------|-------------|
| `practice-data_original.csv` | Working copy of the supplied practice data (160 rows, 6 columns) |
| `data-dictionary.csv` | Field meanings (all values are fictional / synthetic) |

**Fields used for modeling**

| Field | Type | Role |
|-------|------|------|
| `tenure_months` | numeric | Feature |
| `monthly_charge` | numeric | Feature |
| `tickets` | numeric | Feature |
| `contract` | categorical (Monthly / Quarterly / Annual) | Feature (one-hot encoded) |
| `churn` | binary (0/1) | Target |
| `customer_id` | text | **Dropped** – synthetic identifier only |

No missing values were present in the supplied file. The code does **not** silently replace or impute missing values.

---

## 3. Original → Output Workflow

```
practice-data.csv  (original supplied input)
        │
        ▼
practice-data_original.csv   ← working copy (unchanged)
        │
        ▼
baseline_models.py
   1. Load data
   2. Select features + target   (no transform yet)
   3. train_test_split (stratified, random_state=42, test_size=0.20)
   4. Fit preprocessor ONLY on train
      - StandardScaler on numeric columns
      - OneHotEncoder on contract
   5. Majority baseline (DummyClassifier)
   6. LogisticRegression
   7. Evaluate & write artifacts
        │
        ▼
outputs/
   ├── metrics_comparison.csv
   ├── test_predictions.csv
   ├── logreg_coefficients.csv
   ├── train_processed.csv
   ├── test_processed.csv
   └── split_info.json
```

---

## 4. Key Design Decisions & Assumptions

1. **Split before preprocessing** – enforced in code order. Preprocessor is fitted exclusively on the training fold.
2. **Stratified split** – preserves the ~20 % churn rate in both folds.
3. **No class weighting / SMOTE** – kept as pure baselines.
4. **customer_id dropped** – it is a repeating synthetic ID (only 8 unique values) and is not a predictive feature.
5. **No missing-value imputation** – the practice file contains zero missing values; the code never calls `fillna` or `dropna`.
6. **Random state fixed** (`42`) for reproducibility.
7. **Evaluation on held-out test set only**.

**Limitations**

- Very small sample (160 rows) → high variance in metrics.
- Strong class imbalance (80 / 20) → majority baseline already achieves ~81 % accuracy.
- Logistic Regression does not outperform the majority baseline on accuracy in this run (common when signal is weak).
- Features are synthetic and limited; real-world performance would differ.

---

## 5. Results Summary

| Model                  | Accuracy | Precision | Recall | F1    | ROC-AUC |
|------------------------|----------|-----------|--------|-------|---------|
| Majority Baseline      | 0.8125   | 0.0000    | 0.0000 | 0.0000| –       |
| Logistic Regression    | 0.7812   | 0.0000    | 0.0000 | 0.0000| 0.391   |

- Majority class learned from training set = **0** (no-churn).
- Logistic Regression coefficients (sorted by absolute value) show `tenure_months` as the strongest (negative) driver in this synthetic data.

Full metrics and predictions are in `outputs/`.

---

## 6. Validation Cases

See `validation_results.csv` (filled from the supplied template).

| ID  | Case                        | Result |
|-----|-----------------------------|--------|
| T01 | Normal input                | PASS   |
| T02 | Missing / empty input       | PASS   |
| T03 | Constraint violation (order)| PASS   |

---

## 7. How to Reproduce

```bash
# From the task03_baseline_models directory
python3 baseline_models.py
```

Requirements: `pandas`, `numpy`, `scikit-learn` (tested with scikit-learn 1.10 / pandas 3.x).

All random seeds and split parameters are recorded in `outputs/split_info.json`.

---

## 8. Files Delivered

```
task03_baseline_models/
├── practice-data_original.csv      # working copy of input
├── data-dictionary.csv
├── validation-template.csv         # original template
├── validation_results.csv          # filled validation evidence
├── baseline_models.py              # main executable script (acts as notebook)
├── README.md                       # this report
└── outputs/
    ├── metrics_comparison.csv
    ├── test_predictions.csv
    ├── logreg_coefficients.csv
    ├── train_processed.csv
    ├── test_processed.csv
    └── split_info.json
```

---

*All data used is synthetic / fictional practice data supplied for the internship assignment. No real customer records or credentials are present.*
