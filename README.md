# MLNN Diabetes Classification — Random Forest vs. XGBoost (ChatGPT vs. Claude)

This repository contains two complete, reproducible machine learning workflows generated with **ChatGPT** and **Claude**—plus human-led model improvements and error analysis—to predict diabetes (`outcome`) on the `MLNN_assignment_data_2026A.xlsx` dataset (`776` raw records, `768` unique rows after removing `8` exact duplicates; `500` negative / `268` positive).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── MLNN_Assignment_Report_Utsav_Chalodiya.pdf
├── MLNN_Assignment_Report_Utsav_Chalodiya.docx
├── code/
│   ├── chatgpt_diabetes_classification.ipynb  # Complete ChatGPT baseline + improved pipeline & error analysis
│   ├── claude_diabetes_classification.ipynb   # Complete Claude baseline + improved pipeline & error analysis
│   └── MLNN_assignment_data_2026A.xlsx        # Input dataset (placed next to notebooks so Run All works directly)
├── chatgpt/
│   ├── chatgpt chat.pdf                       # Full ChatGPT conversation export
│   ├── MLNN_assignment_data_2026A.xlsx        # Input dataset
│   ├── MLNN_PreSplit_Cleaned.xlsx             # Leakage-free pre-split dataset (NaNs preserved)
│   ├── MLNN_Cleaned_Dataset.xlsx              # Pre-imputation EDA copy + 7-sheet cleaning audit workbook
│   ├── MLNN_EDA_Results.xlsx                  # Pairwise pre-imputation EDA statistical tests & correlations
│   ├── class_distribution.png / boxplots.png / correlation_heatmap.png / feature_correlation.png
│   └── MLNN_Model_Results/                    # Trained .joblib models, CSV/XLSX metrics, and diagnostic plots
└── claude/
    ├── claude chat.pdf                        # Full Claude conversation export
    ├── MLNN_assignment_data_2026A.xlsx        # Input dataset
    ├── diabetes_clean.csv                     # Pre-imputation EDA copy (NaNs preserved for unbiased EDA)
    ├── eda_output/                            # Pairwise EDA CSV tables and 4 plots
    └── results/                               # Trained .joblib models, predictions.npz, CSVs, and plots/
```

## Quick Start (Reproducing All Results & Plots)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Navigate to the `code/` folder (which contains both notebooks and `MLNN_assignment_data_2026A.xlsx`):
   ```bash
   cd code
   ```
3. Run either notebook (**Run All**) to reproduce all EDA plots, baseline & improved models across `60/40`, `70/30`, and `80/20` splits, convergence curves, ROC curves, feature importances, and false-negative error analysis:
   ```bash
   jupyter notebook chatgpt_diabetes_classification.ipynb
   jupyter notebook claude_diabetes_classification.ipynb
   ```

## Key Methodology Highlights

- **Data Recovery without Dropping Valid Records:** Standardizes headers, strips whitespace and quotes, converts decimal commas (e.g., `0,351`), parses unit suffixes (`mg/dL`, `mmHg`, `kg/m2`), maps `'zero'` to `0.0`, converts biologically impossible zeros and extreme outliers (`Age` = `-25`, `500`) to `NaN`, and harmonizes all 10 target label variants (`0`/`1`, `Yes`/`No`, `Pos`/`Neg`, `Positive`/`Negative`, `true`/`false`). Only `8` exact duplicates are removed (`776 -> 768` rows).
- **Pre-Imputation EDA & Leakage-Free Pipelines:** EDA statistics, group tests, boxplots, and correlations run pairwise on observed pre-imputation data (`NaN`s intact), while imputation (`SimpleImputer` in baseline; `ScaledKNNImputer` in improved models), optional IQR capping, and row-wise domain feature engineering run strictly inside `scikit-learn` `Pipeline` objects across `60/40`, `70/30`, and `80/20` stratified splits (`random_state=42`).
- **Human-Led Improvements:** Addresses baseline class-imbalance omissions (`scale_pos_weight` for ChatGPT XGBoost), adds `ScaledKNNImputer` (`StandardScaler` -> `KNNImputer` -> inverse scale) + clinical interactions (`glucose * bmi`, ratio/log/clinical threshold flags), tightens tree regularization, applies out-of-fold CV decision threshold tuning, evaluates a Soft-Voting (`RF + XGBoost`) ensemble, and inspects False Negative vs. True Positive clinical profiles.

## Summary of Best Test Results (`70/30` Split)

| Pipeline | Model | CV Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ChatGPT** | Baseline RF | 0.50 | 0.753 | 0.630 | 0.716 | 0.670 | 0.823 | 0.723 |
| **ChatGPT** | Baseline XGBoost | 0.50 | 0.749 | 0.677 | 0.543 | 0.603 | 0.822 | 0.733 |
| **ChatGPT** | Improved XGBoost | 0.49 | 0.736 | 0.600 | 0.741 | 0.663 | **0.828** | **0.744** |
| **ChatGPT** | Soft Voting Blend | 0.39 | 0.727 | 0.582 | **0.790** | **0.670** | 0.826 | 0.730 |
| **Claude** | Baseline RF | 0.50 | **0.762** | 0.638 | 0.741 | **0.686** | **0.834** | **0.737** |
| **Claude** | Baseline XGBoost | 0.50 | 0.740 | 0.608 | 0.728 | 0.663 | 0.832 | 0.734 |
| **Claude** | Improved XGBoost | 0.47 | 0.732 | 0.589 | 0.778 | 0.670 | 0.831 | 0.721 |
| **Claude** | Soft Voting Blend | 0.43 | 0.740 | 0.596 | **0.802** | 0.684 | 0.830 | 0.717 |
| **Claude** | Improved XGBoost (`60/40`) | 0.39 | 0.705 | 0.546 | **0.888** | 0.676 | 0.824 | 0.708 |
