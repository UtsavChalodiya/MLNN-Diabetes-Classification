# MLNN Diabetes Classification — Random Forest vs. XGBoost (ChatGPT vs. Claude)

This repository contains two complete, reproducible machine learning workflows generated with **ChatGPT** and **Claude**—plus human-led model improvements and error analysis—to predict diabetes (`outcome`) on the `MLNN_assignment_data_2026A.xlsx` dataset (`776` raw records, `768` unique rows after removing `8` exact duplicates; `500` negative / `268` positive).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── chatgpt/
│   ├── chatgpt_clean_flow.ipynb          # Complete ChatGPT baseline + improved pipeline & error analysis
│   ├── MLNN_assignment_data_2026A.xlsx   # Input dataset
│   ├── MLNN_PreSplit_Cleaned.xlsx        # Leakage-free pre-split dataset (NaNs preserved)
│   ├── MLNN_Cleaned_Dataset.xlsx         # EDA copy + 7-sheet cleaning audit workbook
│   ├── MLNN_EDA_Results.xlsx             # EDA statistical tests & correlations
│   ├── class_distribution.png / boxplots.png / correlation_heatmap.png / feature_correlation.png
│   └── MLNN_Model_Results/               # Trained .joblib models, CSV/XLSX metrics, and diagnostic plots
└── claude/
    ├── claude_clean_flow.ipynb           # Complete Claude baseline + improved pipeline & error analysis
    ├── MLNN_assignment_data_2026A.xlsx   # Input dataset
    ├── diabetes_clean.csv                # EDA copy (IQR-capped & median-imputed)
    ├── eda_output/                       # EDA CSV tables and 4 plots
    └── results/                          # Trained .joblib models, predictions.npz, CSVs, and plots/
```

## Quick Start (Reproducing All Results & Plots)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the **ChatGPT** workflow (from inside `chatgpt/`):
   ```bash
   cd chatgpt
   jupyter notebook chatgpt_clean_flow.ipynb
   ```
   Execute **Run All** to reproduce all EDA plots, baseline & improved models across `60/40`, `70/30`, and `80/20` splits, convergence curves, ROC curves, feature importances, and false-negative error analysis.
3. Run the **Claude** workflow (from inside `claude/`):
   ```bash
   cd claude
   jupyter notebook claude_clean_flow.ipynb
   ```
   Execute **Run All** to reproduce all `eda_output/` and `results/plots/` outputs.

## Key Methodology Highlights

- **Data Recovery without Dropping Valid Records:** Standardizes headers, strips whitespace and quotes, converts decimal commas (e.g., `0,351`), parses unit suffixes (`mg/dL`, `mmHg`, `kg/m2`), maps `'zero'` to `0.0`, converts biologically impossible zeros and extreme outliers (`Age` = `-25`, `500`) to `NaN`, and harmonizes all 10 target label variants (`0`/`1`, `Yes`/`No`, `Pos`/`Neg`, `Positive`/`Negative`, `true`/`false`). Only `8` exact duplicates are removed (`776 -> 768` rows).
- **Leakage-Free Modeling:** Imputation (`SimpleImputer` in baseline; `KNNImputer` in improved models), optional IQR capping, and row-wise domain feature engineering run strictly inside `scikit-learn` `Pipeline` objects across `60/40`, `70/30`, and `80/20` stratified splits (`random_state=42`).
- **Human-Led Improvements:** Addresses baseline class-imbalance omissions (`scale_pos_weight` for ChatGPT XGBoost), adds `KNNImputer` + clinical interactions (`glucose * bmi`, ratio/log/clinical threshold flags), tightens tree regularization, applies out-of-fold CV decision threshold tuning, evaluates a Soft-Voting (`RF + XGBoost`) ensemble, and inspects False Negative vs. True Positive clinical profiles.

## Summary of Best Test Results (`70/30` Split)

| Pipeline | Model | CV Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ChatGPT** | Baseline RF | 0.50 | 0.7532 | 0.6304 | 0.7160 | 0.6705 | 0.8226 | 0.7231 |
| **ChatGPT** | Baseline XGBoost | 0.50 | 0.7489 | 0.6769 | 0.5432 | 0.6027 | 0.8216 | 0.7330 |
| **ChatGPT** | Improved RF | 0.41 | 0.7403 | 0.5929 | **0.8272** | **0.6907** | 0.8314 | 0.7175 |
| **ChatGPT** | Improved XGBoost | 0.55 | 0.7229 | 0.5914 | 0.6790 | 0.6322 | **0.8365** | **0.7449** |
| **Claude** | Baseline RF | 0.50 | **0.7619** | 0.6383 | 0.7407 | 0.6857 | 0.8337 | 0.7366 |
| **Claude** | Baseline XGBoost | 0.50 | 0.7403 | 0.6082 | 0.7284 | 0.6629 | 0.8323 | 0.7337 |
| **Claude** | Improved RF | 0.43 | 0.7403 | 0.5946 | 0.8148 | 0.6875 | 0.8267 | 0.7164 |
| **Claude** | Soft Voting Blend (`60/40`) | 0.43 | 0.7338 | 0.5776 | **0.8692** | **0.6940** | 0.8206 | 0.6931 |
