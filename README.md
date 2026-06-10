# Store Sales Time Series Forecasting

> Forecasting daily sales for 54 Favorita grocery stores across 33 product families in Ecuador.

## Problem Definition

Accurate inventory forecasting prevents both stockouts (lost revenue) and overstock (waste). This project builds a time-series ML pipeline that captures trend, seasonality, holiday effects, and store-specific patterns to forecast 15 days of future sales.

**Business question**: How many units of each product family will each store sell on each day?

## Dataset

- **Source**: [Kaggle — Store Sales: Time Series Forecasting](https://www.kaggle.com/c/store-sales-time-series-forecasting)
- **Size**: ~3M rows across 54 stores × 33 families × ~4 years
- **Target**: `sales` (continuous, unit count)
- **Notable challenge**: Multiple seasonalities, holiday effects, oil price dependence (Ecuador), zero-inflated sales

To reproduce: download all CSVs from Kaggle and place in `data/raw/`.

## Project Structure

```
store-sales-forecasting/
├── data/
│   ├── raw/          # Kaggle CSVs (not committed)
│   └── processed/    # Merged, feature-engineered data
├── notebooks/
│   ├── 01_eda.ipynb           # Time series EDA & decomposition
│   ├── 02_feature_eng.ipynb   # Lag features, rolling stats, holidays
│   └── 03_modeling.ipynb      # LightGBM training & evaluation
├── src/
│   ├── features.py   # Time series feature extraction
│   ├── train.py      # Model training with walk-forward CV
│   └── evaluate.py   # RMSLE metric, forecast visualization
├── models/
├── reports/figures/
├── requirements.txt
└── README.md
```

## Approach

### 1. Time Series EDA
- Decompose overall trend: steady growth with COVID dip
- Weekly seasonality: weekends drive ~40% more sales
- Annual seasonality: Christmas/New Year spikes
- Holiday effects: Ecuadorian national holidays analyzed separately
- Oil price correlation: Ecuador is oil-dependent, price affects consumer spending

### 2. Feature Engineering
Key features extracted from timestamp:
- **Lag features**: sales at t-7, t-14, t-28 (same day last week/month)
- **Rolling statistics**: 7-day and 28-day rolling mean/std
- **Calendar features**: day_of_week, month, is_weekend, days_to_payday
- **Holiday features**: is_holiday, holiday_type, days_until_holiday
- **Store features**: store_type, cluster, city, state

Critical: lag features computed within each store-family group to avoid leakage.

### 3. Model

| Model | CV RMSLE | Notes |
|-------|---------|-------|
| LightGBM | — | Main model |
| Per-family LightGBM | — | Separate model per product family |

Walk-forward (expanding window) cross-validation used — no future data leaks into training.

### 4. Evaluation
- Metric: RMSLE (Root Mean Squared Log Error) — matches Kaggle leaderboard
- Validation: Walk-forward CV with 3 folds

## Key Findings

*To be filled after analysis.*

## How to Reproduce

```bash
conda activate ds-projects
pip install -r requirements.txt
jupyter lab
```

## Technologies

Python 3.10 · pandas · scikit-learn · LightGBM · SHAP · matplotlib · seaborn
