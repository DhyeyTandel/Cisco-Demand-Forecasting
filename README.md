# Cisco Champions League - Demand Forecasting (Phase 1)

This repository contains the advanced algorithmic solution for the Phase 1 Strategic Demand Forecasting problem for the Cisco Champions League competition.

## Project Overview

The objective is to accurately predict the FY26 Q2 booking units for 30 distinct Cisco products, minimizing the Mean Absolute Percentage Error (MAPE). 
The forecasting framework combines analytical rigor, advanced machine learning ensembles, and human expertise weighting.

## Features & Methodology

1. **Strategic Forecasting Framework**: 
   - Engineered lookback periods (`lag_1`, `lag_4`, `lag_8`) and rolling demand statistics.
   - Identified volatility using the Coefficient of Variation (CV) to categorize product forecastability into Easy, Moderate, and Hard tiers.
   - Mitigated risk analytically by transforming SCMS/VMS customer concentrations and "Big Deal Ratios" into features.

2. **Advanced Machine Learning Ensemble**:
   - **XGBoost & Random Forest**: Captures multi-variable non-linear interactions; optimized on a per-product basis using GridSearchCV.
   - **Exponential Smoothing (ETS)**: Acts as a robust baseline for products with heavy seasonal trends.
   - **Ridge Regression**: Provides robust linear regularization.

3. **Human-AI Blend (Stacking)**:
   - Evaluated the historical bias and accuracy of 3 separate human planning teams (Demand Planner, Marketing, Data Science).
   - Weighted the ML ensemble outputs against human predictions based on those historical accuracy scores to create final minimized-error predictions.

## Repository Contents

* `advanced_model_script.py`: The complete end-to-end Python pipeline handling data extraction, training, and cross-validation ensembling.
* `fy26_q2_advanced_model.ipynb`: A generated Jupyter Notebook visualizing the model cross-validation, feature importances, and evaluation metrics used in the pipeline.
* `fy26_q2_predictions.csv`: The final generated booking predictions for the 30 products for FY26 Q2 along with confidence tiers and component accuracy.
* `CFL_External Data Pack_Phase1.xlsx`: The raw input data containing actuals and human forecasts.

## Getting Started

To recreate the execution and data dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib jupyter jupytext scikit-learn xgboost statsmodels openpyxl
```
