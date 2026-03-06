# BigMart Sales Prediction

## Project Overview

BigMart Sales Prediction is an end-to-end machine learning project that forecasts product-level sales for BigMart outlets. The project is organized as a structured ML pipeline with reusable modules for preprocessing, feature engineering, model training, and evaluation, while retaining notebooks for exploratory analysis.

## Problem Statement

Retail teams need reliable sales estimates to optimize inventory, pricing, and outlet-level planning. This project predicts Item Outlet Sales using product and store attributes, and compares multiple regression models to select the best-performing approach.

## Dataset Description

The training data is expected at:

data/raw/bigmart_train.csv

Typical fields used in this project include:

- Product features (for example: item type, item weight, MRP, fat content, visibility)
- Outlet features (for example: outlet identifier, outlet size, outlet type, establishment year)
- Target variable: Item Outlet Sales

## Exploratory Data Analysis

EDA is performed in the exploration notebook and focuses on:

- Missing value analysis across feature columns
- Distribution analysis of target sales values
- Basic quality checks such as duplicates and feature-level inconsistencies
- Visual inspection of variable distributions and relationships

Important visual outputs are exported to reports/visuals.

## Feature Engineering

The pipeline applies reusable transformations from src/data_preprocessing.py and src/feature_engineering.py:

- Duplicate removal and missing value handling
- Interpolation-based treatment for Item Weight and Item Visibility
- Category normalization for Item Fat Content
- Outlet Size imputation based on Outlet Type
- Derived Outlet Age from Outlet Establishment Year
- Categorical encoding with OrdinalEncoder
- Feature selection for model-ready training data

## Models Used

The training pipeline evaluates the following regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Each model is evaluated on a train/test split using:

- RMSE (Root Mean Squared Error)
- R² Score

The best model is selected automatically based on lowest RMSE.

## Results

Latest run summary (from reports/training_metrics.json):

- Best Model: LinearRegression
- RMSE: 1142.90
- R² Score: 0.5194

Model artifacts are saved to:

- models/bigmart_model.pkl
- models/encoders.joblib
- models/feature_names.json

## Project Structure

```text
bigmart-sales-prediction/
├── data/
│   ├── raw/
│   │   └── bigmart_train.csv
│   └── processed/
├── models/
├── notebooks/
│   └── bigmart_analysis.ipynb
├── reports/
│   ├── training_metrics.json
│   └── visuals/
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
├── requirements.txt
└── README.md
```

## How to Run the Project

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Ensure dataset is available at data/raw/bigmart_train.csv

3) Train models and save best model

```bash
python src/train_model.py
```

4) (Optional) Run evaluation and export plots

```bash
python src/evaluate_model.py --input data/processed/big_mart_train_processed.csv --model models/bigmart_model.pkl
```

## Future Improvements

- Add robust hyperparameter tuning with GridSearchCV or Optuna
- Use cross-validation based model selection in addition to holdout metrics
- Add feature importance diagnostics and model explainability (SHAP)
- Add automated tests and CI checks for pipeline reliability
- Add experiment tracking for reproducible model comparisons
