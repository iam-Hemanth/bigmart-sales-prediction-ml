# BigMart Sales Prediction

## Project Overview

This project builds an end-to-end machine learning solution to predict retail sales for BigMart products across outlets. It includes modular data preparation, feature engineering, pipeline-based preprocessing, model training, hyperparameter tuning, and evaluation with reproducible artifacts.

## Business Problem

Retail forecasting directly affects inventory planning, stock replenishment, pricing strategy, and revenue optimization. Inaccurate forecasts can cause overstocking or stockouts, both of which increase cost and reduce customer satisfaction. This project addresses that by predicting `Item_Outlet_Sales` using product and outlet attributes.

## Dataset Description

The dataset is loaded from:

`data/raw/bigmart_train.csv`

Key columns include:

- Product-level features: `Item_Identifier`, `Item_Weight`, `Item_Fat_Content`, `Item_Visibility`, `Item_Type`, `Item_MRP`
- Outlet-level features: `Outlet_Identifier`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type`, `Outlet_Establishment_Year`
- Target column: `Item_Outlet_Sales`

## Exploratory Data Analysis

EDA is performed in the exploration notebook and focuses on:

- Data quality checks (null values, duplicates, inconsistent category labels)
- Distribution analysis of the target variable and key numeric predictors
- Category-wise sales behavior across outlet and item features
- Exporting important visuals to `reports/visuals`

## Feature Engineering

Feature engineering is modularized in `src/feature_engineering.py` and applied before model pipeline preprocessing. Main transformations include:

- Standardization of `Item_Fat_Content` labels (e.g., `LF`, `low fat` → `Low Fat`)
- Group-based imputation of missing `Item_Weight` using `Item_Identifier` means
- Creation of `Outlet_Age = current_year - Outlet_Establishment_Year`
- Additional preprocessing from `src/data_preprocessing.py` for missing values and consistency handling

## Machine Learning Models

The training script compares multiple regression models:

- `LinearRegression`
- `DecisionTreeRegressor`
- `RandomForestRegressor`
- `GradientBoostingRegressor`
- `XGBRegressor`

All models are trained through a shared scikit-learn `Pipeline`:

- `ColumnTransformer` for feature-type-specific preprocessing
- `StandardScaler` for numerical columns
- `OneHotEncoder(handle_unknown="ignore")` for categorical columns

## Hyperparameter Tuning

Advanced ensemble models are tuned using `RandomizedSearchCV`:

- Models tuned: `RandomForestRegressor`, `GradientBoostingRegressor`, `XGBRegressor`
- CV folds: `5`
- Iterations: `20` (or full search space when combinations are fewer)
- Selection objective: lowest RMSE (`neg_root_mean_squared_error`)

Model-specific tuning spaces are driven by `config.yaml` under `model_parameters`.

## Model Evaluation

Evaluation is performed on a holdout test split and includes:

- RMSE (Root Mean Squared Error)
- R² score

The best model is selected automatically using lowest RMSE.

## Cross Validation Results

Latest 5-fold cross-validation results for the selected best model:

- RMSE mean: **1081.93**
- RMSE std: **12.35**
- R2 mean: **0.5974**
- R2 std: **0.0120**

## Final Results

Latest training run summary:

- Best model: **XGBRegressor**
- Test RMSE: **1023.96**
- Test R2: **0.6142**

Artifacts generated:

- Trained pipeline: `models/bigmart_model.pkl`
- Metrics report: `reports/training_metrics.json`
- Feature list: `models/feature_names.json`

## Project Structure

```text
bigmart-sales-prediction/
├── config.yaml
├── data/
│   ├── raw/
│   │   └── bigmart_train.csv
│   └── processed/
├── models/
│   ├── bigmart_model.pkl
│   └── feature_names.json
├── notebooks/
│   └── bigmart_analysis.ipynb
├── reports/
│   ├── training_metrics.json
│   ├── evaluation_metrics.json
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

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Train with default configuration

```bash
python src/train_model.py
```

3. Train using explicit config and dataset path

```bash
python src/train_model.py --data_path data/raw/bigmart_train.csv --config config.yaml
```

4. Run model evaluation and visual export

```bash
python src/evaluate_model.py --input data/raw/bigmart_train.csv --model models/bigmart_model.pkl
```

## Future Improvements

- Add experiment tracking (MLflow/W&B) for versioned model comparison
- Add robust outlier handling and target transformation experiments
- Introduce stacked/blended ensembles and model explainability (SHAP)
- Add automated unit/integration tests for pipeline reliability
- Containerize the workflow and add CI/CD for reproducible deployment
