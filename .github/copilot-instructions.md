# Copilot Instructions for BigMart Sales Prediction

## Project Purpose
- This repo trains and evaluates a retail sales regressor for `Item_Outlet_Sales` using scikit-learn + XGBoost.
- Primary artifacts are saved to `models/` and `reports/`; do not hardcode alternate output locations unless requested.

## Architecture & Data Flow
- End-to-end training flow in `src/train_model.py`:
  1) load raw CSV (`load_raw_data`)  
  2) preprocess (`preprocess_data` in `src/data_preprocessing.py`)  
  3) feature engineering (`engineer_features` in `src/feature_engineering.py`)  
  4) split/train/tune/evaluate models  
  5) persist model + metrics + feature names.
- Evaluation flow in `src/evaluate_model.py` must mirror preprocessing + feature engineering before `model.predict`.
- `config.yaml` controls dataset path, split/random state, and model parameter/search spaces.

## Critical Conventions (Project-Specific)
- `preprocess_data` replaces `Item_Visibility` with `Item_Visibility_interpolate`; downstream code should use the transformed schema.
- `engineer_features` standardizes `Item_Fat_Content`, imputes `Item_Weight` by `Item_Identifier` mean, and creates `Outlet_Age` from `Outlet_Establishment_Year`.
- Training expects target column `Item_Outlet_Sales`; preserve this name in data workflows.
- Hyperparameter search spaces are normalized to `model__*` keys in `get_param_distributions`; keep this prefix behavior when extending tuning.
- Ensemble models (`RandomForestRegressor`, `GradientBoostingRegressor`, `XGBRegressor`) are tuned via `RandomizedSearchCV`; linear/tree baselines are fit directly.
- Scripts support both package and direct execution via fallback imports (`try: from .module ... except ImportError: ...`); keep this pattern.

## Important Files
- `src/train_model.py`: model candidates, preprocessing pipeline, tuning, artifact persistence.
- `src/data_preprocessing.py`: duplicate removal, outlet size imputation, visibility interpolation.
- `src/feature_engineering.py`: business-feature transforms and target split helper.
- `src/evaluate_model.py`: holdout evaluation + visual exports to `reports/visuals/`.
- `config.yaml`: model defaults + tuning search spaces.
- `app.py`: Streamlit UI for prediction using `models/bigmart_model.pkl`.

## Developer Workflows
- Install deps: `pip install -r requirements.txt`
- Train (default): `python src/train_model.py`
- Train (explicit paths): `python src/train_model.py --data_path data/raw/bigmart_train.csv --config config.yaml`
- Evaluate + export visuals: `python src/evaluate_model.py --input data/raw/bigmart_train.csv --model models/bigmart_model.pkl`
- Run app: `streamlit run app.py`

## Guidance for AI Agents
- Before editing inference surfaces (API/Streamlit), confirm input columns align with training-time transformed features.
- Prefer extending existing helpers (`preprocess_data`, `engineer_features`, `split_features_target`) over duplicating feature logic.
- When changing model/tuning behavior, update both `config.yaml` and corresponding code paths in `src/train_model.py`.
- Keep outputs reproducible: respect configured `random_state`, `test_size`, and artifact paths.
