from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = "data/raw/bigmart_train.csv"
DEFAULT_CONFIG_PATH = "config.yaml"
DEFAULT_MODEL_OUTPUT = "models/bigmart_model.pkl"
DEFAULT_METRICS_OUTPUT = "reports/training_metrics.json"
DEFAULT_FEATURES_OUTPUT = "models/feature_names.json"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42

try:
    from .data_preprocessing import load_raw_data, preprocess_data
    from .feature_engineering import engineer_features, split_features_target
except ImportError:
    from data_preprocessing import load_raw_data, preprocess_data
    from feature_engineering import engineer_features, split_features_target


def _merge_model_params(defaults: dict[str, object], model_parameters: dict[str, object], model_name: str) -> dict[str, object]:
    model_config = model_parameters.get(model_name, {})
    if not isinstance(model_config, dict):
        return defaults

    custom_params = model_config.get("base_params", {})
    if not isinstance(custom_params, dict):
        return defaults

    merged = defaults.copy()
    merged.update(custom_params)
    return merged


def get_model_candidates(model_parameters: dict[str, object], random_state: int) -> dict[str, object]:
    linear_params = _merge_model_params({}, model_parameters, "LinearRegression")
    tree_params = _merge_model_params({"random_state": random_state}, model_parameters, "DecisionTreeRegressor")
    forest_params = _merge_model_params(
        {"n_estimators": 200, "random_state": random_state}, model_parameters, "RandomForestRegressor"
    )
    gbr_params = _merge_model_params({"random_state": random_state}, model_parameters, "GradientBoostingRegressor")
    xgb_params = _merge_model_params(
        {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "objective": "reg:squarederror",
        },
        model_parameters,
        "XGBRegressor",
    )

    return {
        "LinearRegression": LinearRegression(**linear_params),
        "DecisionTreeRegressor": DecisionTreeRegressor(**tree_params),
        "RandomForestRegressor": RandomForestRegressor(**forest_params),
        "GradientBoostingRegressor": GradientBoostingRegressor(**gbr_params),
        "XGBRegressor": XGBRegressor(**xgb_params),
    }


def get_param_distributions(model_name: str, model_parameters: dict[str, object]) -> dict[str, list[object]]:
    model_config = model_parameters.get(model_name, {}) if isinstance(model_parameters, dict) else {}
    custom_search_space = model_config.get("search_space", {}) if isinstance(model_config, dict) else {}

    if isinstance(custom_search_space, dict) and custom_search_space:
        normalized: dict[str, list[object]] = {}
        for key, value in custom_search_space.items():
            normalized_key = key if key.startswith("model__") else f"model__{key}"
            normalized[normalized_key] = value
        return normalized

    default_spaces = {
        "RandomForestRegressor": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        },
        "GradientBoostingRegressor": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
        "XGBRegressor": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
    }
    return default_spaces.get(model_name, {})


def tune_ensemble_pipeline(
    model_name: str,
    pipeline: Pipeline,
    x_train,
    y_train,
    model_parameters: dict[str, object],
    random_state: int,
) -> Pipeline:
    """Tune ensemble pipelines using RandomizedSearchCV and return the best fitted estimator."""
    param_distributions = get_param_distributions(model_name, model_parameters)
    if not param_distributions:
        pipeline.fit(x_train, y_train)
        return pipeline

    logger.info("Starting hyperparameter tuning for %s", model_name)

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=random_state,
        refit=True,
    )
    random_search.fit(x_train, y_train)
    logger.info("Completed tuning for %s. Best params: %s", model_name, random_search.best_params_)
    return random_search.best_estimator_


def get_feature_groups(features) -> tuple[list[str], list[str]]:
    numerical_features = list(features.select_dtypes(include=["number", "bool"]).columns)
    categorical_features = list(features.select_dtypes(exclude=["number", "bool"]).columns)
    return numerical_features, categorical_features


def build_preprocessor(numerical_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )


def build_model_pipeline(
    model: object,
    numerical_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def evaluate_models(
    x_train,
    x_test,
    y_train,
    y_test,
    numerical_features: list[str],
    categorical_features: list[str],
    model_parameters: dict[str, object],
    random_state: int,
) -> tuple[Pipeline, str, dict[str, dict[str, float]]]:
    model_candidates = get_model_candidates(model_parameters=model_parameters, random_state=random_state)
    model_metrics: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    tuned_models = {"RandomForestRegressor", "GradientBoostingRegressor", "XGBRegressor"}
    logger.info("Starting model training and evaluation")

    for model_name, model in model_candidates.items():
        logger.info("Training model: %s", model_name)
        pipeline = build_model_pipeline(
            model=model,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
        )

        if model_name in tuned_models:
            pipeline = tune_ensemble_pipeline(
                model_name,
                pipeline,
                x_train,
                y_train,
                model_parameters=model_parameters,
                random_state=random_state,
            )
        else:
            pipeline.fit(x_train, y_train)

        predictions = pipeline.predict(x_test)
        rmse = float(root_mean_squared_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))
        model_metrics[model_name] = {"rmse": rmse, "r2": r2}
        fitted_pipelines[model_name] = pipeline
        logger.info("Evaluation complete for %s | RMSE: %.4f | R2: %.4f", model_name, rmse, r2)

    best_model_name = min(model_metrics.keys(), key=lambda name: (model_metrics[name]["rmse"], -model_metrics[name]["r2"]))
    best_pipeline = fitted_pipelines[best_model_name]
    logger.info("Best model selected: %s", best_model_name)
    return best_pipeline, best_model_name, model_metrics


def compute_cross_validation_results(model: Pipeline, features, target, cv: int = 5) -> dict[str, float]:
    """Compute cross-validation RMSE and R2 summary statistics for a selected model."""
    logger.info("Running %d-fold cross-validation for best model", cv)
    rmse_scores = -cross_val_score(
        model,
        features,
        target,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    r2_scores = cross_val_score(
        model,
        features,
        target,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )

    return {
        "cv": cv,
        "rmse_mean": float(rmse_scores.mean()),
        "rmse_std": float(rmse_scores.std()),
        "r2_mean": float(r2_scores.mean()),
        "r2_std": float(r2_scores.std()),
    }


def save_training_artifacts(
    model: Pipeline,
    model_path: str | Path,
    metrics: dict[str, object],
    metrics_path: str | Path,
    feature_names: list[str],
    feature_names_path: str | Path,
) -> None:
    model_destination = Path(model_path)
    model_destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_destination)

    metrics_destination = Path(metrics_path)
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(json.dumps(metrics, indent=2))

    features_destination = Path(feature_names_path)
    features_destination.parent.mkdir(parents=True, exist_ok=True)
    features_destination.write_text(json.dumps(feature_names, indent=2))


def train_pipeline(
    raw_data_path: str | Path,
    model_path: str | Path,
    metrics_path: str | Path,
    feature_names_path: str | Path,
    test_size: float,
    random_state: int,
    model_parameters: dict[str, object],
) -> dict[str, object]:
    logger.info("Loading raw data from: %s", raw_data_path)
    raw_data = load_raw_data(raw_data_path)

    logger.info("Applying preprocessing")
    processed_data = preprocess_data(raw_data)

    logger.info("Applying feature engineering")
    engineered_data = engineer_features(processed_data)

    if "Item_Outlet_Sales" not in engineered_data.columns:
        raise ValueError("Target column 'Item_Outlet_Sales' not found in dataset.")

    features, target = split_features_target(engineered_data)
    numerical_features, categorical_features = get_feature_groups(features)
    logger.info("Prepared feature matrix with %d rows and %d columns", features.shape[0], features.shape[1])

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info("Data split complete | Train rows: %d | Test rows: %d", x_train.shape[0], x_test.shape[0])

    model, best_model_name, all_model_metrics = evaluate_models(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        model_parameters=model_parameters,
        random_state=random_state,
    )

    metrics: dict[str, object] = {
        "best_model_name": best_model_name,
        "best_model_metrics": all_model_metrics[best_model_name],
        "all_model_metrics": all_model_metrics,
        "split": {"test_size": test_size, "random_state": random_state},
    }

    metrics["cross_validation"] = compute_cross_validation_results(
        model=model,
        features=features,
        target=target,
        cv=5,
    )

    feature_names = list(features.columns)

    logger.info("Saving training artifacts")
    save_training_artifacts(model, model_path, metrics, metrics_path, feature_names, feature_names_path)
    logger.info("Artifacts saved | model=%s metrics=%s", model_path, metrics_path)
    return metrics


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(config_path: str | Path) -> dict[str, object]:
    """Load training configuration from a YAML file if it exists."""
    path = Path(config_path)
    if not path.exists():
        logger.info("Config file not found at %s. Using defaults/CLI arguments.", path)
        return {}

    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a YAML mapping (key-value pairs).")

    logger.info("Loaded config from %s", path)
    return config


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Train BigMart sales prediction model")
    parser.add_argument(
        "--data_path",
        "--data-path",
        dest="data_path",
        default=None,
        help="Path to raw training CSV file",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config file",
    )
    parser.add_argument("--model_output", "--model-output", dest="model_output", default=None, help="Path to save trained model")
    parser.add_argument(
        "--metrics_output",
        "--metrics-output",
        dest="metrics_output",
        default=None,
        help="Path to save training metrics JSON",
    )
    parser.add_argument(
        "--features_output",
        "--features-output",
        dest="features_output",
        default=None,
        help="Path to save selected feature names",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    data_path = args.data_path or config.get("dataset_path") or config.get("data_path") or DEFAULT_DATA_PATH
    model_output = args.model_output or config.get("model_output") or DEFAULT_MODEL_OUTPUT
    metrics_output = args.metrics_output or config.get("metrics_output") or DEFAULT_METRICS_OUTPUT
    features_output = args.features_output or config.get("features_output") or DEFAULT_FEATURES_OUTPUT
    test_size = float(config.get("test_size", DEFAULT_TEST_SIZE))
    random_state = int(config.get("random_state", DEFAULT_RANDOM_STATE))
    model_parameters = config.get("model_parameters", {})

    if not isinstance(model_parameters, dict):
        raise ValueError("'model_parameters' in config must be a mapping/dictionary.")

    logger.info("Using data_path: %s", data_path)
    logger.info("Using model_output: %s", model_output)
    logger.info("Using metrics_output: %s", metrics_output)
    logger.info("Using features_output: %s", features_output)
    logger.info("Using test_size: %s", test_size)
    logger.info("Using random_state: %s", random_state)

    metrics = train_pipeline(
        raw_data_path=data_path,
        model_path=model_output,
        metrics_path=metrics_output,
        feature_names_path=features_output,
        test_size=test_size,
        random_state=random_state,
        model_parameters=model_parameters,
    )
    logger.info("Training complete.")
    cv_results = metrics["cross_validation"]
    logger.info("Cross-validation results (%d-fold):", cv_results["cv"])
    logger.info("RMSE mean: %.4f", cv_results["rmse_mean"])
    logger.info("RMSE std: %.4f", cv_results["rmse_std"])
    logger.info("R2 mean: %.4f", cv_results["r2_mean"])
    logger.info("R2 std: %.4f", cv_results["r2_std"])
    logger.info("Final training summary:\n%s", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
