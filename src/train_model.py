from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

try:
    from .data_preprocessing import load_raw_data, preprocess_data
    from .feature_engineering import encode_categorical_features, save_encoders, select_model_features, split_features_target
except ImportError:
    from data_preprocessing import load_raw_data, preprocess_data
    from feature_engineering import encode_categorical_features, save_encoders, select_model_features, split_features_target


def get_model_candidates() -> dict[str, object]:
    return {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }


def evaluate_models(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[object, str, dict[str, dict[str, float]]]:
    model_candidates = get_model_candidates()
    model_metrics: dict[str, dict[str, float]] = {}

    for model_name, model in model_candidates.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        rmse = float(root_mean_squared_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))
        model_metrics[model_name] = {"rmse": rmse, "r2": r2}

    best_model_name = min(model_metrics.keys(), key=lambda name: (model_metrics[name]["rmse"], -model_metrics[name]["r2"]))
    best_model = model_candidates[best_model_name]
    return best_model, best_model_name, model_metrics


def save_training_artifacts(
    model: object,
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
    encoders_path: str | Path,
    feature_names_path: str | Path,
) -> dict[str, object]:
    raw_data = load_raw_data(raw_data_path)
    processed_data = preprocess_data(raw_data)

    if "Item_Outlet_Sales" not in processed_data.columns:
        raise ValueError("Target column 'Item_Outlet_Sales' not found in dataset.")

    encoded_data, encoders = encode_categorical_features(processed_data)
    features, target = split_features_target(encoded_data)
    selected_features = select_model_features(features)

    x_train, x_test, y_train, y_test = train_test_split(
        selected_features,
        target,
        test_size=0.2,
        random_state=42,
    )

    model, best_model_name, all_model_metrics = evaluate_models(x_train, x_test, y_train, y_test)

    metrics: dict[str, object] = {
        "best_model_name": best_model_name,
        "best_model_metrics": all_model_metrics[best_model_name],
        "all_model_metrics": all_model_metrics,
        "split": {"test_size": 0.2, "random_state": 42},
    }
    feature_names = list(selected_features.columns)

    save_training_artifacts(model, model_path, metrics, metrics_path, feature_names, feature_names_path)
    save_encoders(encoders, encoders_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BigMart sales prediction model")
    parser.add_argument(
        "--data-path",
        default="data/raw/bigmart_train.csv",
        help="Path to raw training CSV file",
    )
    parser.add_argument("--model-output", default="models/bigmart_model.pkl", help="Path to save trained model")
    parser.add_argument(
        "--metrics-output",
        default="reports/training_metrics.json",
        help="Path to save training metrics JSON",
    )
    parser.add_argument("--encoders-output", default="models/encoders.joblib", help="Path to save encoders")
    parser.add_argument(
        "--features-output",
        default="models/feature_names.json",
        help="Path to save selected feature names",
    )
    args = parser.parse_args()

    metrics = train_pipeline(
        raw_data_path=args.data_path,
        model_path=args.model_output,
        metrics_path=args.metrics_output,
        encoders_path=args.encoders_output,
        feature_names_path=args.features_output,
    )
    print("Training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
