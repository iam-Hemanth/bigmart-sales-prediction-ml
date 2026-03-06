from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

try:
    from .data_preprocessing import load_raw_data, preprocess_data
    from .feature_engineering import engineer_features, split_features_target
except ImportError:
    from data_preprocessing import load_raw_data, preprocess_data
    from feature_engineering import engineer_features, split_features_target


def evaluate(
    raw_data_path: str | Path,
    model_path: str | Path,
    report_path: str | Path,
    visuals_dir: str | Path,
) -> dict[str, float]:
    raw_data = load_raw_data(raw_data_path)
    processed_data = preprocess_data(raw_data)
    engineered_data = engineer_features(processed_data)
    features, target = split_features_target(engineered_data)

    model = joblib.load(model_path)

    _, x_test, _, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    predictions = model.predict(x_test)

    metrics = {
        "rmse": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }

    report_destination = Path(report_path)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.write_text(json.dumps(metrics, indent=2))

    export_visualizations(
        model=model,
        features=x_test,
        y_true=y_test,
        y_pred=predictions,
        visuals_dir=visuals_dir,
        full_dataset=engineered_data,
    )
    return metrics


def export_visualizations(
    model: object,
    features: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series,
    visuals_dir: str | Path,
    full_dataset: pd.DataFrame,
) -> None:
    output_dir = Path(visuals_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(full_dataset["Item_Outlet_Sales"], kde=True, bins=30)
    plt.title("Distribution of Item Outlet Sales")
    plt.xlabel("Item_Outlet_Sales")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "sales_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
    diagonal_min = min(float(y_true.min()), float(y_pred.min()))
    diagonal_max = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([diagonal_min, diagonal_max], [diagonal_min, diagonal_max], color="red", linestyle="--")
    plt.title("Actual vs Predicted Sales")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=200)
    plt.close()

    residuals = y_true - y_pred
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, bins=30)
    plt.title("Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "residual_distribution.png", dpi=200)
    plt.close()

    model_step = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    preprocessor = model.named_steps.get("preprocessor") if hasattr(model, "named_steps") else None

    if hasattr(model_step, "feature_importances_") and preprocessor is not None:
        transformed_feature_names = preprocessor.get_feature_names_out()
        importances = pd.Series(model_step.feature_importances_, index=transformed_feature_names).sort_values(ascending=False)
        plt.figure(figsize=(9, 5))
        sns.barplot(x=importances.head(20).values, y=importances.head(20).index)
        plt.title("Feature Importance")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(output_dir / "feature_importance.png", dpi=200)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained BigMart model and export visuals")
    parser.add_argument(
        "--input",
        default="data/raw/bigmart_train.csv",
        help="Path to raw CSV file",
    )
    parser.add_argument("--model", default="models/bigmart_model.pkl", help="Path to trained model")
    parser.add_argument(
        "--metrics-output",
        default="reports/evaluation_metrics.json",
        help="Path to save evaluation metrics",
    )
    parser.add_argument(
        "--visuals-dir",
        default="reports/visuals",
        help="Directory to save visualization files",
    )
    args = parser.parse_args()

    metrics = evaluate(
        raw_data_path=args.input,
        model_path=args.model,
        report_path=args.metrics_output,
        visuals_dir=args.visuals_dir,
    )
    print("Evaluation complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
