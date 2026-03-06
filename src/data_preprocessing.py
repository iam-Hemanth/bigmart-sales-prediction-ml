from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_raw_data(raw_data_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(raw_data_path)


def preprocess_data(data: pd.DataFrame, current_year: int | None = None) -> pd.DataFrame:
    processed = data.copy()
    processed = processed.drop_duplicates().reset_index(drop=True)

    if {"Outlet_Size", "Outlet_Type"}.issubset(processed.columns):
        outlet_mode = (
            processed.groupby("Outlet_Type")["Outlet_Size"]
            .agg(lambda values: values.mode().iat[0] if not values.mode().empty else np.nan)
            .to_dict()
        )
        missing_size = processed["Outlet_Size"].isna()
        processed.loc[missing_size, "Outlet_Size"] = processed.loc[missing_size, "Outlet_Type"].map(outlet_mode)

    if "Item_Visibility" in processed.columns:
        processed["Item_Visibility_interpolate"] = (
            processed["Item_Visibility"].replace(0, np.nan).interpolate(method="linear")
        )
        processed["Item_Visibility_interpolate"] = processed["Item_Visibility_interpolate"].fillna(
            processed["Item_Visibility_interpolate"].median()
        )
        processed = processed.drop(columns=["Item_Visibility"])

    return processed


def save_processed_data(data: pd.DataFrame, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    return destination


def build_processed_dataset(raw_data_path: str | Path, output_path: str | Path) -> Path:
    raw_data = load_raw_data(raw_data_path)
    processed_data = preprocess_data(raw_data)
    return save_processed_data(processed_data, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess BigMart raw data")
    parser.add_argument("--input", required=True, help="Path to raw CSV file")
    parser.add_argument("--output", required=True, help="Path to processed CSV file")
    args = parser.parse_args()

    output_file = build_processed_dataset(args.input, args.output)
    print(f"Processed dataset saved to: {output_file}")


if __name__ == "__main__":
    main()
