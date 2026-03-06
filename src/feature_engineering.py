from __future__ import annotations

from datetime import datetime

import pandas as pd

def standardize_item_fat_content(data: pd.DataFrame) -> pd.DataFrame:
    """Standardize Item_Fat_Content labels to canonical values.

    Rules:
    - "LF" and "low fat" -> "Low Fat"
    - "reg" -> "Regular"
    """
    transformed = data.copy()
    if "Item_Fat_Content" not in transformed.columns:
        return transformed

    transformed["Item_Fat_Content"] = transformed["Item_Fat_Content"].replace(
        {
            "LF": "Low Fat",
            "low fat": "Low Fat",
            "reg": "Regular",
        }
    )
    return transformed


def add_outlet_age_feature(data: pd.DataFrame, current_year: int | None = None) -> pd.DataFrame:
    """Create Outlet_Age from Outlet_Establishment_Year and drop the original year column."""
    transformed = data.copy()
    if "Outlet_Establishment_Year" not in transformed.columns:
        return transformed

    year_value = current_year if current_year is not None else datetime.today().year
    transformed["Outlet_Age"] = year_value - transformed["Outlet_Establishment_Year"]
    transformed = transformed.drop(columns=["Outlet_Establishment_Year"])
    return transformed


def fill_item_weight_by_identifier_mean(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Item_Weight values with the mean Item_Weight within each Item_Identifier group.

    If an Item_Identifier group has all missing weights, the global Item_Weight mean is used.
    """
    transformed = data.copy()
    if "Item_Weight" not in transformed.columns:
        return transformed

    if "Item_Identifier" in transformed.columns:
        grouped_mean = transformed.groupby("Item_Identifier")["Item_Weight"].transform("mean")
        transformed["Item_Weight"] = transformed["Item_Weight"].fillna(grouped_mean)

    global_mean = transformed["Item_Weight"].mean()
    transformed["Item_Weight"] = transformed["Item_Weight"].fillna(global_mean)
    return transformed


def engineer_features(data: pd.DataFrame, current_year: int | None = None) -> pd.DataFrame:
    """Apply all feature engineering transformations before pipeline preprocessing.

    This keeps business-specific feature logic modular and separate from sklearn pipeline transformers.
    """
    transformed = data.copy()
    transformed = standardize_item_fat_content(transformed)
    transformed = fill_item_weight_by_identifier_mean(transformed)
    transformed = add_outlet_age_feature(transformed, current_year=current_year)
    return transformed


def split_features_target(data: pd.DataFrame, target_column: str = "Item_Outlet_Sales") -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataset into model features and target column."""
    features = data.drop(columns=[target_column])
    target = data[target_column]
    return features, target
