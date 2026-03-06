from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


LOW_IMPORTANCE_COLUMNS = [
    "Item_Visibility_interpolate",
    "Item_Weight_interpolate",
    "Item_Type",
    "Outlet_Location_Type",
    "Item_Identifier",
    "Item_Fat_Content",
]


def encode_categorical_features(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, OrdinalEncoder]]:
    encoded = data.copy()
    categorical_columns = encoded.select_dtypes(include=["object"]).columns
    encoders: dict[str, OrdinalEncoder] = {}

    for column in categorical_columns:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        encoded[column] = encoder.fit_transform(encoded[[column]])
        encoders[column] = encoder

    return encoded, encoders


def split_features_target(data: pd.DataFrame, target_column: str = "Item_Outlet_Sales") -> tuple[pd.DataFrame, pd.Series]:
    features = data.drop(columns=[target_column])
    target = data[target_column]
    return features, target


def select_model_features(features: pd.DataFrame, drop_low_importance: bool = True) -> pd.DataFrame:
    if not drop_low_importance:
        return features

    columns_to_drop = [column for column in LOW_IMPORTANCE_COLUMNS if column in features.columns]
    return features.drop(columns=columns_to_drop)


def save_encoders(encoders: dict[str, OrdinalEncoder], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, destination)
    return destination
