"""Shared data loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The target column name in the cleaned CSV.
TARGET = "default_payment_next_month"
CATEGORICAL_COLUMNS = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",]

# columns that are categorical but are stored as numeric in the cleaned CSV
def load_cleaned_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned CSV and return features X and binary target y."""
    data = pd.read_csv(path)
    if TARGET not in data.columns:
        raise ValueError(f"Missing target column '{TARGET}'. Found: {list(data.columns)}")

    data = data.dropna(subset=[TARGET]).copy()
    y = data.pop(TARGET).astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"Target must contain only 0 and 1, found {sorted(y.unique())}")

    # Restore categorical information lost when a DataFrame is saved as CSV.
    for column in CATEGORICAL_COLUMNS:
        if column in data.columns:
            data[column] = data[column].astype(str)

    return data, y

# make a preprocessor that imputes missing values and scales numeric features, and imputes and one-hot encodes categorical features
def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),]),numeric,),
            ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), 
                                      ("encode", OneHotEncoder(handle_unknown="ignore")),]),categorical,),]
        ,remainder="drop",)
