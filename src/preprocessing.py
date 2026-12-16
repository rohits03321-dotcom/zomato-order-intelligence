
"""Preprocessing functions for missing value treatment."""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def impute_missing_values(train_df, test_df):

    train_df = train_df.copy()
    test_df = test_df.copy()

    # Numerical columns
    numerical_cols = [
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    # Categorical columns
    categorical_cols = ["weather"]

    # 1. Numerical imputation using median
    numerical_imputer = SimpleImputer(strategy="median")

    train_df[numerical_cols] = numerical_imputer.fit_transform(
        train_df[numerical_cols]
    )

    test_df[numerical_cols] = numerical_imputer.transform(
        test_df[numerical_cols]
    )

    # 2. Convert pd.NA into np.nan for sklearn compatibility
    for col in categorical_cols:
        train_df[col] = train_df[col].astype(object).replace({pd.NA: np.nan})
        test_df[col] = test_df[col].astype(object).replace({pd.NA: np.nan})

    # 3. Categorical imputation using mode
    categorical_imputer = SimpleImputer(strategy="most_frequent")

    train_df[categorical_cols] = categorical_imputer.fit_transform(
        train_df[categorical_cols]
    )

    test_df[categorical_cols] = categorical_imputer.transform(
        test_df[categorical_cols]
    )

    return train_df, test_df
