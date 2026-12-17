
"""Preprocessing pipelines for Part B predictive models."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def create_preprocessor(numeric_features, categorical_features, linear_model=False):
    """
    Create a preprocessing pipeline.

    Numeric:
        Median imputation + StandardScaler

    Categorical:
        Most-frequent imputation + OneHotEncoder

    Parameters
    ----------
    numeric_features : list
        Numeric feature column names.

    categorical_features : list
        Categorical feature column names.

    linear_model : bool
        True  -> OneHotEncoder(drop="first")
        False -> Full one-hot encoding for tree models.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if linear_model else None,
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    return preprocessor
