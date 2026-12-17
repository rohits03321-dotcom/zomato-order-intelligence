
"""Part B - Stage 1: ETA Regression Model
Tasks 1 to 6
"""

# ============================================================
# 1. IMPORTS AND PROJECT SETUP
# ============================================================

import sys
import hashlib

import joblib
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from sklearn.inspection import permutation_importance

from scipy.stats import randint, uniform

from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features
from src.partB_preprocessing import create_preprocessor


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 55)
print("PART B - STAGE 1: ETA REGRESSION")
print("=" * 55)

train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

TARGET = "delivery_time_min"

print("\nTRAIN SHAPE:", train.shape)
print("TEST SHAPE:", test.shape)
print("TARGET:", TARGET)

# Restaurant frequency counts are calculated only
# from the training set.
freq_counts = train["restaurant_id"].value_counts().to_dict()

print("UNIQUE RESTAURANTS:", len(freq_counts))


# ============================================================
# TASK 1 - PROBLEM FRAMING AND BASELINE
# ============================================================

print("\n" + "=" * 55)
print("TASK 1 - BASELINE MODEL")
print("=" * 55)

# Baseline predicts the training-set mean for every order.
training_mean = train[TARGET].mean()

baseline_predictions = np.full(
    len(test),
    training_mean
)

baseline_test_rmse = np.sqrt(
    mean_squared_error(
        test[TARGET],
        baseline_predictions
    )
)

improvement_target = baseline_test_rmse * 0.70

print("Problem type: Regression")
print("Training target mean:", round(training_mean, 4))
print(
    "Baseline test RMSE:",
    round(baseline_test_rmse, 4),
    "minutes"
)
print(
    "30% improvement target:",
    round(improvement_target, 4),
    "minutes"
)


# ============================================================
# TASK 2 - FEATURE CONFIGURATION
# ============================================================

print("\n" + "=" * 55)
print("TASK 2 - FEATURE ENGINEERING")
print("=" * 55)

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

print("\nNUMERIC FEATURES:", len(NUMERIC_FEATURES))
print("CATEGORICAL FEATURES:", len(CATEGORICAL_FEATURES))

print("\nFEATURES:")
print(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


# ============================================================
# TASK 2 - DEFINE ETA VALIDATION SPLIT ONCE
# ============================================================

X_train, X_val = train_test_split(
    train,
    test_size=0.20,
    random_state=42
)

y_train = X_train[TARGET].copy()
y_val = X_val[TARGET].copy()

X_train = X_train.drop(columns=[TARGET])
X_val = X_val.drop(columns=[TARGET])

print("\nVALIDATION SPLIT")
print("Training portion:", X_train.shape)
print("Validation portion:", X_val.shape)


# ============================================================
# TASK 2 - FEATURE TRANSFORMER AND PREPROCESSOR
# ============================================================

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

preprocessor = create_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    linear_model=True
)

print("\nFEATURE TRANSFORMER:")
print(feature_transformer)

print("\nPREPROCESSOR:")
print(preprocessor)


# ============================================================
# TASK 2 - CREATE COMPLETE ETA PIPELINE
# ============================================================

def make_eta_pipeline(model, linear_model=True):

    feature_step = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )

    preprocessing_step = create_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        linear_model=linear_model
    )

    return Pipeline([
        ("features", feature_step),
        ("preprocessor", preprocessing_step),
        ("model", model)
    ])


# ============================================================
# TASK 2 - LINEAR DESIGN MATRIX RANK CHECK
# ============================================================

print("\n" + "=" * 55)
print("TASK 2 - LINEAR DESIGN MATRIX RANK")
print("=" * 55)

rank_check_pipeline = make_eta_pipeline(
    LinearRegression(),
    linear_model=True
)

rank_check_pipeline.fit(X_train, y_train)

X_rank = (
    rank_check_pipeline
    .named_steps["preprocessor"]
    .transform(
        rank_check_pipeline
        .named_steps["features"]
        .transform(X_train)
    )
)

if hasattr(X_rank, "toarray"):
    X_rank = X_rank.toarray()

X_with_intercept = np.column_stack([
    np.ones(len(X_rank)),
    X_rank
])

matrix_rank = np.linalg.matrix_rank(X_with_intercept)

expected_rank = X_rank.shape[1] + 1

print("Transformed matrix shape:", X_rank.shape)
print("Matrix with intercept shape:", X_with_intercept.shape)
print("Actual matrix rank:", matrix_rank)
print("Expected full rank:", expected_rank)
print("Full column rank:", matrix_rank == expected_rank)

assert matrix_rank == expected_rank, (
    "Linear design matrix is not full column rank."
)


# ============================================================
# CROSS-VALIDATION SETUP
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# TASK 3A - LINEAR REGRESSION
# ============================================================

print("\n" + "=" * 55)
print("TASK 3A - LINEAR REGRESSION")
print("=" * 55)

linear_pipeline = make_eta_pipeline(
    LinearRegression(),
    linear_model=True
)

linear_scores = cross_validate(
    linear_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=1
)

linear_rmse = -linear_scores["test_score"]

print("Fold RMSE:", np.round(linear_rmse, 4))
print("Mean CV RMSE:", round(linear_rmse.mean(), 4))
print("Std CV RMSE:", round(linear_rmse.std(), 4))


# ============================================================
# TASK 3B - KNN REGRESSION
# ============================================================

print("\n" + "=" * 55)
print("TASK 3B - KNN REGRESSION")
print("=" * 55)

knn_results = []

for k in range(3, 32, 2):

    print(f"\nEvaluating KNN with k={k}...")

    knn_pipeline = make_eta_pipeline(
        KNeighborsRegressor(n_neighbors=k),
        linear_model=False
    )

    scores = cross_validate(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    fold_rmse = -scores["test_score"]

    knn_results.append({
        "k": k,
        "mean_cv_rmse": fold_rmse.mean(),
        "std_cv_rmse": fold_rmse.std()
    })


knn_results_df = pd.DataFrame(knn_results)

print("\nKNN REGRESSION RESULTS")
print(knn_results_df.round(4).to_string(index=False))

best_knn_row = knn_results_df.loc[
    knn_results_df["mean_cv_rmse"].idxmin()
]

print("\nBEST KNN CONFIGURATION")
print("Best k:", int(best_knn_row["k"]))
print(
    "Best Mean CV RMSE:",
    round(best_knn_row["mean_cv_rmse"], 4)
)


# ============================================================
# TASK 3C - TOP 3 LINEAR REGRESSION COEFFICIENTS
# ============================================================

print("\n" + "=" * 55)
print("TASK 3C - TOP 3 LINEAR COEFFICIENTS")
print("=" * 55)

linear_pipeline.fit(X_train, y_train)

feature_names = (
    linear_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = linear_pipeline.named_steps["model"].coef_

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

top_3_coefficients = coefficient_df.sort_values(
    by="absolute_coefficient",
    ascending=False
).head(3)

print(
    top_3_coefficients[
        ["feature", "coefficient"]
    ].to_string(index=False)
)

print("\nTASK 3 COMPLETED")


# ============================================================
# TASK 4 - RIDGE, LASSO AND ELASTICNET
# ============================================================

print("\n" + "=" * 55)
print("TASK 4 - REGULARIZATION MODELS")
print("=" * 55)

alpha_values = np.logspace(-4, 4, 9)

print("\nALPHA VALUES:")
print(alpha_values)

regularization_models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=20000),
    "ElasticNet": ElasticNet(
        l1_ratio=0.5,
        max_iter=20000
    )
}

regularization_results = []
best_regularization_models = {}

for model_name, estimator in regularization_models.items():

    print(f"\nEvaluating {model_name}...")

    pipeline = make_eta_pipeline(
        estimator,
        linear_model=True
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__alpha": alpha_values
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        return_train_score=False
    )

    search.fit(X_train, y_train)

    best_regularization_models[model_name] = search.best_estimator_

    regularization_results.append({
        "model": model_name,
        "best_alpha": search.best_params_["model__alpha"],
        "mean_cv_rmse": -search.best_score_,
        "std_cv_rmse": search.cv_results_["std_test_score"][
            search.best_index_
        ]
    })

    print("Best alpha:", search.best_params_["model__alpha"])
    print("Best mean CV RMSE:", round(-search.best_score_, 4))


regularization_results_df = pd.DataFrame(
    regularization_results
)

print("\nREGULARIZATION COMPARISON")
print(regularization_results_df.round(6).to_string(index=False))


# ============================================================
# TASK 4 - LASSO ZERO COEFFICIENTS
# ============================================================

best_lasso = best_regularization_models["Lasso"]

lasso_feature_names = (
    best_lasso.named_steps["preprocessor"]
    .get_feature_names_out()
)

lasso_coefficients = (
    best_lasso.named_steps["model"].coef_
)

zero_coefficient_features = [
    name
    for name, coefficient in zip(
        lasso_feature_names,
        lasso_coefficients
    )
    if coefficient == 0
]

print("\nLASSO ZERO COEFFICIENTS")
print("Number of zero coefficients:", len(zero_coefficient_features))
print("Total coefficients:", len(lasso_coefficients))
print("Zero coefficient features:")
print(zero_coefficient_features)

print("\nTASK 4 COMPLETED")


# ============================================================
# TASK 5A - RANDOM FOREST WITH OOB SCORE
# ============================================================

print("\n" + "=" * 55)
print("TASK 5A - RANDOM FOREST")
print("=" * 55)

rf_pipeline = make_eta_pipeline(
    RandomForestRegressor(
        n_estimators=200,
        max_features=0.8,
        min_samples_leaf=2,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=1
    ),
    linear_model=False
)

rf_pipeline.fit(X_train, y_train)

rf_model = rf_pipeline.named_steps["model"]

rf_oob_r2 = rf_model.oob_score_

rf_val_pred = rf_pipeline.predict(X_val)

rf_val_r2 = r2_score(y_val, rf_val_pred)

rf_val_rmse = np.sqrt(
    mean_squared_error(y_val, rf_val_pred)
)

print("\nRANDOM FOREST RESULTS")
print("OOB R2:", round(rf_oob_r2, 4))
print("Validation R2:", round(rf_val_r2, 4))
print("Validation RMSE:", round(rf_val_rmse, 4), "minutes")


# ============================================================
# TASK 5B - XGBOOST WITH EARLY STOPPING
# ============================================================

print("\n" + "=" * 55)
print("TASK 5B - XGBOOST")
print("=" * 55)

xgb_feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

X_train_features = xgb_feature_transformer.fit_transform(X_train)
X_val_features = xgb_feature_transformer.transform(X_val)

xgb_preprocessor = create_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    linear_model=False
)

X_train_processed = xgb_preprocessor.fit_transform(
    X_train_features
)

X_val_processed = xgb_preprocessor.transform(
    X_val_features
)

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=1
)

xgb_model.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_val_pred = xgb_model.predict(X_val_processed)

xgb_val_r2 = r2_score(y_val, xgb_val_pred)

xgb_val_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_val_pred)
)

print("\nXGBOOST RESULTS")
print("Best iteration:", xgb_model.best_iteration)
print("Best validation RMSE:", round(float(xgb_model.best_score), 4))
print("Validation R2:", round(xgb_val_r2, 4))
print("Validation RMSE:", round(xgb_val_rmse, 4), "minutes")


# ============================================================
# TASK 5C - RANDOM FOREST IMPURITY IMPORTANCE
# ============================================================

print("\n" + "=" * 55)
print("TASK 5C - RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 55)

rf_feature_names = (
    rf_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

impurity_df = pd.DataFrame({
    "feature": rf_feature_names,
    "impurity_importance": rf_model.feature_importances_
})

impurity_df = impurity_df.sort_values(
    "impurity_importance",
    ascending=False
)

print("\nTOP 5 IMPURITY-BASED IMPORTANCE")
print(
    impurity_df.head(5)
    .round(6)
    .to_string(index=False)
)


# ============================================================
# TASK 5D - RANDOM FOREST PERMUTATION IMPORTANCE
# ============================================================

X_val_features_rf = (
    rf_pipeline
    .named_steps["features"]
    .transform(X_val)
)

X_val_processed_rf = (
    rf_pipeline
    .named_steps["preprocessor"]
    .transform(X_val_features_rf)
)

if hasattr(X_val_processed_rf, "toarray"):
    X_val_processed_rf = X_val_processed_rf.toarray()

rf_permutation = permutation_importance(
    rf_model,
    X_val_processed_rf,
    y_val,
    n_repeats=10,
    random_state=42,
    scoring="neg_root_mean_squared_error",
    n_jobs=1
)

permutation_df = pd.DataFrame({
    "feature": rf_feature_names,
    "permutation_importance_mean": rf_permutation.importances_mean,
    "permutation_importance_std": rf_permutation.importances_std
})

permutation_df = permutation_df.sort_values(
    "permutation_importance_mean",
    ascending=False
)

print("\nTOP 5 PERMUTATION IMPORTANCE")
print(
    permutation_df.head(5)
    .round(6)
    .to_string(index=False)
)


# ============================================================
# TASK 5 SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("TASK 5 SUMMARY")
print("=" * 55)

print("\nRANDOM FOREST")
print("OOB R2:", round(rf_oob_r2, 4))
print("Validation R2:", round(rf_val_r2, 4))
print("Validation RMSE:", round(rf_val_rmse, 4))

print("\nXGBOOST")
print("Best iteration:", xgb_model.best_iteration)
print("Validation R2:", round(xgb_val_r2, 4))
print("Validation RMSE:", round(xgb_val_rmse, 4))

print("\nTASK 5 COMPLETED")


# ============================================================
# TASK 6A - SEARCH CONFIGURATION
# ============================================================

print("\n" + "=" * 55)
print("TASK 6A - MODEL SEARCH CONFIGURATION")
print("=" * 55)

# Grid Search: Ridge Regression
ridge_pipeline = make_eta_pipeline(
    Ridge(),
    linear_model=True
)

ridge_param_grid = {
    "model__alpha": [
        0.001, 0.01, 0.1, 1, 10, 100
    ]
}

# Randomized Search: Lightweight Random Forest
rf_search_pipeline = make_eta_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=1,
        bootstrap=True
    ),
    linear_model=False
)

# 20 randomized configurations will be evaluated.
# Smaller forests reduce computation on a low-RAM laptop.
rf_param_distributions = {
    "model__n_estimators": randint(10, 21),
    "model__max_depth": [8, 12, 16],
    "model__min_samples_split": randint(2, 11),
    "model__min_samples_leaf": randint(2, 6),
    "model__max_features": uniform(0.5, 0.5)
}

print("Grid Search model: Ridge Regression")
print("Grid Search configurations:", len(ridge_param_grid["model__alpha"]))

print("\nRandomized Search model: Random Forest")
print("Randomized Search configurations: 20")
print("Random Forest trees per configuration: 10 to 20")
print("Cross-validation folds:", cv.get_n_splits())


# ============================================================
# TASK 6B - GRID SEARCH AND RANDOMIZED SEARCH
# ============================================================

print("\n" + "=" * 55)
print("TASK 6B - MODEL SEARCH")
print("=" * 55)

# ------------------------------------------------------------
# RIDGE GRID SEARCH
# ------------------------------------------------------------

print("\nRunning Ridge Grid Search...")

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=1,
    return_train_score=False
)

ridge_search.fit(X_train, y_train)

print("\nRIDGE GRID SEARCH RESULTS")
print("Configurations tested:", len(ridge_search.cv_results_["params"]))
print("Best Parameters:", ridge_search.best_params_)
print("Best CV RMSE:", round(-ridge_search.best_score_, 4))


# ------------------------------------------------------------
# RANDOM FOREST RANDOMIZED SEARCH
# ------------------------------------------------------------

print("\nRunning Random Forest Randomized Search...")
print("Please wait. This search evaluates 20 configurations.")

rf_random_search = RandomizedSearchCV(
    estimator=rf_search_pipeline,
    param_distributions=rf_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=1,
    return_train_score=False
)

rf_random_search.fit(X_train, y_train)

print("\nRANDOM FOREST RANDOMIZED SEARCH RESULTS")
print("Configurations tested:", len(rf_random_search.cv_results_["params"]))
print("Best Parameters:", rf_random_search.best_params_)
print("Best CV RMSE:", round(-rf_random_search.best_score_, 4))

print("\nTASK 6B COMPLETED")


# ============================================================
# TASK 6C - CREATE EXPERIMENT LOG
# ============================================================

print("\n" + "=" * 55)
print("TASK 6C - EXPERIMENT LOG")
print("=" * 55)

experiment_rows = []

# SHA256 hash of the original training dataset.
train_hash = hashlib.sha256(
    (PROJECT_ROOT / "data" / "train.csv").read_bytes()
).hexdigest()

print("\nTRAIN DATA SHA256:", train_hash)


def record_search_results(search, model_name):

    configurations = search.cv_results_["params"]

    for run_number, params in enumerate(configurations, start=1):

        print(
            f"\nRecording {model_name} "
            f"configuration {run_number}/{len(configurations)}"
        )

        cv_index = run_number - 1

        # Cross-validation results from the search.
        cv_rmse_mean = -search.cv_results_[
            "mean_test_score"
        ][cv_index]

        cv_rmse_std = search.cv_results_[
            "std_test_score"
        ][cv_index]

        # Refit this configuration on the ETA training portion.
        # Evaluate on the separate ETA validation portion.
        experiment_model = clone(search.estimator)

        experiment_model.set_params(**params)

        experiment_model.fit(X_train, y_train)

        val_predictions = experiment_model.predict(X_val)

        val_rmse = np.sqrt(
            mean_squared_error(y_val, val_predictions)
        )

        experiment_rows.append({
            "run_id": f"{model_name}_{run_number:02d}",
            "model": model_name,
            "data_version": train_hash,
            "params_json": json.dumps(params, default=str),
            "cv_rmse_mean": float(cv_rmse_mean),
            "cv_rmse_std": float(cv_rmse_std),
            "val_rmse": float(val_rmse),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": (
                "Grid Search"
                if model_name == "Ridge"
                else "Randomized Search"
            )
        })

        print(
            f"CV RMSE: {cv_rmse_mean:.4f} | "
            f"Validation RMSE: {val_rmse:.4f}"
        )


# Record all 6 Ridge configurations.
record_search_results(ridge_search, "Ridge")

# Record all 20 Random Forest configurations.
record_search_results(rf_random_search, "RandomForest")


# ============================================================
# SAVE EXPERIMENT LOG
# ============================================================

print("\n" + "=" * 55)
print("SAVING EXPERIMENT LOG")
print("=" * 55)

experiment_columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

experiment_df = pd.DataFrame(
    experiment_rows,
    columns=experiment_columns
)

experiments_dir = PROJECT_ROOT / "experiments"
experiments_dir.mkdir(exist_ok=True)

experiment_path = experiments_dir / "experiment_log.csv"

experiment_df.to_csv(
    experiment_path,
    index=False
)


# ============================================================
# TASK 6C - VALIDATE EXPERIMENT LOG
# ============================================================

print("\n" + "=" * 55)
print("TASK 6C - EXPERIMENT LOG SUMMARY")
print("=" * 55)

print("Total experiments:", len(experiment_df))

print(
    "Ridge experiments:",
    (experiment_df["model"] == "Ridge").sum()
)

print(
    "Random Forest experiments:",
    (experiment_df["model"] == "RandomForest").sum()
)

print(
    "Unique data hashes:",
    experiment_df["data_version"].nunique()
)

print(
    "Data hash length:",
    experiment_df["data_version"].str.len().unique().tolist()
)

print(
    "Missing validation RMSE values:",
    experiment_df["val_rmse"].isna().sum()
)

# Correct check: blank strings are not counted as NaN.
print(
    "Test RMSE values recorded:",
    (experiment_df["test_rmse"] != "").sum()
)

print("\nEXPERIMENT LOG PREVIEW")

print(
    experiment_df[
        ["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]
    ].head(10).to_string(index=False)
)

# ============================================================
# IMPORTANT VALIDATION CHECKS
# ============================================================

assert len(experiment_df) == 26, (
    "Expected exactly 26 experiment records."
)

assert experiment_df["data_version"].nunique() == 1, (
    "Data hash should be identical for all experiments."
)

assert experiment_df["data_version"].str.len().eq(64).all(), (
    "Invalid SHA256 hash length."
)

assert experiment_df["val_rmse"].notna().all(), (
    "Some validation RMSE values are missing."
)

assert experiment_df[
    ["test_rmse", "test_mae", "test_r2"]
].eq("").all().all(), (
    "Test metrics must remain blank during model search."
)

print("\nSaved:", experiment_path)

print("\nTASKS 1 TO 6 EXECUTION COMPLETED")


# ============================================================
# TASK 7 - FINAL ETA MODEL AND TEST EVALUATION
# ============================================================

print("\n" + "=" * 55)
print("TASK 7 - FINAL ETA TEST EVALUATION")
print("=" * 55)

# Select Lasso using training cross-validation results.
FINAL_ALPHA = 0.01

# Calculate validation RMSE using the previously fitted
# Lasso model. This model was fitted only on X_train.
lasso_validation_predictions = best_lasso.predict(X_val)

lasso_validation_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        lasso_validation_predictions
    )
)

# Create a fresh pipeline and fit it on the FULL training set.
# The test set remains untouched until final evaluation.
final_eta_pipeline = make_eta_pipeline(
    Lasso(alpha=FINAL_ALPHA, max_iter=20000),
    linear_model=True
)

X_full_train = train.drop(columns=[TARGET])
y_full_train = train[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

final_eta_pipeline.fit(
    X_full_train,
    y_full_train
)

# Final test predictions.
y_test_pred = final_eta_pipeline.predict(X_test)

test_rmse = np.sqrt(
    mean_squared_error(y_test, y_test_pred)
)

test_mae = mean_absolute_error(
    y_test,
    y_test_pred
)

test_r2 = r2_score(
    y_test,
    y_test_pred
)

residuals = y_test.to_numpy() - y_test_pred

print("\nFINAL MODEL: LASSO")
print("Alpha:", FINAL_ALPHA)
print("Training CV RMSE:", 4.803542)
print("Training CV RMSE Std:", 0.130733)
print("Validation RMSE:", round(lasso_validation_rmse, 4))

print("\nFINAL TEST METRICS")
print("Test RMSE:", round(test_rmse, 4), "minutes")
print("Test MAE:", round(test_mae, 4), "minutes")
print("Test R2:", round(test_r2, 4))

print("\nBASELINE COMPARISON")
print("Baseline test RMSE:", round(baseline_test_rmse, 4))
print("Final model test RMSE:", round(test_rmse, 4))
print(
    "RMSE improvement (%):",
    round(
        (baseline_test_rmse - test_rmse)
        / baseline_test_rmse * 100,
        2
    )
)

print("\nRESIDUAL ANALYSIS")
print("Residual mean:", round(float(np.mean(residuals)), 4))
print("Residual std:", round(float(np.std(residuals)), 4))


# ============================================================
# TASK 7A - CITY-WISE RMSE
# ============================================================

city_results = []

city_values = sorted(test["city"].dropna().unique())

for city in city_values:
    mask = test["city"].eq(city).to_numpy()

    city_actual = y_test.to_numpy()[mask]
    city_predicted = y_test_pred[mask]
    city_residuals = city_actual - city_predicted

    city_results.append({
        "city": city,
        "orders": int(mask.sum()),
        "rmse": float(np.sqrt(
            mean_squared_error(city_actual, city_predicted)
        )),
        "residual_std": float(np.std(city_residuals))
    })

city_metrics = pd.DataFrame(city_results)

print("\nCITY-WISE TEST RMSE")
print(city_metrics.round(4).to_string(index=False))


# ============================================================
# TASK 7B - DISTANCE-BAND-WISE RMSE
# ============================================================

distance_bands = pd.cut(
    test["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["short", "medium", "long"]
)

distance_segments = distance_bands.astype("object").fillna(
    "distance missing"
)

distance_results = []

for segment in [
    "short",
    "medium",
    "long",
    "distance missing"
]:
    mask = distance_segments.eq(segment).to_numpy()

    if mask.sum() == 0:
        continue

    segment_actual = y_test.to_numpy()[mask]
    segment_predicted = y_test_pred[mask]
    segment_residuals = segment_actual - segment_predicted

    distance_results.append({
        "distance_band": segment,
        "orders": int(mask.sum()),
        "rmse": float(np.sqrt(
            mean_squared_error(
                segment_actual,
                segment_predicted
            )
        )),
        "residual_std": float(np.std(segment_residuals))
    })

distance_metrics = pd.DataFrame(distance_results)

print("\nDISTANCE-BAND-WISE TEST RMSE")
print(distance_metrics.round(4).to_string(index=False))


# ============================================================
# TASK 7C - SAVE ERROR ANALYSIS TABLES
# ============================================================

reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(exist_ok=True)

city_metrics.to_csv(
    reports_dir / "partB_eta_city_rmse.csv",
    index=False
)

distance_metrics.to_csv(
    reports_dir / "partB_eta_distance_rmse.csv",
    index=False
)

print("\nSaved city and distance error analysis CSV files.")


# ============================================================
# TASK 7D - ADD FINAL TEST METRICS TO EXPERIMENT LOG
# ============================================================

final_experiment_row = {
    "run_id": "FINAL",
    "model": "Lasso",
    "data_version": experiment_df["data_version"].iloc[0],
    "params_json": json.dumps({
        "model__alpha": FINAL_ALPHA
    }),
    "cv_rmse_mean": 4.803542,
    "cv_rmse_std": 0.130733,
    "val_rmse": lasso_validation_rmse,
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "test_r2": test_r2,
    "notes": "FINAL model selected using training CV; refitted on full training data."
}

experiment_df = pd.concat(
    [
        experiment_df,
        pd.DataFrame([final_experiment_row])
    ],
    ignore_index=True
)

experiment_df.to_csv(
    experiment_path,
    index=False
)

print("\nFINAL EXPERIMENT LOG")
print("Total rows:", len(experiment_df))
print("FINAL rows:", (experiment_df["run_id"] == "FINAL").sum())

assert len(experiment_df) == 27
assert (experiment_df["run_id"] == "FINAL").sum() == 1

print("\nTASK 7 COMPLETED")

# ============================================================
# TASK 8 - SAVE AND VERIFY FINAL ETA PIPELINE
# ============================================================

print("\n" + "=" * 60)
print("TASK 8 - SAVE FINAL ETA PIPELINE")
print("=" * 60)

# 1. Create models directory
models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# 2. Save final trained pipeline
eta_model_path = models_dir / "eta_pipeline.joblib"

joblib.dump(final_eta_pipeline, eta_model_path, compress=3)

# 3. Calculate file size
file_size_bytes = eta_model_path.stat().st_size
file_size_mb = file_size_bytes / (1024 * 1024)

# 4. Calculate SHA256 hash
sha256_hash = hashlib.sha256(
    eta_model_path.read_bytes()
).hexdigest()

# 5. Load saved pipeline
loaded_eta_pipeline = joblib.load(eta_model_path)

# 6. Predict on 5 test orders
sample_test = test.drop(columns=[TARGET]).head(5)

loaded_predictions = loaded_eta_pipeline.predict(sample_test)

# 7. Verify loaded predictions match original pipeline
original_predictions = final_eta_pipeline.predict(sample_test)

assert np.allclose(
    loaded_predictions,
    original_predictions,
    atol=1e-10
), "Loaded pipeline predictions do not match!"

# 8. Verify file size
assert file_size_mb < 25, "Model file exceeds 25 MB!"

# 9. Print results
print("\nMODEL SAVED SUCCESSFULLY")
print("Path:", eta_model_path)
print(f"File Size: {file_size_mb:.4f} MB")
print("SHA256:", sha256_hash)

print("\n5 TEST ORDER PREDICTIONS")
for i, prediction in enumerate(loaded_predictions, start=1):
    print(f"Order {i}: {prediction:.4f} minutes")

print("\nVERIFICATION")
print("Pipeline loaded successfully: YES")
print("Predictions match original pipeline: YES")
print("File size below 25 MB: YES")

print("\nTASK 8 COMPLETED")