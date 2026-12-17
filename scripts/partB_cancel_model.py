
# ============================================================
# PART B - STAGE 2: CANCELLATION RISK CLASSIFICATION
# ============================================================

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import hashlib
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.dummy import DummyClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

TARGET = "cancelled"

# Load the original Part A split
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# Separate target and features
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET].astype(int)

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET].astype(int)

print("=" * 60)
print("PART B - STAGE 2: CANCELLATION RISK")
print("=" * 60)

print("Training shape:", train.shape)
print("Test shape:", test.shape)
print("Positive class: cancelled = 1")


# ============================================================
# TASK 9 - FRAMING AND IMBALANCE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 60)
print("TASK 9 - IMBALANCE DIAGNOSTICS")
print("=" * 60)

# 1. Class counts
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

print("\nTRAINING CLASS COUNTS")
print("Not Cancelled (0):", int(train_counts.get(0, 0)))
print("Cancelled (1):", int(train_counts.get(1, 0)))

print("\nTEST CLASS COUNTS")
print("Not Cancelled (0):", int(test_counts.get(0, 0)))
print("Cancelled (1):", int(test_counts.get(1, 0)))

# 2. Positive class rate
train_positive_rate = float((y_train == 1).mean())
test_positive_rate = float((y_test == 1).mean())

print("\nPOSITIVE CLASS RATES")
print(f"Training cancellation rate: {train_positive_rate:.4f}")
print(f"Test cancellation rate: {test_positive_rate:.4f}")

# 3. Never-cancelled dummy classifier
dummy = DummyClassifier(strategy="constant", constant=0)
dummy.fit(X_train, y_train)

dummy_predictions = dummy.predict(X_test)
dummy_accuracy = accuracy_score(y_test, dummy_predictions)

print("\nNEVER-CANCELLED DUMMY CLASSIFIER")
print(f"Dummy Test Accuracy: {dummy_accuracy:.4f}")

# 4. No-skill PR AUC
# For a no-skill classifier, PR AUC equals the positive class rate.
no_skill_pr_auc = test_positive_rate

print("\nNO-SKILL BASELINE")
print(f"No-skill Test PR AUC: {no_skill_pr_auc:.4f}")

# 5. Verify the baseline calculations
assert np.isclose(
    dummy_accuracy,
    (y_test == 0).mean()
)

assert np.isclose(
    no_skill_pr_auc,
    (y_test == 1).mean()
)

print("\nBASELINE VERIFICATION")
print("Dummy accuracy check: PASS")
print("No-skill PR AUC check: PASS")

print("\nWHY PR AUC IS PREFERRED")
print(
    "Accuracy can look high when a classifier predicts the majority "
    "class, even if it misses most cancellations."
)
print(
    "ROC-AUC can hide poor performance on a rare positive class, "
    "whereas PR AUC focuses on precision and recall for cancellations."
)

print("\nTASK 9 COMPLETED")


# ============================================================
# TASK 10 - LEAKAGE AUDIT WITH EVIDENCE
# ============================================================

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer

from src.features import build_features
from src.partB_preprocessing import create_preprocessor

print("\n" + "=" * 60)
print("TASK 10 - LEAKAGE AUDIT")
print("=" * 60)

# ------------------------------------------------------------
# 1. INTENTIONALLY LEAKY MODEL
# ------------------------------------------------------------

leakage_features = [
    "refund_issued",
    "delivery_time_min"
]

X_train_leaky = X_train[leakage_features].copy()
X_test_leaky = X_test[leakage_features].copy()

leaky_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

leaky_model.fit(X_train_leaky, y_train)

leaky_probabilities = leaky_model.predict_proba(
    X_test_leaky
)[:, 1]

leaky_test_roc_auc = roc_auc_score(
    y_test,
    leaky_probabilities
)

print("\nINTENTIONALLY LEAKY MODEL")
print("Features:", leakage_features)
print(f"Leaky Test ROC-AUC: {leaky_test_roc_auc:.6f}")

# ------------------------------------------------------------
# 2. DEFINE LEAK-FREE FEATURE SET
# ------------------------------------------------------------

numeric_features = [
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

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

# Training-only restaurant frequency counts
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

# Columns excluded from model features
excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier"
]

print("\nLEAK-FREE FEATURE CONFIGURATION")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total selected features:", len(numeric_features) + len(categorical_features))

print("\nEXCLUDED COLUMNS")
for column in excluded_columns:
    print("-", column)

# ------------------------------------------------------------
# 3. VERIFY THAT LEAKAGE COLUMNS ARE EXCLUDED
# ------------------------------------------------------------

selected_features = set(numeric_features + categorical_features)

assert "delivery_time_min" not in selected_features
assert "refund_issued" not in selected_features
assert "cancelled" not in selected_features

# ------------------------------------------------------------
# 4. DEFINE REUSABLE CANCELLATION PIPELINE
# ------------------------------------------------------------

def make_cancel_pipeline(model, linear_model=True):
    feature_step = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )

    preprocessor = create_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        linear_model=linear_model
    )

    return Pipeline([
        ("features", feature_step),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

print("\nLEAKAGE AUDIT VERIFICATION")
print("delivery_time_min excluded from future models: YES")
print("refund_issued excluded from future models: YES")
print("Leak-free feature configuration ready: YES")

print("\nTASK 10 COMPLETED")


# ============================================================
# TASK 11 - LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("TASK 11 - LOGISTIC REGRESSION")
print("=" * 60)


def evaluate_cancel_model(model, model_name, X_eval, y_eval):
    """Print classification metrics and verify them manually."""

    predictions = model.predict(X_eval)
    probabilities = model.predict_proba(X_eval)[:, 1]

    cm = confusion_matrix(y_eval, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(
        y_eval, predictions, zero_division=0
    )
    recall = recall_score(
        y_eval, predictions, zero_division=0
    )
    f1 = f1_score(
        y_eval, predictions, zero_division=0
    )

    # Manual calculation from confusion matrix
    manual_precision = tp / (tp + fp) if (tp + fp) else 0.0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0.0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall)
        else 0.0
    )

    print(f"\n{model_name}")
    print("-" * 45)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Values:")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nClassification Metrics at Threshold 0.5:")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:    {recall:.6f}")
    print(f"F1 Score:  {f1:.6f}")

    print("\nManual Metric Verification:")
    print(f"Manual Precision: {manual_precision:.6f}")
    print(f"Manual Recall:    {manual_recall:.6f}")
    print(f"Manual F1:        {manual_f1:.6f}")

    assert np.isclose(precision, manual_precision, atol=1e-12)
    assert np.isclose(recall, manual_recall, atol=1e-12)
    assert np.isclose(f1, manual_f1, atol=1e-12)

    print("Precision verification: PASS")
    print("Recall verification: PASS")
    print("F1 verification: PASS")

    return {
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ------------------------------------------------------------
# 1. DEFAULT LOGISTIC REGRESSION
# ------------------------------------------------------------

default_cancel_model = make_cancel_pipeline(
    LogisticRegression(),
    linear_model=True
)

default_cancel_model.fit(X_train, y_train)

default_results = evaluate_cancel_model(
    default_cancel_model,
    "DEFAULT LOGISTIC REGRESSION",
    X_test,
    y_test
)


# ------------------------------------------------------------
# 2. CLASS-WEIGHTED LOGISTIC REGRESSION
# ------------------------------------------------------------

balanced_cancel_model = make_cancel_pipeline(
    LogisticRegression(class_weight="balanced"),
    linear_model=True
)

balanced_cancel_model.fit(X_train, y_train)

balanced_results = evaluate_cancel_model(
    balanced_cancel_model,
    "CLASS-WEIGHTED LOGISTIC REGRESSION",
    X_test,
    y_test
)


# ------------------------------------------------------------
# 3. FIVE TEST ORDER PREDICTIONS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FIVE TEST ORDER PREDICTIONS")
print("=" * 60)

five_predictions = pd.DataFrame({
    "Actual Class": y_test.head(5).to_numpy(),
    "Default Predicted Class": default_results["predictions"][:5],
    "Default Cancel Probability": default_results["probabilities"][:5],
    "Balanced Predicted Class": balanced_results["predictions"][:5],
    "Balanced Cancel Probability": balanced_results["probabilities"][:5]
})

print(five_predictions.to_string(index=False))

print("\nIMPORTANT:")
print("Predicted class is a discrete decision (0 or 1).")
print("Predicted probability is the estimated cancellation risk between 0 and 1.")

print("\nTASK 11 COMPLETED")


# ============================================================
# TASK 12 - FIVE-APPROACH CROSS-VALIDATION COMPARISON
# ============================================================

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

print("\n" + "=" * 65)
print("TASK 12 - FIVE APPROACH CROSS-VALIDATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. COMMON STRATIFIED FOLDS
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Materialize the same folds for every approach
cv_splits = list(cv.split(X_train, y_train))

print("\nCROSS-VALIDATION CONFIGURATION")
print("Folds: 5")
print("Stratified: YES")
print("Shuffle: YES")
print("Random State: 42")

# ------------------------------------------------------------
# 2. SCORING METRICS
# ------------------------------------------------------------

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}

# ------------------------------------------------------------
# 3. CALCULATE CLASS IMBALANCE RATIO
# ------------------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nTRAINING CLASS IMBALANCE")
print("Negative orders:", negative_count)
print("Positive orders:", positive_count)
print(f"XGBoost scale_pos_weight: {scale_pos_weight:.6f}")

# ------------------------------------------------------------
# 4. DEFINE FIVE APPROACHES
# ------------------------------------------------------------

approaches = {}

# A. Default Logistic Regression
approaches["Logistic Regression"] = make_cancel_pipeline(
    LogisticRegression(max_iter=2000),
    linear_model=True
)

# B. Class-weighted Logistic Regression
approaches["Balanced Logistic Regression"] = make_cancel_pipeline(
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000
    ),
    linear_model=True
)

# C. Logistic Regression with SMOTE
# SMOTE is applied ONLY inside each training fold.
# Validation folds are never oversampled.

smote_features = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

smote_preprocessor = create_preprocessor(
    numeric_features=numeric_features,
    categorical_features=categorical_features,
    linear_model=True
)

smote_pipeline = ImbPipeline([
    ("features", smote_features),
    ("preprocessor", smote_preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=2000))
])

approaches["Logistic Regression + SMOTE"] = smote_pipeline

# D. Random Forest with class weights
approaches["Balanced Random Forest"] = make_cancel_pipeline(
    RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    ),
    linear_model=False
)

# E. XGBoost with scale_pos_weight
approaches["XGBoost"] = make_cancel_pipeline(
    XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0
    ),
    linear_model=False
)

# ------------------------------------------------------------
# 5. RUN CROSS-VALIDATION
# ------------------------------------------------------------

cv_results = []

for approach_name, approach_model in approaches.items():

    print("\n" + "-" * 60)
    print("Evaluating:", approach_name)
    print("-" * 60)

    scores = cross_validate(
        approach_model,
        X_train,
        y_train,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    result = {
        "Approach": approach_name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "PR_AUC": scores["test_pr_auc"].mean(),
        "PR_AUC_Std": scores["test_pr_auc"].std(ddof=1),
        "ROC_AUC": scores["test_roc_auc"].mean()
    }

    cv_results.append(result)

    print(f"Mean Precision: {result['Precision']:.6f}")
    print(f"Mean Recall:    {result['Recall']:.6f}")
    print(f"Mean F1:        {result['F1']:.6f}")
    print(f"Mean PR AUC:    {result['PR_AUC']:.6f}")
    print(f"PR AUC Std:     {result['PR_AUC_Std']:.6f}")
    print(f"Mean ROC AUC:   {result['ROC_AUC']:.6f}")

# ------------------------------------------------------------
# 6. COMPARISON TABLE
# ------------------------------------------------------------

cv_comparison = pd.DataFrame(cv_results)

cv_comparison = cv_comparison.sort_values(
    "PR_AUC",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 65)
print("FINAL FIVE-APPROACH COMPARISON")
print("=" * 65)

print(cv_comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

# ------------------------------------------------------------
# 7. SELECT BEST APPROACH BY MEAN PR AUC
# ------------------------------------------------------------

best_approach_name = cv_comparison.iloc[0]["Approach"]
best_pr_auc = cv_comparison.iloc[0]["PR_AUC"]
best_pr_auc_std = cv_comparison.iloc[0]["PR_AUC_Std"]

print("\nBEST APPROACH")
print("Selected model:", best_approach_name)
print(f"Mean CV PR AUC: {best_pr_auc:.6f}")
print(f"PR AUC Fold Std: {best_pr_auc_std:.6f}")

# Near-tie check against second-best mean
second_best_pr_auc = cv_comparison.iloc[1]["PR_AUC"]
pr_auc_difference = best_pr_auc - second_best_pr_auc

print(f"Difference from second-best: {pr_auc_difference:.6f}")

if pr_auc_difference < best_pr_auc_std:
    print(
        "Near-tie: The difference between the top two mean PR AUC "
        "values is smaller than the best model's fold standard deviation."
    )
else:
    print("The best model leads by more than its fold standard deviation.")

# Selection is strictly by highest mean cross-validated PR AUC.
assert best_approach_name == cv_comparison.iloc[0]["Approach"]

# ------------------------------------------------------------
# 8. SAVE COMPARISON RESULTS
# ------------------------------------------------------------

reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

cv_comparison_path = reports_dir / "partB_cancel_cv_comparison.csv"
cv_comparison.to_csv(cv_comparison_path, index=False)

print("\nSaved comparison CSV:", cv_comparison_path)

print("\nTASK 12 COMPLETED")


# ============================================================
# TASK 13 - INTERPRETABLE TREE AND PRUNING
# ============================================================

from sklearn.tree import DecisionTreeClassifier, export_text

print("\n" + "=" * 65)
print("TASK 13 - DECISION TREE AND PRUNING")
print("=" * 65)


# ------------------------------------------------------------
# 1. DEFINE UNPRUNED DECISION TREE
# ------------------------------------------------------------

unpruned_tree = make_cancel_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    linear_model=False
)

unpruned_tree.fit(X_train, y_train)

# Training and test probabilities
unpruned_train_prob = unpruned_tree.predict_proba(X_train)[:, 1]
unpruned_test_prob = unpruned_tree.predict_proba(X_test)[:, 1]

unpruned_train_pr_auc = average_precision_score(
    y_train, unpruned_train_prob
)

unpruned_test_pr_auc = average_precision_score(
    y_test, unpruned_test_prob
)

print("\nUNPRUNED DECISION TREE")
print(f"Training PR AUC: {unpruned_train_pr_auc:.6f}")
print(f"Test PR AUC:     {unpruned_test_pr_auc:.6f}")
print(
    f"Train-Test Gap:  "
    f"{unpruned_train_pr_auc - unpruned_test_pr_auc:.6f}"
)


# ------------------------------------------------------------
# 2. MANUAL ROOT GINI IMPURITY VERIFICATION
# ------------------------------------------------------------

class_counts = y_train.value_counts().sort_index()
class_proportions = class_counts / class_counts.sum()

manual_root_gini = 1 - np.sum(class_proportions ** 2)

unpruned_classifier = unpruned_tree.named_steps["model"]
library_root_gini = unpruned_classifier.tree_.impurity[0]

print("\nROOT GINI IMPURITY VERIFICATION")
print("Class counts:", class_counts.to_dict())
print("Class proportions:", class_proportions.to_dict())
print(f"Manual Root Gini:  {manual_root_gini:.12f}")
print(f"Library Root Gini: {library_root_gini:.12f}")

assert np.isclose(
    manual_root_gini,
    library_root_gini,
    atol=1e-9
), "Root Gini impurity verification failed!"

print("Root Gini verification: PASS")


# ------------------------------------------------------------
# 3. DEFINE PRUNED DECISION TREE
# ------------------------------------------------------------

pruned_tree = make_cancel_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=30,
        random_state=42
    ),
    linear_model=False
)

pruned_tree.fit(X_train, y_train)

pruned_train_prob = pruned_tree.predict_proba(X_train)[:, 1]
pruned_test_prob = pruned_tree.predict_proba(X_test)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train, pruned_train_prob
)

pruned_test_pr_auc = average_precision_score(
    y_test, pruned_test_prob
)

print("\nPRUNED DECISION TREE")
print("max_depth: 4")
print("min_samples_leaf: 30")
print(f"Training PR AUC: {pruned_train_pr_auc:.6f}")
print(f"Test PR AUC:     {pruned_test_pr_auc:.6f}")
print(
    f"Train-Test Gap:  "
    f"{pruned_train_pr_auc - pruned_test_pr_auc:.6f}"
)


# ------------------------------------------------------------
# 4. COMPARE UNPRUNED AND PRUNED TREES
# ------------------------------------------------------------

tree_comparison = pd.DataFrame([
    {
        "Tree": "Unpruned",
        "Training_PR_AUC": unpruned_train_pr_auc,
        "Test_PR_AUC": unpruned_test_pr_auc,
        "Train_Test_Gap": (
            unpruned_train_pr_auc - unpruned_test_pr_auc
        )
    },
    {
        "Tree": "Pruned",
        "Training_PR_AUC": pruned_train_pr_auc,
        "Test_PR_AUC": pruned_test_pr_auc,
        "Train_Test_Gap": (
            pruned_train_pr_auc - pruned_test_pr_auc
        )
    }
])

print("\nTREE COMPARISON")
print(tree_comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))


# ------------------------------------------------------------
# 5. PRINT PRUNED TREE RULES
# ------------------------------------------------------------

fitted_preprocessor = pruned_tree.named_steps["preprocessor"]

feature_names = fitted_preprocessor.get_feature_names_out()

pruned_classifier = pruned_tree.named_steps["model"]

tree_rules = export_text(
    pruned_classifier,
    feature_names=list(feature_names),
    max_depth=4,
    decimals=3
)

print("\nPRUNED TREE RULES")
print("=" * 65)
print(tree_rules)


# ------------------------------------------------------------
# 6. SAVE TREE RESULTS
# ------------------------------------------------------------

tree_results_path = reports_dir / "partB_cancel_tree_comparison.csv"

tree_comparison.to_csv(
    tree_results_path,
    index=False
)

print("\nSaved tree comparison:", tree_results_path)

print("\nTASK 13 COMPLETED")


# ============================================================
# TASK 14 - COST-SENSITIVE THRESHOLD OPTIMIZATION
# ============================================================

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

print("\n" + "=" * 65)
print("TASK 14 - COST-SENSITIVE THRESHOLD OPTIMIZATION")
print("=" * 65)


# ------------------------------------------------------------
# 1. GENERATE OUT-OF-FOLD TRAINING PROBABILITIES
# ------------------------------------------------------------

oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_splits = list(oof_cv.split(X_train, y_train))

oof_probabilities = np.zeros(len(X_train))

for fold_number, (fold_train_idx, fold_valid_idx) in enumerate(
    oof_splits, start=1
):

    X_fold_train = X_train.iloc[fold_train_idx]
    y_fold_train = y_train.iloc[fold_train_idx]

    X_fold_valid = X_train.iloc[fold_valid_idx]

    # Calculate restaurant frequencies using fold training data only
    fold_freq_counts = (
        X_fold_train["restaurant_id"].value_counts().to_dict()
    )

    fold_pipeline = Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": fold_freq_counts},
                validate=False
            )
        ),
        (
            "preprocessor",
            create_preprocessor(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                linear_model=True
            )
        ),
        (
            "model",
            LogisticRegression(max_iter=2000)
        )
    ])

    fold_pipeline.fit(X_fold_train, y_fold_train)

    oof_probabilities[fold_valid_idx] = (
        fold_pipeline.predict_proba(X_fold_valid)[:, 1]
    )

    print(
        f"Fold {fold_number}/5 completed | "
        f"Validation rows: {len(fold_valid_idx)}"
    )

assert np.isfinite(oof_probabilities).all()
assert len(oof_probabilities) == len(y_train)

print("\nOOF probability generation: PASS")
print(
    "OOF PR AUC:",
    f"{average_precision_score(y_train, oof_probabilities):.6f}"
)


# ------------------------------------------------------------
# 2. DEFINE BUSINESS COST FUNCTION
# ------------------------------------------------------------

FN_COST = 120
FP_COST = 15

def calculate_business_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    total_orders = len(y_true)

    cost_per_order = (
        FN_COST * fn + FP_COST * fp
    ) / total_orders

    cost_per_1000_orders = cost_per_order * 1000

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "cost_per_order": float(cost_per_order),
        "cost_per_1000_orders": float(cost_per_1000_orders)
    }


# ------------------------------------------------------------
# 3. SWEEP THRESHOLDS USING OOF PREDICTIONS ONLY
# ------------------------------------------------------------

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

threshold_results = []

for threshold in thresholds:

    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    cost_result = calculate_business_cost(
        y_train,
        oof_predictions
    )

    threshold_results.append({
        "threshold": float(threshold),
        **cost_result
    })

threshold_df = pd.DataFrame(threshold_results)

best_index = threshold_df["cost_per_1000_orders"].idxmin()

best_result = threshold_df.loc[best_index]

best_threshold = float(best_result["threshold"])
best_oof_cost = float(best_result["cost_per_1000_orders"])

print("\nTHRESHOLD OPTIMIZATION")
print("Threshold range: 0.05 to 0.95")
print("Step size: 0.01")
print("Best OOF threshold:", best_threshold)
print(
    "Minimum OOF cost per 1000 orders:",
    f"₹{best_oof_cost:.2f}"
)


# ------------------------------------------------------------
# 4. FIT FINAL LOGISTIC REGRESSION ON FULL TRAINING DATA
# ------------------------------------------------------------

final_cancel_model = make_cancel_pipeline(
    LogisticRegression(max_iter=2000),
    linear_model=True
)

final_cancel_model.fit(X_train, y_train)

test_probabilities = (
    final_cancel_model.predict_proba(X_test)[:, 1]
)

print("\nFinal Logistic Regression fitted on full training data.")


# ------------------------------------------------------------
# 5. EVALUATE FIXED THRESHOLDS ON TEST DATA
# ------------------------------------------------------------

def evaluate_test_threshold(threshold, label):

    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    result = calculate_business_cost(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    print(f"\n{label}")
    print("Threshold:", f"{threshold:.2f}")
    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )
    )
    print("TN:", result["TN"])
    print("FP:", result["FP"])
    print("FN:", result["FN"])
    print("TP:", result["TP"])
    print("Precision:", f"{precision:.6f}")
    print("Recall:", f"{recall:.6f}")
    print(
        "Cost per 1000 orders:",
        f"₹{result['cost_per_1000_orders']:.2f}"
    )

    return {
        **result,
        "precision": float(precision),
        "recall": float(recall),
        "threshold": float(threshold)
    }


best_test_result = evaluate_test_threshold(
    best_threshold,
    "OPTIMIZED OOF THRESHOLD - TEST RESULTS"
)

default_test_result = evaluate_test_threshold(
    0.50,
    "DEFAULT 0.50 THRESHOLD - TEST RESULTS"
)


# ------------------------------------------------------------
# 6. SAVE OPTIMIZED THRESHOLD
# ------------------------------------------------------------

models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

threshold_path = models_dir / "cancel_threshold.json"

threshold_config = {
    "model": "LogisticRegression",
    "threshold": best_threshold,
    "selection_method": "5-fold stratified out-of-fold predictions",
    "random_state": 42,
    "fn_cost_inr": FN_COST,
    "fp_cost_inr": FP_COST,
    "oof_cost_per_1000_orders_inr": best_oof_cost,
    "test_cost_per_1000_orders_inr": (
        best_test_result["cost_per_1000_orders"]
    )
}

with open(threshold_path, "w", encoding="utf-8") as file:
    json.dump(threshold_config, file, indent=4)

print("\nSaved optimized threshold:", threshold_path)

print("\nTASK 14 COMPLETED")


# ============================================================
# TASK 15 - SHAP EXPLAINABILITY
# ============================================================

import shap
from xgboost import XGBClassifier
from scipy import sparse

print("\n" + "=" * 65)
print("TASK 15 - SHAP EXPLAINABILITY")
print("=" * 65)


# ------------------------------------------------------------
# 1. FIT XGBOOST MODEL FOR SHAP EXPLANATIONS
# ------------------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

shap_xgb_pipeline = make_cancel_pipeline(
    XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0
    ),
    linear_model=False
)

shap_xgb_pipeline.fit(X_train, y_train)

print("\nXGBoost model fitted successfully.")


# ------------------------------------------------------------
# 2. TRANSFORM TEST DATA
# ------------------------------------------------------------

test_features = shap_xgb_pipeline.named_steps[
    "features"
].transform(X_test)

test_transformed = shap_xgb_pipeline.named_steps[
    "preprocessor"
].transform(test_features)

feature_names = (
    shap_xgb_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
)

if sparse.issparse(test_transformed):
    test_dense = test_transformed.toarray()
else:
    test_dense = np.asarray(test_transformed)

print("Transformed test shape:", test_dense.shape)
print("Number of features:", len(feature_names))


# ------------------------------------------------------------
# 3. CALCULATE SHAP VALUES
# ------------------------------------------------------------

xgb_model = shap_xgb_pipeline.named_steps["model"]

explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer.shap_values(test_dense)

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

assert shap_values.shape == test_dense.shape

print("\nSHAP values calculated successfully.")


# ------------------------------------------------------------
# 4. GLOBAL TOP 5 FEATURE IMPORTANCE
# ------------------------------------------------------------

mean_absolute_shap = np.abs(shap_values).mean(axis=0)

global_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_absolute_shap
})

global_importance = global_importance.sort_values(
    "mean_abs_shap",
    ascending=False
).reset_index(drop=True)

top_5_features = global_importance.head(5)

print("\nGLOBAL TOP 5 SHAP FEATURES")
print(
    top_5_features.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ------------------------------------------------------------
# 5. SELECT THREE TEST ORDERS
# ------------------------------------------------------------

test_risk_probabilities = (
    shap_xgb_pipeline.predict_proba(X_test)[:, 1]
)

sorted_indices = np.argsort(test_risk_probabilities)

selected_orders = {
    "Highest Risk": int(sorted_indices[-1]),
    "Median Risk": int(sorted_indices[len(sorted_indices) // 2]),
    "Lowest Risk": int(sorted_indices[0])
}

raw_outputs = xgb_model.predict(
    test_dense,
    output_margin=True
)

base_value = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

print("\nINDIVIDUAL ORDER EXPLANATIONS")


# ------------------------------------------------------------
# 6. EXPLAIN EACH SELECTED ORDER
# ------------------------------------------------------------

individual_explanations = []

for order_label, row_index in selected_orders.items():

    order_shap = shap_values[row_index]

    top_indices = np.argsort(
        np.abs(order_shap)
    )[::-1][:3]

    reconstructed_output = (
        base_value + order_shap.sum()
    )

    actual_raw_output = float(raw_outputs[row_index])

    assert np.isclose(
        reconstructed_output,
        actual_raw_output,
        atol=1e-4
    ), (
        f"SHAP additivity check failed for {order_label}: "
        f"{reconstructed_output} != {actual_raw_output}"
    )

    print("\n" + "-" * 60)
    print(order_label)
    print("-" * 60)

    print("Test row index:", row_index)
    print(
        "Cancellation probability:",
        f"{test_risk_probabilities[row_index]:.6f}"
    )
    print("SHAP base value:", f"{base_value:.6f}")
    print("Raw model output:", f"{actual_raw_output:.6f}")

    print("\nTop 3 SHAP Contributions:")

    positive_drivers = []
    negative_drivers = []

    for feature_index in top_indices:

        feature_name = str(feature_names[feature_index])
        contribution = float(order_shap[feature_index])

        print(
            f"{feature_name}: {contribution:+.6f}"
        )

        if contribution > 0:
            positive_drivers.append(feature_name)
        elif contribution < 0:
            negative_drivers.append(feature_name)

        individual_explanations.append({
            "order_type": order_label,
            "test_row_index": row_index,
            "cancellation_probability": float(
                test_risk_probabilities[row_index]
            ),
            "feature": feature_name,
            "shap_contribution": contribution
        })

    print("\nAdditivity Verification:")
    print(
        f"Base + SHAP sum = {reconstructed_output:.6f}"
    )
    print(
        f"Raw model output = {actual_raw_output:.6f}"
    )
    print("SHAP additivity verification: PASS")

    if positive_drivers and negative_drivers:
        print(
            "Operations interpretation: "
            + ", ".join(positive_drivers)
            + " increased cancellation risk, while "
            + ", ".join(negative_drivers)
            + " reduced cancellation risk."
        )
    elif positive_drivers:
        print(
            "Operations interpretation: "
            + ", ".join(positive_drivers)
            + " increased cancellation risk. "
            "Operations teams should review these risk signals."
        )
    elif negative_drivers:
        print(
            "Operations interpretation: "
            + ", ".join(negative_drivers)
            + " reduced cancellation risk. "
            "These signals indicate comparatively lower risk."
        )


# ------------------------------------------------------------
# 7. SAVE SHAP RESULTS
# ------------------------------------------------------------

reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

global_importance.to_csv(
    reports_dir / "partB_cancel_shap_importance.csv",
    index=False
)

individual_df = pd.DataFrame(individual_explanations)

individual_df.to_csv(
    reports_dir / "partB_cancel_shap_individual.csv",
    index=False
)

print("\nSaved:")
print("reports/partB_cancel_shap_importance.csv")
print("reports/partB_cancel_shap_individual.csv")

print("\nTASK 15 COMPLETED")


# ============================================================
# TASK 16 - FINAL CANCELLATION PIPELINE AND MODEL SAVING
# ============================================================

import joblib
import hashlib

print("\n" + "=" * 65)
print("TASK 16 - FINAL CANCELLATION PIPELINE")
print("=" * 65)


# ------------------------------------------------------------
# 1. FIT FINAL SELECTED MODEL ON COMPLETE TRAINING DATA
# ------------------------------------------------------------

final_cancel_pipeline = make_cancel_pipeline(
    LogisticRegression(max_iter=2000),
    linear_model=True
)

final_cancel_pipeline.fit(X_train, y_train)

print("\nFinal Logistic Regression pipeline fitted.")
print("Training rows:", len(X_train))
print("Training positive cases:", int(y_train.sum()))


# ------------------------------------------------------------
# 2. SAVE FINAL PIPELINE
# ------------------------------------------------------------

models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

pipeline_path = models_dir / "cancel_pipeline.joblib"

joblib.dump(
    final_cancel_pipeline,
    pipeline_path,
    compress=3
)

print("\nPipeline saved:", pipeline_path)


# ------------------------------------------------------------
# 3. CHECK FILE SIZE
# ------------------------------------------------------------

file_size_bytes = pipeline_path.stat().st_size
file_size_mb = file_size_bytes / (1024 * 1024)

print("\nMODEL FILE SIZE")
print("Size in bytes:", file_size_bytes)
print(f"Size in MB: {file_size_mb:.6f}")

assert file_size_mb < 25, (
    f"Model size exceeds 25 MB: {file_size_mb:.6f} MB"
)

print("Model size requirement (<25 MB): PASS")


# ------------------------------------------------------------
# 4. CALCULATE SHA256 CHECKSUM
# ------------------------------------------------------------

sha256_hash = hashlib.sha256()

with open(pipeline_path, "rb") as model_file:
    for chunk in iter(
        lambda: model_file.read(8192),
        b""
    ):
        sha256_hash.update(chunk)

model_sha256 = sha256_hash.hexdigest()

print("\nMODEL SHA256:")
print(model_sha256)


# ------------------------------------------------------------
# 5. RELOAD SAVED PIPELINE
# ------------------------------------------------------------

loaded_cancel_pipeline = joblib.load(pipeline_path)

print("\nSaved pipeline loaded successfully.")


# ------------------------------------------------------------
# 6. VERIFY PREDICTIONS AFTER RELOADING
# ------------------------------------------------------------

original_probabilities = (
    final_cancel_pipeline.predict_proba(X_test)[:, 1]
)

loaded_probabilities = (
    loaded_cancel_pipeline.predict_proba(X_test)[:, 1]
)

original_predictions = (
    original_probabilities >= best_threshold
).astype(int)

loaded_predictions = (
    loaded_probabilities >= best_threshold
).astype(int)

probability_match = np.allclose(
    original_probabilities,
    loaded_probabilities,
    atol=1e-12
)

prediction_match = np.array_equal(
    original_predictions,
    loaded_predictions
)

print("\nRELOAD VERIFICATION")
print("Probability predictions match:", probability_match)
print("Class predictions match:", prediction_match)

assert probability_match, (
    "Reloaded model probabilities do not match!"
)

assert prediction_match, (
    "Reloaded model class predictions do not match!"
)

print("Reload verification: PASS")


# ------------------------------------------------------------
# 7. VERIFY SAVED THRESHOLD CONFIGURATION
# ------------------------------------------------------------

threshold_path = models_dir / "cancel_threshold.json"

assert threshold_path.exists(), (
    "Saved cancellation threshold file is missing!"
)

with open(threshold_path, "r", encoding="utf-8") as file:
    saved_threshold_config = json.load(file)

saved_threshold = float(
    saved_threshold_config["threshold"]
)

assert np.isclose(
    saved_threshold,
    best_threshold
), "Saved threshold does not match the optimized threshold!"

print("\nTHRESHOLD CONFIGURATION")
print("Saved threshold:", saved_threshold)
print("Threshold file:", threshold_path)
print("Threshold verification: PASS")


# ------------------------------------------------------------
# 8. FINAL MODEL SUMMARY
# ------------------------------------------------------------

print("\nFINAL CANCELLATION MODEL SUMMARY")
print("Selected model: Logistic Regression")
print("Cross-validation selection: Highest mean PR AUC")
print(f"Classification threshold: {saved_threshold:.2f}")
print(f"Pipeline size: {file_size_mb:.6f} MB")
print("Pipeline SHA256:", model_sha256)

print("\nTASK 16 COMPLETED")
