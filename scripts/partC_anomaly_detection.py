
# ============================================================
# PART C - TASK 3: ANOMALY DETECTION
# Z-Score, IQR and Isolation Forest
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score


# ------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


# ------------------------------------------------------------
# 2. LOAD CLEANED TRAIN AND TEST DATA
# ------------------------------------------------------------

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

orders = pd.concat(
    [train, test],
    ignore_index=True
)

truth = pd.read_csv(DATA / "anomaly_truth.csv")

orders = orders.drop_duplicates(
    subset="order_id"
).reset_index(drop=True)

orders["order_id"] = pd.to_numeric(
    orders["order_id"],
    errors="raise"
)

truth_ids = set(truth["order_id"])

y_true = orders["order_id"].isin(
    truth_ids
).astype(int)

print("=" * 65)
print("PART C - TASK 3: ANOMALY DETECTION")
print("=" * 65)

print("Combined cleaned orders:", len(orders))
print("Ground-truth anomalies:", y_true.sum())


# ------------------------------------------------------------
# 3. PREPARE FIVE NUMERIC FEATURES
# ------------------------------------------------------------

X = orders[FEATURES].copy()

for col in FEATURES:
    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )

imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=FEATURES
)

print("\nMissing values after median imputation:")
print(X_imputed.isnull().sum())


# ------------------------------------------------------------
# 4. METRIC FUNCTION
# ------------------------------------------------------------

def evaluate_method(name, predictions):

    predictions = np.asarray(
        predictions,
        dtype=int
    )

    tp = int(
        ((predictions == 1) & (y_true == 1)).sum()
    )

    flagged = int(predictions.sum())

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    return {
        "Method": name,
        "Flagged_Count": flagged,
        "True_Positives": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


# ------------------------------------------------------------
# 5. METHOD A: Z-SCORE
# Absolute z-score > 3
# ------------------------------------------------------------

values = X_imputed["order_value_inr"]

mean_value = values.mean()
std_value = values.std(ddof=0)

z_scores = (
    (values - mean_value) / std_value
)

z_predictions = (
    z_scores.abs() > 3
).astype(int)

print("\nZ-SCORE")
print("Mean:", round(mean_value, 4))
print("Standard deviation:", round(std_value, 4))
print("Flagged:", int(z_predictions.sum()))


# ------------------------------------------------------------
# 6. METHOD B: IQR
# Q1 - 1.5*IQR and Q3 + 1.5*IQR
# ------------------------------------------------------------

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

iqr_predictions = (
    (values < lower_bound) |
    (values > upper_bound)
).astype(int)

print("\nIQR")
print("Q1:", round(q1, 4))
print("Q3:", round(q3, 4))
print("IQR:", round(iqr, 4))
print("Lower bound:", round(lower_bound, 4))
print("Upper bound:", round(upper_bound, 4))
print("Flagged:", int(iqr_predictions.sum()))


# ------------------------------------------------------------
# 7. METHOD C: ISOLATION FOREST
# Five features, contamination 0.01, seed 42
# ------------------------------------------------------------

isolation_forest = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

if_predictions_raw = isolation_forest.fit_predict(
    X_imputed
)

if_predictions = (
    if_predictions_raw == -1
).astype(int)

print("\nISOLATION FOREST")
print("Contamination:", 0.01)
print("Flagged:", int(if_predictions.sum()))


# ------------------------------------------------------------
# 8. EVALUATE ALL THREE METHODS
# ------------------------------------------------------------

results = []

results.append(
    evaluate_method(
        "Z-Score",
        z_predictions
    )
)

results.append(
    evaluate_method(
        "IQR",
        iqr_predictions
    )
)

results.append(
    evaluate_method(
        "Isolation Forest",
        if_predictions
    )
)

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("ANOMALY DETECTION COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Precision": "{:.6f}".format,
            "Recall": "{:.6f}".format,
            "F1": "{:.6f}".format,
        }
    )
)


# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------

output = REPORTS / "partC_anomaly_comparison.csv"

results_df.to_csv(
    output,
    index=False
)

print("\nResults saved:", output)

print("\nTask 3 completed successfully.")
