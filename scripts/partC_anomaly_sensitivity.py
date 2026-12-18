
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

# Load cleaned train and test data
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

orders = pd.concat([train, test], ignore_index=True)
orders = orders.drop_duplicates(subset="order_id").reset_index(drop=True)

# Ground truth
truth = pd.read_csv(DATA / "anomaly_truth.csv")
truth_ids = set(truth["order_id"])

y_true = orders["order_id"].isin(truth_ids).astype(int)

# Required five features
features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

X = orders[features].apply(pd.to_numeric, errors="coerce")

# Median imputation
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

print("=" * 65)
print("PART C - TASK 4: ISOLATION FOREST SENSITIVITY")
print("=" * 65)

print("Total cleaned orders:", len(orders))
print("Ground-truth anomalies:", int(y_true.sum()))

results = []

for contamination in [0.005, 0.01, 0.02]:

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )

    predictions = model.fit_predict(X_imputed)

    # Isolation Forest: -1 = anomaly, 1 = normal
    y_pred = (predictions == -1).astype(int)

    flagged = int(y_pred.sum())
    true_positives = int(((y_true == 1) & (y_pred == 1)).sum())

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    results.append({
        "Contamination": contamination,
        "Flagged_Count": flagged,
        "True_Positives": true_positives,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    })

    print("\nContamination:", contamination)
    print("Flagged:", flagged)
    print("True Positives:", true_positives)
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1:", round(f1, 6))

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("SENSITIVITY COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))

output_path = REPORTS / "partC_anomaly_sensitivity.csv"
results_df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("\nTask 4 completed successfully.")
