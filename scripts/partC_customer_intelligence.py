
# ============================================================
# PART C - TASK 1: CUSTOMER SEGMENTATION
# K-Means + WCSS + Dunn Index
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

# ------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "customers.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

# ------------------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# ------------------------------------------------------------

customers = pd.read_csv(DATA_PATH)

print("=" * 65)
print("PART C - TASK 1: CUSTOMER SEGMENTATION")
print("=" * 65)

print("\nDataset shape:", customers.shape)

assert all(col in customers.columns for col in FEATURES), (
    "Required behavioural columns are missing."
)

X = customers[FEATURES].copy()

assert X.isnull().sum().sum() == 0, (
    "Missing values found in behavioural features."
)

assert np.isfinite(X.to_numpy()).all(), (
    "Non-finite values found."
)

print("Customers:", len(customers))
print("Behavioural features:", FEATURES)

# ------------------------------------------------------------
# 3. STANDARDISE FEATURES
# ------------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardisation completed.")
print("Scaled data shape:", X_scaled.shape)

print(
    "Feature means after scaling:",
    np.round(X_scaled.mean(axis=0), 6)
)

print(
    "Feature standard deviations:",
    np.round(X_scaled.std(axis=0), 6)
)

# ------------------------------------------------------------
# 4. PAIRWISE DISTANCE MATRIX
# Used for Dunn Index calculation
# ------------------------------------------------------------

distance_matrix = pairwise_distances(
    X_scaled,
    metric="euclidean"
)

# ------------------------------------------------------------
# 5. DUNN INDEX FUNCTION
# Dunn = minimum inter-cluster distance /
#        maximum intra-cluster distance
# ------------------------------------------------------------

def calculate_dunn_index(labels, distance_matrix):

    unique_clusters = np.unique(labels)

    minimum_intercluster_distance = np.inf
    maximum_intracluster_distance = 0.0

    cluster_indices = {
        cluster: np.where(labels == cluster)[0]
        for cluster in unique_clusters
    }

    # Maximum distance within any one cluster
    for cluster in unique_clusters:

        indices = cluster_indices[cluster]

        if len(indices) > 1:

            within_distances = distance_matrix[
                np.ix_(indices, indices)
            ]

            cluster_diameter = np.max(within_distances)

            maximum_intracluster_distance = max(
                maximum_intracluster_distance,
                cluster_diameter
            )

    # Minimum distance between any two different clusters
    for i, cluster_a in enumerate(unique_clusters):

        for cluster_b in unique_clusters[i + 1:]:

            indices_a = cluster_indices[cluster_a]
            indices_b = cluster_indices[cluster_b]

            between_distances = distance_matrix[
                np.ix_(indices_a, indices_b)
            ]

            minimum_distance = np.min(between_distances)

            minimum_intercluster_distance = min(
                minimum_intercluster_distance,
                minimum_distance
            )

    if maximum_intracluster_distance == 0:
        return np.nan

    return (
        minimum_intercluster_distance
        / maximum_intracluster_distance
    )

# ------------------------------------------------------------
# 6. K-MEANS FOR K = 2 TO 7
# ------------------------------------------------------------

results = []

models = {}

for k in range(2, 8):

    print(f"\nRunning K-Means for K = {k}...")

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    wcss = kmeans.inertia_

    dunn_index = calculate_dunn_index(
        labels,
        distance_matrix
    )

    models[k] = kmeans

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index
    })

    print("WCSS:", round(wcss, 4))
    print("Dunn Index:", round(dunn_index, 6))

# ------------------------------------------------------------
# 7. RESULTS TABLE
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("K-MEANS COMPARISON TABLE")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "WCSS": "{:.4f}".format,
            "Dunn_Index": "{:.6f}".format
        }
    )
)

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------

output_path = REPORT_DIR / "partC_kmeans_metrics.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

print("\nTask 1 metric calculation completed.")