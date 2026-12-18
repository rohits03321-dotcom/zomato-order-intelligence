
# ============================================================
# PART C - TASK 2: SEGMENT PROFILES AND PCA
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


# ------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

customers = pd.read_csv(ROOT / "data" / "customers.csv")

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

CHOSEN_K = 3


# ------------------------------------------------------------
# 2. STANDARDISE FEATURES AND FIT K-MEANS
# ------------------------------------------------------------

X = customers[FEATURES].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=CHOSEN_K,
    init="k-means++",
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X_scaled)

customers["segment"] = labels


# ------------------------------------------------------------
# 3. SEGMENT PROFILES
# Original unscaled feature means
# ------------------------------------------------------------

profile = (
    customers
    .groupby("segment")
    .agg(
        customer_count=("customer_id", "count"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    )
    .reset_index()
)

profile["customer_percentage"] = (
    profile["customer_count"] / len(customers) * 100
)

print("=" * 70)
print("PART C - TASK 2: SEGMENT PROFILES")
print("=" * 70)

print("\nSEGMENT PROFILE TABLE")

print(
    profile.to_string(
        index=False,
        formatters={
            "monthly_orders": "{:.3f}".format,
            "avg_order_value_inr": "{:.2f}".format,
            "promo_share": "{:.4f}".format,
            "late_night_share": "{:.4f}".format,
            "customer_percentage": "{:.2f}%".format,
        }
    )
)

profile.to_csv(
    REPORT_DIR / "partC_segment_profiles.csv",
    index=False
)


# ------------------------------------------------------------
# 4. PCA ON FOUR STANDARDISED FEATURES
# ------------------------------------------------------------

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

pca_table = pd.DataFrame({
    "Component": [
        f"PC{i}" for i in range(1, len(explained) + 1)
    ],
    "Explained_Variance_Ratio": explained,
    "Cumulative_Explained_Variance": cumulative
})

components_95 = np.argmax(cumulative >= 0.95) + 1

print("\n" + "=" * 70)
print("PCA EXPLAINED VARIANCE")
print("=" * 70)

print(
    pca_table.to_string(
        index=False,
        formatters={
            "Explained_Variance_Ratio": "{:.8f}".format,
            "Cumulative_Explained_Variance": "{:.8f}".format,
        }
    )
)

print("\nTotal explained variance:", explained.sum())
print("Components needed for 95% variance:", components_95)

pca_table.to_csv(
    REPORT_DIR / "partC_pca_variance.csv",
    index=False
)


# ------------------------------------------------------------
# 5. TWO-DIMENSIONAL PCA COORDINATES OF CLUSTER CENTROIDS
# ------------------------------------------------------------

centroid_coordinates = pca.transform(kmeans.cluster_centers_)

centroid_table = pd.DataFrame({
    "segment": range(CHOSEN_K),
    "PC1": centroid_coordinates[:, 0],
    "PC2": centroid_coordinates[:, 1]
})

print("\n" + "=" * 70)
print("PCA CLUSTER CENTROID COORDINATES")
print("=" * 70)

print(
    centroid_table.to_string(
        index=False,
        formatters={
            "PC1": "{:.6f}".format,
            "PC2": "{:.6f}".format,
        }
    )
)

centroid_table.to_csv(
    REPORT_DIR / "partC_pca_centroids.csv",
    index=False
)


# ------------------------------------------------------------
# 6. VALIDATION
# ------------------------------------------------------------

assert profile["customer_count"].sum() == len(customers)

assert abs(explained.sum() - 1.0) < 1e-6

assert len(centroid_table) == CHOSEN_K

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

print("Total customers profiled:", profile["customer_count"].sum())
print("Number of segments:", len(profile))
print("PCA variance sums to 1:", abs(explained.sum() - 1.0) < 1e-6)
print("95% components:", components_95)

print("\nAll Task 2 calculations completed successfully.")
