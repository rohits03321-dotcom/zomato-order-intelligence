from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

DISCRETE_FEATURES = {"items", "promo_used"}
CATEGORICAL_FEATURES = ["weather"]

RANDOM_STATE = 42
EPSILON = 1e-4


def psi_from_counts(reference_counts, current_counts):
    """Calculate PSI from aligned category/bin counts."""
    reference = np.asarray(reference_counts, dtype=float)
    current = np.asarray(current_counts, dtype=float)

    reference_share = reference / reference.sum()
    current_share = current / current.sum()

    reference_share = np.clip(reference_share, EPSILON, None)
    current_share = np.clip(current_share, EPSILON, None)

    return float(
        np.sum(
            (current_share - reference_share)
            * np.log(current_share / reference_share)
        )
    )


def numeric_psi(reference, current, feature):
    """Use reference quantile bins; keep missing values as a separate bin."""
    ref = pd.to_numeric(reference, errors="coerce")
    cur = pd.to_numeric(current, errors="coerce")

    if feature in DISCRETE_FEATURES:
        categories = sorted(
            set(ref.dropna().unique()).union(set(cur.dropna().unique()))
        )
        ref_counts = [(ref == value).sum() for value in categories]
        cur_counts = [(cur == value).sum() for value in categories]

        ref_counts.append(ref.isna().sum())
        cur_counts.append(cur.isna().sum())

        return psi_from_counts(ref_counts, cur_counts)

    ref_nonmissing = ref.dropna()

    quantiles = np.linspace(0, 1, 11)
    edges = np.unique(ref_nonmissing.quantile(quantiles).to_numpy())

    if len(edges) < 2:
        ref_counts = [ref.notna().sum(), ref.isna().sum()]
        cur_counts = [cur.notna().sum(), cur.isna().sum()]
        return psi_from_counts(ref_counts, cur_counts)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_bins = pd.cut(ref, bins=edges, include_lowest=True)
    cur_bins = pd.cut(cur, bins=edges, include_lowest=True)

    bin_count = len(edges) - 1
    ref_counts = (
        ref_bins.value_counts(sort=False).to_numpy().tolist()
        + [int(ref.isna().sum())]
    )
    cur_counts = (
        cur_bins.value_counts(sort=False).to_numpy().tolist()
        + [int(cur.isna().sum())]
    )

    return psi_from_counts(ref_counts, cur_counts)


def categorical_psi(reference, current):
    """Calculate categorical PSI, including missing values."""
    ref = reference.astype("object").where(reference.notna(), "__MISSING__")
    cur = current.astype("object").where(current.notna(), "__MISSING__")

    categories = sorted(set(ref.unique()).union(set(cur.unique())))

    ref_counts = [(ref == value).sum() for value in categories]
    cur_counts = [(cur == value).sum() for value in categories]

    return psi_from_counts(ref_counts, cur_counts)


def interpret_psi(value):
    if value < 0.1:
        return "No significant drift"
    if value < 0.2:
        return "Moderate drift - monitor"
    return "Significant drift"


def compare_datasets(reference, current, comparison_name):
    rows = []

    for feature in NUMERIC_FEATURES:
        ref = pd.to_numeric(reference[feature], errors="coerce")
        cur = pd.to_numeric(current[feature], errors="coerce")

        ks_result = ks_2samp(
            ref.dropna(),
            cur.dropna(),
            alternative="two-sided",
            method="auto",
        )

        psi_value = numeric_psi(ref, cur, feature)

        rows.append({
            "comparison": comparison_name,
            "feature": feature,
            "KS statistic": float(ks_result.statistic),
            "KS p-value": float(ks_result.pvalue),
            "PSI": psi_value,
            "interpretation": interpret_psi(psi_value),
        })

    for feature in CATEGORICAL_FEATURES:
        psi_value = categorical_psi(
            reference[feature],
            current[feature],
        )

        rows.append({
            "comparison": comparison_name,
            "feature": feature,
            "KS statistic": np.nan,
            "KS p-value": np.nan,
            "PSI": psi_value,
            "interpretation": interpret_psi(psi_value),
        })

    return pd.DataFrame(rows)


def main():
    train_path = ROOT / "data" / "train.csv"
    test_path = ROOT / "data" / "test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    missing_columns = [
        column for column in required
        if column not in train.columns or column not in test.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Normal comparison: training reference vs untouched test data.
    normal_results = compare_datasets(
        train,
        test,
        "Train vs Test (normal)",
    )

    # Create a reproducible artificial drift scenario.
    shifted = test.copy()
    rng = np.random.default_rng(RANDOM_STATE)

    # Increase all observed distance values by 4 km.
    distance_mask = shifted["distance_km"].notna()
    shifted.loc[distance_mask, "distance_km"] += 4.0

    # Change 25% of test rows to heavy_rain.
    selected_indices = rng.choice(
        shifted.index.to_numpy(),
        size=int(round(0.25 * len(shifted))),
        replace=False,
    )
    shifted.loc[selected_indices, "weather"] = "heavy_rain"

    shifted_results = compare_datasets(
        train,
        shifted,
        "Train vs Test (artificial drift)",
    )

    results = pd.concat(
        [normal_results, shifted_results],
        ignore_index=True,
    )

    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "partE_drift_detection.md"

    lines = [
        "# Part E - Drift Detection",
        "",
        "## Method",
        "",
        "- Training data is the reference distribution.",
        "- Numeric features use a two-sample KS test and PSI.",
        "- PSI uses 10 reference quantile bins for continuous features.",
        "- Missing numeric values are retained as a separate PSI bin.",
        "- Discrete features use category-based PSI.",
        "- Weather uses categorical PSI, including missing values.",
        "- PSI interpretation: below 0.1 = no significant drift; "
        "0.1 to below 0.2 = moderate drift; 0.2 or above = significant drift.",
        "",
        "## Normal comparison: Train vs Test",
        "",
        normal_results.to_string(index=False),
        "",
        "## Artificial drift comparison",
        "",
        "- Added 4 km to every non-missing test distance.",
        f"- Set weather to heavy_rain for {len(selected_indices)} "
        f"of {len(shifted)} test rows (25% selection, seed {RANDOM_STATE}).",
        "",
        shifted_results.to_string(index=False),
        "",
        "## Interpretation",
        "",
        "The normal comparison estimates distribution differences between "
        "the training and held-out test samples. The artificial comparison "
        "checks whether the monitoring method detects deliberately introduced "
        "changes in distance and weather.",
        "",
        "KS p-values are sensitive to sample size and should be interpreted "
        "alongside the KS statistic and PSI rather than used alone.",
        "",
        "## Retraining rule",
        "",
        "Investigate and monitor a feature when PSI reaches 0.1 or higher. "
        "Consider retraining only after significant drift (PSI at least 0.2) "
        "is sustained and confirmed with data-quality checks and model "
        "performance or business-impact evidence; validate the candidate "
        "model before deployment.",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n========== NORMAL DRIFT RESULTS ==========")
    print(normal_results.round(6).to_string(index=False))

    print("\n========== ARTIFICIAL DRIFT RESULTS ==========")
    print(shifted_results.round(6).to_string(index=False))

    print(f"\nReport saved: {report_path}")

    # Basic validation that the deliberate shifts are detected.
    shifted_by_feature = shifted_results.set_index("feature")

    distance_psi = shifted_by_feature.loc["distance_km", "PSI"]
    weather_psi = shifted_by_feature.loc["weather", "PSI"]

    if distance_psi < 0.2:
        raise AssertionError(
            f"Artificial distance drift was not significant: PSI={distance_psi:.4f}"
        )

    if weather_psi < 0.2:
        raise AssertionError(
            f"Artificial weather drift was not significant: PSI={weather_psi:.4f}"
        )

    print("\nArtificial distance drift detected: PASS")
    print("Artificial weather drift detected: PASS")
    print("DRIFT DETECTION CHECKS PASSED")


if __name__ == "__main__":
    main()
