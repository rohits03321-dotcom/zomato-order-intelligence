
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FEATURES = 31
MINORITY_SHARE_MIN = 0.05


def check(name, passed, reason):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {reason}")
    return bool(passed)


def run_gates(force_failure=False):
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

    threshold_data = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(
            encoding="utf-8"
        )
    )
    threshold = float(threshold_data["threshold"])

    results = []

    print("\n========== RELEASE GATES ==========")

    # -------------------------------------------------
    # GATE 1: DATA QUALITY
    # -------------------------------------------------
    print("\n--- GATE 1: DATA QUALITY ---")

    X_train = train.drop(
        columns=["delivery_time_min", "cancelled"],
        errors="ignore"
    )

    feature_step = eta.named_steps["features"]
    preprocessor = eta.named_steps["preprocessor"]

    engineered = feature_step.transform(X_train)
    transformed = preprocessor.transform(engineered)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed)

    # Deliberate failure simulation: add a constant feature.
    if force_failure:
        transformed = np.column_stack(
            [transformed, np.ones(transformed.shape[0])]
        )

    missing_count = int(np.isnan(transformed).sum())
    feature_count = transformed.shape[1]
    constant_count = int(
        (np.nanstd(transformed, axis=0) == 0).sum()
    )

    labels = train["cancelled"].dropna()
    unique_labels = set(labels.unique())
    minority_share = labels.value_counts(normalize=True).min()

    results.append(check(
        "No missing values after preprocessing",
        missing_count == 0,
        f"Missing values = {missing_count}"
    ))

    results.append(check(
        "Expected feature count",
        feature_count == EXPECTED_FEATURES,
        f"Expected {EXPECTED_FEATURES}, found {feature_count}"
    ))

    results.append(check(
        "Binary cancellation target",
        unique_labels == {0, 1},
        f"Observed labels = {sorted(unique_labels)}"
    ))

    results.append(check(
        "No constant transformed feature",
        constant_count == 0,
        f"Constant features = {constant_count}"
    ))

    results.append(check(
        "Minimum minority class share",
        minority_share >= MINORITY_SHARE_MIN,
        (
            f"Minority share = {minority_share:.4%}; "
            f"minimum = {MINORITY_SHARE_MIN:.0%}"
        )
    ))

    print(
        "Note: The 5% minority-share threshold is a configurable "
        "guardrail relaxed for this rare-event dataset."
    )

    # -------------------------------------------------
    # GATE 2: MODEL PERFORMANCE
    # -------------------------------------------------
    print("\n--- GATE 2: MODEL PERFORMANCE ---")

    eta_test = test.dropna(subset=["delivery_time_min"]).copy()
    eta_predictions = eta.predict(eta_test)

    eta_rmse = np.sqrt(mean_squared_error(
        eta_test["delivery_time_min"],
        eta_predictions
    ))

    baseline_value = train["delivery_time_min"].mean()
    baseline_predictions = np.full(
        len(eta_test), baseline_value
    )

    baseline_rmse = np.sqrt(mean_squared_error(
        eta_test["delivery_time_min"],
        baseline_predictions
    ))

    max_allowed_rmse = baseline_rmse * 0.70

    results.append(check(
        "ETA RMSE improves baseline by at least 30%",
        eta_rmse <= max_allowed_rmse,
        (
            f"Model RMSE = {eta_rmse:.4f}; "
            f"maximum allowed = {max_allowed_rmse:.4f}"
        )
    ))

    cancel_test = test.dropna(subset=["cancelled"]).copy()
    cancel_probabilities = cancel.predict_proba(cancel_test)[:, 1]

    positive_rate = cancel_test["cancelled"].mean()
    pr_auc = average_precision_score(
        cancel_test["cancelled"],
        cancel_probabilities
    )

    results.append(check(
        "Cancellation PR-AUC at least twice positive rate",
        pr_auc >= 2 * positive_rate,
        (
            f"PR-AUC = {pr_auc:.4f}; "
            f"minimum = {2 * positive_rate:.4f}"
        )
    ))

    results.append(check(
        "Cancellation probabilities are finite",
        bool(np.isfinite(cancel_probabilities).all()),
        "All predicted probabilities checked"
    ))

    # -------------------------------------------------
    # GATE 3: OUTPUT VALIDATION
    # -------------------------------------------------
    print("\n--- GATE 3: OUTPUT VALIDATION ---")

    cancel_predictions = (
        cancel_probabilities >= threshold
    ).astype(int)

    results.append(check(
        "Cancellation output labels are binary",
        set(np.unique(cancel_predictions)).issubset({0, 1}),
        f"Observed labels = {sorted(np.unique(cancel_predictions))}"
    ))

    results.append(check(
        "ETA predictions are positive",
        bool(np.isfinite(eta_predictions).all())
        and bool((eta_predictions > 0).all()),
        (
            f"Minimum predicted ETA = "
            f"{eta_predictions.min():.4f}"
        )
    ))

    # -------------------------------------------------
    # FINAL RESULT
    # -------------------------------------------------
    failed = len(results) - sum(results)

    print("\n========== FINAL RESULT ==========")
    print(f"Total checks: {len(results)}")
    print(f"Passed: {sum(results)}")
    print(f"Failed: {failed}")

    if failed:
        print("RELEASE GATE: FAILED")
        return 1

    print("RELEASE GATE: PASSED")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-failure",
        action="store_true",
        help="Simulate a constant-feature data quality failure"
    )
    args = parser.parse_args()

    sys.exit(run_gates(force_failure=args.force_failure))
