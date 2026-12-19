from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


def safe_divide(a, b):
    return float(a / b) if b else np.nan


def main():
    test = pd.read_csv(ROOT / "data" / "test.csv")

    model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

    with open(ROOT / "models" / "cancel_threshold.json", encoding="utf-8") as f:
        threshold_config = json.load(f)

    threshold = float(threshold_config["threshold"])

    # Keep the actual target separately.
    y_true = test["cancelled"].astype(int).to_numpy()

    # Match the saved model's original input columns.
    X_test = test.drop(columns=["cancelled"])

    probabilities = model.predict_proba(X_test)[:, 1]
    y_pred = (probabilities >= threshold).astype(int)

    evaluation = test[["city"]].copy()
    evaluation["actual"] = y_true
    evaluation["predicted"] = y_pred

    rows = []

    for city, group in evaluation.groupby("city", dropna=False):
        actual = group["actual"].to_numpy()
        predicted = group["predicted"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        n = len(group)
        positives = int((actual == 1).sum())

        rows.append({
            "city": str(city),
            "orders": n,
            "actual_cancellations": positives,
            "flagged_orders": int(predicted.sum()),
            "selection_rate": safe_divide(predicted.sum(), n),
            "TPR": safe_divide(tp, tp + fn),
            "FPR": safe_divide(fp, fp + tn),
            "precision": safe_divide(tp, tp + fp),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })

    results = pd.DataFrame(rows).sort_values("city")

    valid_selection = results["selection_rate"].dropna()
    valid_tpr = results["TPR"].dropna()

    dp_difference = (
        float(valid_selection.max() - valid_selection.min())
        if len(valid_selection) else np.nan
    )

    eo_difference = (
        float(valid_tpr.max() - valid_tpr.min())
        if len(valid_tpr) else np.nan
    )

    selection_ratio = (
        float(valid_selection.min() / valid_selection.max())
        if len(valid_selection) and valid_selection.max() > 0
        else np.nan
    )

    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "partE_fairness_by_city.csv"
    report_path = output_dir / "partE_fairness_audit.md"

    results.to_csv(csv_path, index=False)

    report = [
        "# Part E - Fairness Audit",
        "",
        "## Evaluation setup",
        "",
        f"- Evaluation dataset: held-out test set ({len(test)} orders).",
        f"- Model: saved Logistic Regression cancellation pipeline.",
        f"- Classification threshold: {threshold:.2f}.",
        "- Grouping attribute: city.",
        "- Positive outcome: actual order cancellation.",
        "- Selection: model flags an order for cancellation-risk review.",
        "",
        "## City-wise metrics",
        "",
        results.round(6).to_string(index=False),
        "",
        "## Group fairness comparisons",
        "",
        f"- Demographic parity difference (max - min selection rate): {dp_difference:.6f}",
        f"- Equal opportunity difference (max - min TPR): {eo_difference:.6f}",
        f"- Selection ratio (minimum / maximum selection rate): {selection_ratio:.6f}",
        "",
        "## Interpretation and limitations",
        "",
        "Selection rate measures the share of orders flagged for review. "
        "TPR measures the share of actual cancellations correctly flagged. "
        "FPR measures the share of non-cancelled orders incorrectly flagged. "
        "Precision measures how many flagged orders actually cancel.",
        "",
        "Demographic parity difference compares selection rates across cities. "
        "Equal opportunity difference compares true positive rates. "
        "These are descriptive group-level diagnostics, not proof of unfairness "
        "or fairness.",
        "",
        "City groups may differ in sample size and number of actual cancellations. "
        "TPR and precision can therefore be unstable for groups with few positive "
        "or flagged cases. NaN values indicate a metric whose denominator is zero.",
        "",
        "City is used for auditing only. This audit does not change model "
        "predictions, thresholds, or customer treatment.",
        "",
        "## Recommended safeguards",
        "",
        "Review group metrics periodically, investigate material and persistent "
        "gaps, and examine data quality and operational causes before taking "
        "corrective action. Do not automatically deny, cancel, or penalize an "
        "order based only on a model flag. Keep a human review path available.",
        "",
    ]

    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n========== CITY-WISE FAIRNESS RESULTS ==========")
    print(results.round(6).to_string(index=False))

    print("\n========== GROUP FAIRNESS METRICS ==========")
    print(f"Demographic parity difference: {dp_difference:.6f}")
    print(f"Equal opportunity difference: {eo_difference:.6f}")
    print(f"Selection ratio: {selection_ratio:.6f}")

    print("\nSaved:", csv_path)
    print("Saved:", report_path)

    print("\nFAIRNESS AUDIT COMPLETED")


if __name__ == "__main__":
    main()
