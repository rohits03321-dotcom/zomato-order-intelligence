
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app

LOG_PATH = ROOT / "logs" / "predictions.jsonl"

def read_logs():
    if not LOG_PATH.exists():
        return []

    records = []
    with LOG_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records

def percentile_report(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None

    return {
        "P50": round(float(np.percentile(values, 50)), 3),
        "P95": round(float(np.percentile(values, 95)), 3),
        "P99": round(float(np.percentile(values, 99)), 3),
    }

def main():
    required = [
        "restaurant_id", "order_ts", "city", "items",
        "order_value_inr", "distance_km", "prep_time_min",
        "rider_load", "weather", "payment_mode", "promo_used"
    ]

    test = pd.read_csv(ROOT / "data" / "test.csv")
    rows = test.dropna(subset=required).head(200).copy()

    assert len(rows) == 200, "Need at least 200 complete test rows"

    # Preserve the existing log history.
    old_records = read_logs()
    old_count = len(old_records)

    attempted = 0
    errors = 0
    endpoint_counts = {
        "/predict/eta": 0,
        "/predict/cancel-risk": 0
    }

    print("Starting 200 simulated prediction requests...")

    with TestClient(app) as client:
        for i, (_, row) in enumerate(rows.iterrows()):
            payload = json.loads(row.to_json())

            if i % 2 == 0:
                endpoint = "/predict/eta"
            else:
                endpoint = "/predict/cancel-risk"

            attempted += 1
            endpoint_counts[endpoint] += 1

            try:
                response = client.post(endpoint, json=payload)

                if response.status_code != 200:
                    errors += 1
                    print(
                        f"Request {i + 1} failed: "
                        f"HTTP {response.status_code}"
                    )

            except Exception as exc:
                errors += 1
                print(f"Request {i + 1} error: {exc}")

    # Only records generated during this simulation.
    all_records = read_logs()
    new_records = all_records[old_count:]

    prediction_records = [
        r for r in new_records
        if r.get("endpoint") in endpoint_counts
    ]

    latency_values = [
        r["latency_ms"]
        for r in prediction_records
        if isinstance(r.get("latency_ms"), (int, float))
    ]

    # Last 100 cancellation-risk records in the complete log.
    cancel_records = [
        r for r in all_records
        if r.get("endpoint") == "/predict/cancel-risk"
    ][-100:]

    flagged_count = sum(
        int(r.get("prediction", {}).get("flag", 0))
        for r in cancel_records
    )

    flagged_share = (
        flagged_count / len(cancel_records)
        if cancel_records else 0
    )

    latency = percentile_report(latency_values)

    print("\n========== MONITORING SUMMARY ==========")
    print("Prediction requests attempted:", attempted)
    print("Successful prediction log records:", len(prediction_records))
    print("HTTP / request errors:", errors)
    print("Endpoint counts:", endpoint_counts)

    print("\nLast 100 cancellation predictions:")
    print("Records:", len(cancel_records))
    print("Flagged:", flagged_count)
    print("Flagged share:", round(flagged_share, 4))

    print("\nPrediction latency (milliseconds):")
    print("P50:", latency["P50"] if latency else "N/A")
    print("P95:", latency["P95"] if latency else "N/A")
    print("P99:", latency["P99"] if latency else "N/A")

    print("\n========== PRIVACY CHECK ==========")
    has_raw_fields = any(
        "request" in r or "body" in r
        or "customer_id" in r or "order_id" in r
        for r in prediction_records
    )
    print("Raw request / customer identifiers logged:", has_raw_fields)

    print("\n========== 20 SANITIZED SAMPLE LOGS ==========")
    for record in prediction_records[-20:]:
        print(json.dumps(record, ensure_ascii=False))

    print("\n========== FINAL CHECK ==========")
    passed = (
        attempted == 200
        and len(prediction_records) == 200
        and len(latency_values) == 200
        and not has_raw_fields
    )

    print("200-request monitoring test:", "PASS" if passed else "FAIL")

    if not passed or errors:
        print("Monitoring verification requires investigation.")
        return 1

    print("ALL MONITORING CHECKS PASSED")
    return 0

if __name__ == "__main__":
    sys.exit(main())