import csv
import json
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

ratings = {
    1: 1,
    2: 5,
    4: 3,
    5: 5,
    6: 1,
    8: 1,
    10: 1,
    16: 1,
}

template = BASE / "reports" / "partD_human_grading_template.csv"
output = BASE / "reports" / "partD_human_grading_results.csv"
summary_output = BASE / "reports" / "partD_human_evaluation_summary.json"

with template.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 8, f"Expected 8 rows, found {len(rows)}"

differences = []

for row in rows:
    q = int(row["question_number"])
    human = ratings[q]
    judge = float(row["judge_accuracy"])

    row["human_accuracy"] = human
    row["absolute_difference"] = abs(human - judge)
    differences.append(row["absolute_difference"])

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

mae = statistics.mean(differences)
within_one = sum(diff <= 1 for diff in differences) / len(differences)

summary = {
    "human_evaluated_questions": len(rows),
    "mean_absolute_error": round(mae, 4),
    "within_one_point_count": sum(diff <= 1 for diff in differences),
    "within_one_point_percentage": round(within_one * 100, 2),
    "human_ratings": ratings,
}

with summary_output.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("=" * 60)
print("PART D - HUMAN EVALUATION COMPLETE")
print("=" * 60)
print(f"Questions evaluated: {len(rows)}")
print(f"Mean Absolute Error: {mae:.4f}")
print(f"Within one point: {within_one * 100:.2f}%")
print("\nSaved:")
print(output)
print(summary_output)
print("\nQUESTION-WISE COMPARISON")
for row in rows:
    print(
        f"Q{row['question_number']}: "
        f"Human={row['human_accuracy']}, "
        f"Judge={row['judge_accuracy']}, "
        f"Difference={row['absolute_difference']}"
    )
