import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import csv
import json
import statistics

from app.judge import judge_answer

BASE = Path(__file__).resolve().parents[1]

RAG_FILE = BASE / "reports" / "partD_rag_answers.json"
RETRIEVAL_FILE = BASE / "reports" / "partD_retrieval_comparison.csv"

SCORES_FILE = BASE / "reports" / "partD_judge_scores.csv"
FAILURE_FILE = BASE / "reports" / "partD_component_failure_table.csv"
SUMMARY_FILE = BASE / "reports" / "partD_judge_summary.json"


# --------------------------------------------------
# 1. Load evaluation data
# --------------------------------------------------

with open(RAG_FILE, encoding="utf-8") as f:
    rag_data = json.load(f)

with open(RETRIEVAL_FILE, encoding="utf-8", newline="") as f:
    retrieval_rows = list(csv.DictReader(f))

retrieval_by_question = {
    int(row["question_number"]): row
    for row in retrieval_rows
}

golden_results = [
    item for item in rag_data["results"]
    if item["type"] == "golden"
]

assert len(golden_results) == 16, "Expected exactly 16 golden answers."
assert len(retrieval_rows) == 16, "Expected exactly 16 retrieval rows."


# --------------------------------------------------
# 2. Run deterministic judge
# --------------------------------------------------

score_rows = []
failure_rows = []

dimensions = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]

for item in golden_results:
    qno = int(item["question_number"])

    assert qno in retrieval_by_question, (
        f"Missing retrieval result for question {qno}"
    )

    retrieval = retrieval_by_question[qno]

    assert item["expected_doc_id"] == retrieval["expected_doc_id"], (
        f"Expected policy mismatch for question {qno}"
    )

    scores = judge_answer(
        question=item["question"],
        context=item["context"],
        answer=item["answer"],
        expected_doc_id=item["expected_doc_id"]
    )

    row = {
        "question_number": qno,
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "retrieved_doc_id": item.get("doc_id", ""),
        "threshold": item["threshold"],
        "similarity": round(item["similarity"], 4),
        "accepted": item["accepted"]
    }

    for dimension in dimensions:
        row[f"{dimension}_score"] = scores[dimension]["score"]
        row[f"{dimension}_reason"] = scores[dimension]["reason"]

    score_rows.append(row)

    failure_rows.append({
        "question_number": qno,
        "expected_doc_id": item["expected_doc_id"],
        "retrieved_doc_id": item.get("doc_id", ""),
        "hybrid_hit_at_3": int(retrieval["hybrid_hit_at_3"]),
        "threshold_accepted": item["accepted"],
        "judge_accuracy": scores["accuracy"]["score"]
    })


# --------------------------------------------------
# 3. Calculate mean scores
# --------------------------------------------------

means = {
    dimension: round(
        statistics.mean(row[f"{dimension}_score"] for row in score_rows),
        3
    )
    for dimension in dimensions
}


# --------------------------------------------------
# 4. Save detailed judge scores
# --------------------------------------------------

with open(SCORES_FILE, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=score_rows[0].keys())
    writer.writeheader()
    writer.writerows(score_rows)


# --------------------------------------------------
# 5. Save component-wise failure table
# --------------------------------------------------

with open(FAILURE_FILE, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=failure_rows[0].keys())
    writer.writeheader()
    writer.writerows(failure_rows)


# --------------------------------------------------
# 6. Save summary
# --------------------------------------------------

summary = {
    "judge_method": "Deterministic rule-based overlap and policy-ID stub",
    "total_golden_questions": len(score_rows),
    "selected_threshold": rag_data["selected_threshold"],
    "mean_scores": means,
    "hybrid_retrieval_hit_at_3": round(
        sum(row["hybrid_hit_at_3"] for row in failure_rows)
        / len(failure_rows),
        4
    ),
    "threshold_accepted_count": sum(
        row["threshold_accepted"] for row in failure_rows
    ),
    "correct_policy_top1_count": sum(
        row["accuracy_score"] == 5 for row in score_rows
    )
}

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)


# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

print("=" * 65)
print("PART D - TASK 6: JUDGE EVALUATION")
print("=" * 65)

print("\nJudge method:", summary["judge_method"])
print("Golden questions:", summary["total_golden_questions"])
print("Selected threshold:", summary["selected_threshold"])

print("\nMEAN JUDGE SCORES")
for dimension, score in means.items():
    print(f"{dimension.capitalize():15s}: {score}/5")

print("\nCOMPONENT-WISE RESULTS")
print("Hybrid Hit Rate@3:",
      f'{summary["hybrid_retrieval_hit_at_3"] * 100:.2f}%')

print("Threshold accepted:",
      f'{summary["threshold_accepted_count"]}/16')

print("Correct policy retrieved at top-1:",
      f'{summary["correct_policy_top1_count"]}/16')

print("\nFAILURE TABLE")
print(
    f'{"Q":<4} {"Expected":<13} {"Retrieved":<13} '
    f'{"Hit@3":<7} {"Accepted":<10} {"Accuracy":<9}'
)

for row in failure_rows:
    print(
        f'{row["question_number"]:<4} '
        f'{row["expected_doc_id"]:<13} '
        f'{row["retrieved_doc_id"]:<13} '
        f'{row["hybrid_hit_at_3"]:<7} '
        f'{str(row["threshold_accepted"]):<10} '
        f'{next(x["accuracy_score"] for x in score_rows if x["question_number"] == row["question_number"]):<9}'
    )

print("\nSaved:")
print(SCORES_FILE.relative_to(BASE))
print(FAILURE_FILE.relative_to(BASE))
print(SUMMARY_FILE.relative_to(BASE))

print("\nJUDGE EVALUATION COMPLETE")
