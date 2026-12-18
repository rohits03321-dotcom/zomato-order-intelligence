import csv
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]

with open(base / "reports/partD_rag_answers.json", encoding="utf-8") as f:
    rag = json.load(f)

with open(base / "reports/partD_judge_scores.csv", encoding="utf-8-sig", newline="") as f:
    scores = list(csv.DictReader(f))

selected = [1, 2, 4, 5, 6, 8, 10, 16]

rag_by_q = {
    x["question_number"]: x
    for x in rag["results"]
    if x["type"] == "golden"
}

scores_by_q = {
    int(x["question_number"]): x
    for x in scores
}

rows = []

print("=" * 75)
print("PART D - HUMAN EVALUATION: 8 SELECTED ANSWERS")
print("=" * 75)

for qno in selected:
    item = rag_by_q[qno]
    judge = scores_by_q[qno]

    print(f"\nQ{qno}")
    print("Question:", item["question"])
    print("Expected policy:", item["expected_doc_id"])
    print("Retrieved policy:", item.get("doc_id"))
    print("Assistant answer:", item["answer"])
    print("Judge accuracy:", judge["accuracy_score"], "/ 5")
    print("-" * 75)

    rows.append({
        "question_number": qno,
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "retrieved_doc_id": item.get("doc_id", ""),
        "assistant_answer": item["answer"],
        "judge_accuracy": judge["accuracy_score"],
        "human_accuracy": "",
        "human_reason": ""
    })

output = base / "reports/partD_human_grading_template.csv"

with open(output, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output.relative_to(base))
print("Human grading template created successfully.")
