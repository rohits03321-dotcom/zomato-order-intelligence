import sys
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.triage import classify_ticket, CATEGORIES

PROMPT_DIR = BASE / "prompts"
REPORT_DIR = BASE / "reports"
REPORT_DIR.mkdir(exist_ok=True)

zero_prompt = (PROMPT_DIR / "triage_zero_shot.txt").read_text(encoding="utf-8-sig")
few_prompt = (PROMPT_DIR / "triage_few_shot.txt").read_text(encoding="utf-8-sig")

tickets = pd.read_csv(BASE / "data" / "tickets.csv")
sample = tickets.sample(100, random_state=42).copy()

# Validate that at least 11 distinct unused texts remain per category.
print("UNUSED DISTINCT TEXT VALIDATION")
for category in CATEGORIES:
    all_texts = set(
        tickets.loc[tickets["category"] == category, "text"].astype(str)
    )
    eval_texts = set(
        sample.loc[sample["category"] == category, "text"].astype(str)
    )
    unused = all_texts - eval_texts
    print(f"{category}: {len(unused)} unused distinct texts")
    assert len(unused) >= 11, f"Not enough unused examples for {category}"

# Validate the six few-shot examples are not in the evaluation sample.
few_examples = [
    "how do I get a refund for cancelled order very disappointed",
    "received a different dish",
    "money was deducted but order failed this is the third time",
    "want to delete my account please help",
    "food arrived after an hour this is the third time",
    "biryani tasted bad and smelled off please help",
]

evaluation_texts = set(sample["text"].astype(str))
assert not evaluation_texts.intersection(few_examples), (
    "Few-shot examples overlap with evaluation sample"
)
print("\nFew-shot example overlap check: PASSED")

def evaluate(prompt_name, prompt):
    y_true = sample["category"].tolist()
    predictions = []
    invalid = 0

    for ticket in sample["text"].astype(str):
        raw = classify_ticket(ticket, prompt)
        try:
            parsed = json.loads(raw)
            prediction = parsed.get("category")
            if set(parsed.keys()) != {"category"} or prediction not in CATEGORIES:
                raise ValueError("Invalid output format or category")
        except (json.JSONDecodeError, AttributeError, ValueError, TypeError):
            prediction = "INVALID"
            invalid += 1

        predictions.append(prediction)

    valid_predictions = [
        p if p in CATEGORIES else "__INVALID__"
        for p in predictions
    ]

    accuracy = accuracy_score(y_true, predictions)
    invalid_rate = invalid / len(sample)

    precision, recall, _, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=CATEGORIES,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        valid_predictions,
        labels=CATEGORIES + ["__INVALID__"],
    )

    print("\n" + "=" * 65)
    print(f"{prompt_name.upper()} RESULTS")
    print("=" * 65)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Invalid output rate: {invalid_rate:.4f} ({invalid_rate * 100:.2f}%)")

    print("\nPER-CLASS METRICS")
    for i, category in enumerate(CATEGORIES):
        print(
            f"{category:18s} "
            f"Precision={precision[i]:.4f} "
            f"Recall={recall[i]:.4f} "
            f"Support={support[i]}"
        )

    print("\nCONFUSION MATRIX")
    print("Rows = Actual, Columns = Predicted")
    print("Labels:", CATEGORIES + ["INVALID"])
    print(matrix)

    return {
        "prompt": prompt_name,
        "accuracy": round(accuracy, 4),
        "invalid_output_rate": round(invalid_rate, 4),
        "precision": {
            c: round(float(precision[i]), 4)
            for i, c in enumerate(CATEGORIES)
        },
        "recall": {
            c: round(float(recall[i]), 4)
            for i, c in enumerate(CATEGORIES)
        },
        "confusion_matrix": matrix.tolist(),
        "labels": CATEGORIES + ["INVALID"],
    }

zero_results = evaluate("Zero-shot", zero_prompt)
few_results = evaluate("Few-shot", few_prompt)

summary = {
    "evaluation_sample_size": len(sample),
    "sampling": "tickets.sample(100, random_state=42)",
    "classifier_method": "Deterministic rule-based classifier",
    "note": (
        "The classifier does not perform LLM inference and does not "
        "interpret prompt examples. Therefore zero-shot and few-shot "
        "predictions are expected to be identical."
    ),
    "zero_shot": zero_results,
    "few_shot": few_results,
}

output = REPORT_DIR / "partD_ticket_triage_evaluation.json"
output.write_text(json.dumps(summary, indent=4), encoding="utf-8")

print("\n" + "=" * 65)
print("ZERO-SHOT VS FEW-SHOT COMPARISON")
print("=" * 65)
print(f"Zero-shot accuracy: {zero_results['accuracy']:.4f}")
print(f"Few-shot accuracy:  {few_results['accuracy']:.4f}")
print(f"Zero-shot invalid rate: {zero_results['invalid_output_rate']:.4f}")
print(f"Few-shot invalid rate:  {few_results['invalid_output_rate']:.4f}")
print("\nSaved:", output)
print("\nTICKET TRIAGE EVALUATION FINISHED")
