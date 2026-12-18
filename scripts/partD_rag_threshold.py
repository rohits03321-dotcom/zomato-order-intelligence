from pathlib import Path
import sys
import json
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag import answer
from src.partD_retrieval import (
    load_policies,
    load_vector_collection,
    load_embedding_model,
    build_bm25_index,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
REPORT_PATH = ROOT / "reports" / "partD_rag_threshold_sweep.csv"
ANSWERS_PATH = ROOT / "reports" / "partD_rag_answers.json"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 65)
    print("PART D - TASK 4: RAG SIMILARITY THRESHOLD EVALUATION")
    print("=" * 65)

    golden_questions = load_json(GOLDEN_PATH)
    oos_questions = load_json(OOS_PATH)

    assert len(golden_questions) == 16
    assert len(oos_questions) == 8

    policies = load_policies()
    collection = load_vector_collection()
    model = load_embedding_model()
    bm25_index = build_bm25_index(policies)

    print("Golden questions:", len(golden_questions))
    print("OOS questions:", len(oos_questions))
    print("Thresholds:", THRESHOLDS)

    sweep_rows = []
    detailed_results = []

    for threshold in THRESHOLDS:
        golden_answered = 0
        oos_refused = 0

        for index, item in enumerate(golden_questions, start=1):
            question = item["question"]

            result = answer(
                question,
                threshold,
                model,
                collection,
                policies,
                bm25_index,
            )

            if result["accepted"]:
                golden_answered += 1

            detailed_results.append({
                "type": "golden",
                "question_number": index,
                "question": question,
                "expected_doc_id": item["expected_doc_id"],
                "threshold": threshold,
                **result,
            })

        for index, item in enumerate(oos_questions, start=1):
            question = item["question"]

            result = answer(
                question,
                threshold,
                model,
                collection,
                policies,
                bm25_index,
            )

            if not result["accepted"]:
                oos_refused += 1

            detailed_results.append({
                "type": item["type"],
                "question_number": index,
                "question": question,
                "expected_doc_id": None,
                "threshold": threshold,
                **result,
            })

        golden_share = golden_answered / len(golden_questions)
        oos_refused_share = oos_refused / len(oos_questions)

        combined_score = (
            golden_answered + oos_refused
        ) / (
            len(golden_questions) + len(oos_questions)
        )

        row = {
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_total": len(golden_questions),
            "golden_answered_share": round(golden_share, 4),
            "oos_refused": oos_refused,
            "oos_total": len(oos_questions),
            "oos_refused_share": round(oos_refused_share, 4),
            "combined_correct": golden_answered + oos_refused,
            "combined_total": len(golden_questions) + len(oos_questions),
            "combined_correct_share": round(combined_score, 4),
        }

        sweep_rows.append(row)

        print(
            f"Threshold {threshold:.2f} | "
            f"Golden answered: {golden_answered}/16 ({golden_share:.2%}) | "
            f"OOS refused: {oos_refused}/8 ({oos_refused_share:.2%}) | "
            f"Combined: {combined_score:.2%}"
        )

    # Highest combined score wins; ties go to the lower threshold.
    best_row = sorted(
        sweep_rows,
        key=lambda row: (
            -row["combined_correct_share"],
            row["threshold"],
        )
    )[0]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(sweep_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(sweep_rows)

    # Keep detailed answers at the selected threshold for later evaluation.
    best_threshold = best_row["threshold"]

    best_answers = [
        item for item in detailed_results
        if item["threshold"] == best_threshold
    ]

    with open(ANSWERS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {
                "selected_threshold": best_threshold,
                "selection_metric": "combined_correct_share",
                "answer_method": (
                    "Deterministic stub: top hybrid-retrieved policy text verbatim"
                ),
                "results": best_answers,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("THRESHOLD SWEEP SUMMARY")
    print("=" * 65)

    for row in sweep_rows:
        print(row)

    print("\nSELECTED THRESHOLD:", best_threshold)
    print("Best combined correct behaviour:",
          f'{best_row["combined_correct_share"]:.2%}')
    print("Saved:", REPORT_PATH.relative_to(ROOT))
    print("Saved:", ANSWERS_PATH.relative_to(ROOT))
    print("\nPART D TASK 4 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
