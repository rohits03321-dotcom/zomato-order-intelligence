
from pathlib import Path
import json
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.partD_retrieval import (
    load_policies,
    load_vector_collection,
    load_embedding_model,
    build_bm25_index,
    dense_search,
    bm25_search,
    hybrid_search,
    cross_encoder_rerank,
    hit_at_k,
    reciprocal_rank,
)


GOLDEN_PATH = ROOT / "data" / "golden_set.json"
REPORT_PATH = ROOT / "reports" / "partD_retrieval_comparison.csv"


def main():
    print("=" * 70)
    print("PART D - TASK 3: RETRIEVAL EVALUATION")
    print("=" * 70)

    with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
        golden_questions = json.load(file)

    assert len(golden_questions) == 16

    policies = load_policies()
    collection = load_vector_collection()
    model = load_embedding_model()
    bm25_index = build_bm25_index(policies)

    print("\nGolden questions:", len(golden_questions))
    print("Policies:", len(policies))
    print("ChromaDB count:", collection.count())

    strategies = [
        "dense",
        "bm25",
        "hybrid",
        "cross_encoder"
    ]

    metrics = {
        name: {
            "hits": 0,
            "reciprocal_ranks": []
        }
        for name in strategies
    }

    rows = []

    for number, item in enumerate(golden_questions, start=1):
        question = item["question"]
        expected = item["expected_doc_id"]

        dense_results = dense_search(
            question, model, collection, top_k=10
        )

        bm25_results = bm25_search(
            question, policies, bm25_index, top_k=10
        )

        hybrid_results = hybrid_search(
            question,
            model,
            collection,
            policies,
            bm25_index,
            top_k=10
        )

        # Assignment-approved fallback when no cross-encoder
        # model is downloaded or practical to run.
        cross_results = cross_encoder_rerank(
            question,
            hybrid_results,
            cross_encoder=None,
            top_k=10
        )

        result_sets = {
            "dense": dense_results,
            "bm25": bm25_results,
            "hybrid": hybrid_results,
            "cross_encoder": cross_results,
        }

        row = {
            "question_number": number,
            "question": question,
            "expected_doc_id": expected,
        }

        for strategy, results in result_sets.items():
            retrieved_ids = [
                result["doc_id"]
                for result in results
            ]

            rank = (
                retrieved_ids.index(expected) + 1
                if expected in retrieved_ids
                else "MISS"
            )

            hit = hit_at_k(expected, results, k=3)
            rr = reciprocal_rank(expected, results)

            metrics[strategy]["hits"] += hit
            metrics[strategy]["reciprocal_ranks"].append(rr)

            row[f"{strategy}_rank"] = rank
            row[f"{strategy}_hit_at_3"] = hit

        rows.append(row)

        print(f"\nQuestion {number}/16")
        print(question)
        print("Expected:", expected)

        for strategy in strategies:
            print(
                f"{strategy:15s}: "
                f"{row[f'{strategy}_rank']}"
            )

    # --------------------------------------------------
    # SAVE DETAILED COMPARISON CSV
    # --------------------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------
    # PRINT HIT RATE AND MRR
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL RETRIEVAL METRICS")
    print("=" * 70)

    for strategy in strategies:
        hit_rate = (
            metrics[strategy]["hits"] / len(golden_questions)
        )

        mrr = (
            sum(metrics[strategy]["reciprocal_ranks"])
            / len(golden_questions)
        )

        print(f"\n{strategy.upper()}")
        print(f"Hit Rate@3: {hit_rate:.4f}")
        print(f"MRR:        {mrr:.4f}")

    print("\nDetailed CSV saved:")
    print(REPORT_PATH)

    print("\nRETRIEVAL EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
