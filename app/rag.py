from src.partD_retrieval import dense_search, hybrid_search

REFUSAL_MESSAGE = (
    "I don't have information about that. Please contact support."
)


def answer(
    question,
    threshold,
    model,
    collection,
    policies,
    bm25_index
):
    """
    Answer using retrieved policy context.
    Reject questions whose best dense similarity is below threshold.

    This is the assignment-approved deterministic stub:
    accepted answers return the top hybrid-retrieved policy verbatim.
    """

    dense_results = dense_search(
        question,
        model,
        collection,
        top_k=1
    )

    best_similarity = (
        dense_results[0]["score"]
        if dense_results
        else 0.0
    )

    if best_similarity < threshold:
        return {
            "answer": REFUSAL_MESSAGE,
            "accepted": False,
            "similarity": best_similarity,
            "doc_id": None,
            "context": None,
        }

    hybrid_results = hybrid_search(
        question,
        model,
        collection,
        policies,
        bm25_index,
        top_k=10
    )

    if not hybrid_results:
        return {
            "answer": REFUSAL_MESSAGE,
            "accepted": False,
            "similarity": best_similarity,
            "doc_id": None,
            "context": None,
        }

    best_policy = hybrid_results[0]

    return {
        "answer": best_policy["text"],
        "accepted": True,
        "similarity": best_similarity,
        "doc_id": best_policy["doc_id"],
        "context": best_policy["text"],
    }
