
from pathlib import Path
import json
import re
from collections import defaultdict

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "help_center.json"
STORE_PATH = ROOT / "chroma_store"

COLLECTION_NAME = "help_center_policies"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384
RRF_K = 60

def load_policies():
    """Load policies and return them in the exact indexed format."""

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    return [
        {
            "doc_id": item["doc_id"],
            "text": f'{item["doc_id"]}: {item["text"]}',
            "category": item["doc_id"].split("-")[1],
        }
        for item in documents
    ]

def load_vector_collection():
    """Load the persisted ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=str(STORE_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    assert collection.count() == 18

    return collection

def load_embedding_model():
    """Load the same embedding model used during indexing."""

    model = SentenceTransformer(MODEL_NAME)

    assert model.get_embedding_dimension() == EMBEDDING_DIMENSION

    return model

def dense_search(question, model, collection, top_k=10):
    """Dense retrieval using ChromaDB cosine distance."""

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    assert query_embedding.shape == (1, EMBEDDING_DIMENSION)

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    output = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        output.append({
            "doc_id": metadata["doc_id"],
            "text": document,
            "score": float(1.0 - distance),
        })

    return output

def tokenize(text):
    """Tokenization required by the assignment."""

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )

def build_bm25_index(policies):
    """Build BM25 index over exact indexed policy strings."""

    tokenized_documents = [
        tokenize(policy["text"])
        for policy in policies
    ]

    return BM25Okapi(tokenized_documents)

def bm25_search(question, policies, bm25_index, top_k=10):
    """Retrieve positive-score documents using BM25."""

    query_tokens = tokenize(question)

    scores = bm25_index.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    output = []

    for index in ranked_indices:
        score = float(scores[index])

        # Assignment requires positive-score documents only.
        if score <= 0:
            continue

        policy = policies[index]

        output.append({
            "doc_id": policy["doc_id"],
            "text": policy["text"],
            "score": score,
        })

        if len(output) >= top_k:
            break

    return output

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=RRF_K,
    top_k=10
):
    """Combine dense and BM25 rankings using RRF."""

    fused_scores = defaultdict(float)
    documents = {}

    for results in (dense_results, bm25_results):
        for rank, result in enumerate(results, start=1):
            doc_id = result["doc_id"]

            fused_scores[doc_id] += 1.0 / (k + rank)

            documents[doc_id] = result

    ranked_ids = sorted(
        fused_scores,
        key=lambda doc_id: fused_scores[doc_id],
        reverse=True
    )

    output = []

    for doc_id in ranked_ids[:top_k]:
        result = documents[doc_id].copy()
        result["score"] = fused_scores[doc_id]
        output.append(result)

    return output

def hybrid_search(question, model, collection, policies, bm25_index, top_k=10):
    """Hybrid retrieval using Dense + BM25 + RRF."""

    dense_results = dense_search(
        question,
        model,
        collection,
        top_k=top_k
    )

    keyword_results = bm25_search(
        question,
        policies,
        bm25_index,
        top_k=top_k
    )

    return reciprocal_rank_fusion(
        dense_results,
        keyword_results,
        k=RRF_K,
        top_k=top_k
    )

def cross_encoder_rerank(
    question,
    hybrid_results,
    cross_encoder=None,
    top_k=10
):
    """
    Re-rank hybrid results.

    If no cross-encoder model is available, retain hybrid order.
    """

    if not hybrid_results:
        return []

    if cross_encoder is None:
        output = [item.copy() for item in hybrid_results[:top_k]]

        for item in output:
            item["rerank_method"] = "hybrid_fallback"

        return output

    pairs = [
        (question, item["text"])
        for item in hybrid_results
    ]

    scores = cross_encoder.predict(pairs)

    ranked = sorted(
        zip(hybrid_results, scores),
        key=lambda pair: float(pair[1]),
        reverse=True
    )

    output = []

    for item, score in ranked[:top_k]:
        result = item.copy()
        result["score"] = float(score)
        result["rerank_method"] = "cross_encoder"
        output.append(result)

    return output

def reciprocal_rank(expected_doc_id, results):
    """Return reciprocal rank; zero when expected document is missing."""

    for rank, result in enumerate(results, start=1):
        if result["doc_id"] == expected_doc_id:
            return 1.0 / rank

    return 0.0

def hit_at_k(expected_doc_id, results, k=3):
    """Return 1 if expected document occurs in top k."""

    return int(
        any(
            result["doc_id"] == expected_doc_id
            for result in results[:k]
        )
    )