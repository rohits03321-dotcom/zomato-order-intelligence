
from pathlib import Path
import json

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "help_center.json"
STORE_PATH = ROOT / "chroma_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "help_center_policies"

EXPECTED_DIMENSION = 384
CHUNK_SIZE = 300
CHUNK_OVERLAP = 0


def main():
    print("=" * 65)
    print("PART D - TASK 2: BUILD RETRIEVAL INDEX")
    print("=" * 65)

    # --------------------------------------------------
    # 2. LOAD HELP CENTER DOCUMENTS
    # --------------------------------------------------

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    assert isinstance(documents, list), "Expected a JSON list."
    assert len(documents) == 18, (
        f"Expected 18 policies, found {len(documents)}"
    )

    print(f"\nLoaded policies: {len(documents)}")

    # Exact required format: "<doc_id>: <text>"
    indexed_texts = []
    metadatas = []
    ids = []

    for document in documents:
        doc_id = document["doc_id"]
        text = document["text"]

        category = doc_id.split("-")[1]

        indexed_text = f"{doc_id}: {text}"

        indexed_texts.append(indexed_text)
        metadatas.append({
            "doc_id": doc_id,
            "category": category
        })
        ids.append(doc_id)

    print("First indexed document:")
    print(indexed_texts[0])

    # --------------------------------------------------
    # 3. RECURSIVE CHARACTER SPLITTING
    # --------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunk_texts = []
    chunk_metadatas = []
    chunk_ids = []

    for indexed_text, metadata, doc_id in zip(
        indexed_texts, metadatas, ids
    ):
        chunks = splitter.split_text(indexed_text)

        for chunk_number, chunk in enumerate(chunks):
            chunk_texts.append(chunk)

            chunk_metadatas.append(metadata)

            chunk_id = (
                doc_id if len(chunks) == 1
                else f"{doc_id}-chunk-{chunk_number}"
            )

            chunk_ids.append(chunk_id)

    print(f"\nChunk size: {CHUNK_SIZE}")
    print(f"Total chunks: {len(chunk_texts)}")
    print(f"Longest indexed document: "
          f"{max(map(len, indexed_texts))} characters")

    # All 18 policies should remain single chunks.
    assert len(chunk_texts) == 18
    assert all(
        len(splitter.split_text(text)) == 1
        for text in indexed_texts
    )

    print(
        "Chunking check passed: all policies remain "
        "single self-contained chunks."
    )

    # --------------------------------------------------
    # 4. LOAD EMBEDDING MODEL
    # --------------------------------------------------

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    assert model.get_embedding_dimension() == EXPECTED_DIMENSION

    embeddings = model.encode(
        chunk_texts,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("\nEmbedding shape:", embeddings.shape)

    assert embeddings.shape == (
        len(chunk_texts),
        EXPECTED_DIMENSION
    )

    norms = np.linalg.norm(embeddings, axis=1)

    print(
        "Minimum vector norm:",
        float(norms.min())
    )
    print(
        "Maximum vector norm:",
        float(norms.max())
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-6
    )

    print("Embedding dimension and normalization checks passed.")

    # --------------------------------------------------
    # 5. CREATE PERSISTENT CHROMA COSINE COLLECTION
    # --------------------------------------------------

    print("\nCreating persistent ChromaDB collection...")

    client = chromadb.PersistentClient(
        path=str(STORE_PATH)
    )

    # Rebuild only this project's named collection.
    existing_names = {
        collection.name
        for collection in client.list_collections()
    }

    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)
        print("Previous project collection deleted for rebuild.")

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        embeddings=embeddings.tolist(),
        metadatas=chunk_metadatas
    )

    print("Collection created:", COLLECTION_NAME)
    print("Collection count:", collection.count())

    assert collection.count() == 18

    # --------------------------------------------------
    # 6. METADATA-FILTERED QUERY
    # --------------------------------------------------

    query_text = "How can I get a refund for a wrong item?"

    query_embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    assert query_embedding.shape == (1, EXPECTED_DIMENSION)
    assert np.isclose(
        np.linalg.norm(query_embedding[0]),
        1.0,
        atol=1e-6
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=5,
        where={
            "category": "RF"
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\nMetadata-filtered query:")
    print("Question:", query_text)
    print("Filter: category = RF")

    for rank, (doc, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):
        similarity = 1.0 - distance

        print(f"\nRank {rank}")
        print("Document ID:", metadata["doc_id"])
        print("Category:", metadata["category"])
        print("Cosine distance:", round(distance, 6))
        print("Cosine similarity:", round(similarity, 6))
        print("Text:", doc)

    assert all(
        metadata["category"] == "RF"
        for metadata in results["metadatas"][0]
    )

    print("\n" + "=" * 65)
    print("PART D INDEX BUILD SUCCESSFUL")
    print("=" * 65)


if __name__ == "__main__":
    main()
