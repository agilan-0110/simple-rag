
import re

from rank_bm25 import BM25Okapi
from config import collection


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[\w.-]+\b", text.lower())


def build_bm25_index():

    results = collection.get(
        include=["documents", "metadatas"]
    )

    documents = results["documents"] or []
    ids = results["ids"]
    metadatas = results["metadatas"] or []

    if not documents:
        return None, []

    tokenized_corpus = [
        tokenize(document)
        for document in documents
    ]

    # Empty documents cannot form useful BM25 entries.
    valid_indices = [
        i for i, tokens in enumerate(tokenized_corpus)
        if tokens
    ]

    if not valid_indices:
        return None, []

    tokenized_corpus = [
        tokenized_corpus[i] for i in valid_indices
    ]

    indexed_documents = [
        {
            "id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i] or {}
        }
        for i in valid_indices
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, indexed_documents


def bm25_retrieve(query, bm25, indexed_documents, top_k=10):

    if not query.strip() or bm25 is None:
        return []

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        # Ignore chunks without keyword relevance.
        if score <= 0:
            continue

        result = indexed_documents[index].copy()
        result["bm25_score"] = score

        results.append(result)

        if len(results) >= top_k:
            break

    return results


if __name__ == "__main__":

    bm25, indexed_documents = build_bm25_index()

    while True:

        query = input("\nEnter query (or exit): ").strip()

        if query.lower() == "exit":
            break

        results = bm25_retrieve(
            query,
            bm25,
            indexed_documents,
            top_k=5
        )

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")
            print("BM25 Score:", doc["bm25_score"])
            print("Source:", doc["metadata"].get("source"))
            print("Content:", doc["text"])
            print("-" * 50)
