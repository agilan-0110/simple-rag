
from retrieval import retrieve_documents
from bm25_search import build_bm25_index, bm25_retrieve


# Cached BM25 index
_bm25 = None
_indexed_documents = []


def refresh_bm25_index():
    """Build or refresh the BM25 index."""

    global _bm25, _indexed_documents

    _bm25, _indexed_documents = build_bm25_index()

    print(
        f"BM25 index refreshed: "
        f"{len(_indexed_documents)} chunks indexed."
    )


def get_bm25_index():

    if _bm25 is None and not _indexed_documents:
        refresh_bm25_index()

    return _bm25, _indexed_documents


def reciprocal_rank_fusion(
    vector_results,
    bm25_results,
    top_k=5,
    k=60
):

    rrf_scores = {}
    documents = {}

    # Vector search rankings
    for rank, doc in enumerate(vector_results, start=1):

        doc_id = doc["id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents[doc_id] = doc

    # BM25 rankings
    for rank, doc in enumerate(bm25_results, start=1):

        doc_id = doc["id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents[doc_id] = doc

    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    results = []

    for doc_id in ranked_ids[:top_k]:

        result = documents[doc_id].copy()
        result["rrf_score"] = rrf_scores[doc_id]

        results.append(result)

    return results


def hybrid_retrieve(query, top_k=5):

    if not query.strip():
        return []

    bm25, indexed_documents = get_bm25_index()

    # Retrieve more candidates than the final requested number.
    candidate_k = max(top_k * 4, 10)

    # Stage 1: Vector search
    vector_results = retrieve_documents(
        query,
        top_k=candidate_k
    )

    # Stage 2: BM25 search
    keyword_results = bm25_retrieve(
        query,
        bm25,
        indexed_documents,
        top_k=candidate_k
    )

    # Stage 3: Combine rankings
    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        top_k=top_k
    )

    return results


if __name__ == "__main__":

    while True:

        query = input("\nEnter query (or exit): ").strip()

        if query.lower() == "exit":
            break

        results = hybrid_retrieve(query, top_k=5)

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")
            print("RRF Score:", doc["rrf_score"])
            print("Source:", doc["metadata"].get("source"))
            print("Page:", doc["metadata"].get("page"))
            print("Content:", doc["text"])
            print("-" * 60)
