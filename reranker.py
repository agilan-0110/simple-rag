
from sentence_transformers import CrossEncoder


# Load the pretrained reranking model
reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(query, documents, top_k=3):

    if not query.strip() or not documents or top_k <= 0:
        return []

    # Create query-document pairs
    pairs = [
        (query, doc["text"])
        for doc in documents
    ]

    # Calculate relevance scores
    scores = reranker_model.predict(pairs)

    # Attach scores to documents
    reranked_documents = []

    for doc, score in zip(documents, scores):

        result = doc.copy()
        result["rerank_score"] = float(score)

        reranked_documents.append(result)

    # Sort by relevance score (highest first)
    reranked_documents.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_documents[:top_k]
