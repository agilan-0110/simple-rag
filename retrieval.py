
from config import collection


def retrieve_documents(query, top_k=3, min_similarity=None):

    if not query.strip():
        return []

    total_chunks = collection.count()

    if total_chunks == 0:
        print("No documents found. Please ingest documents first.")
        return []

    k = min(top_k, total_chunks)

    if k <= 0:
        print("The value of top_k must be greater than 0.")
        return []

    # Perform similarity search

    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    # Format the results

    formatted_results = []

    for doc_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        similarity = 1 - distance

        # Apply optional similarity threshold

        if min_similarity is not None and similarity < min_similarity:
            continue

        formatted_results.append({
            "id": doc_id,
            "text": text,
            "metadata": metadata,
            "distance": distance,
            "similarity": similarity
        })

    return formatted_results


if __name__ == "__main__":

    while True:

        query = input(
            "Enter your query (or type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            break

        documents = retrieve_documents(query, top_k=3)

        if not documents:
            print("No relevant documents found.")
            continue

        for i, doc in enumerate(documents, start=1):

            print(f"\nResult {i}")

            print("Source:", doc["metadata"]["source"])

            print("Page:", doc["metadata"]["page"])

            print("Chunk:", doc["metadata"]["chunk"])

            print(f"Distance: {doc['distance']:.4f}")

            print(f"Similarity: {doc['similarity']:.4f}")

            print("Content:", doc["text"])

            print("-" * 60)
