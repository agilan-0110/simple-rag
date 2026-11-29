
from config import collection
from ingestion import ingest_pdf
from retrieval import retrieve_documents
from generation import generate_answer


# Question answering

def ask_question():

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    documents = retrieve_documents(
        query,
        top_k=3,
        min_similarity=0.4
    )

    if not documents:
        print("No relevant information found.")
        return

    answer = generate_answer(query, documents)

    print("\nAnswer:")
    print(answer)

    print("\nRetrieved Sources:")

    for i, doc in enumerate(documents, start=1):

        print(
            f"[{i}] {doc['metadata']['source']} "
            f"- Page {doc['metadata']['page']}"
        )


# Get unique documents

def get_documents():

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results["metadatas"]:

        document_id = metadata["document_id"]

        if document_id not in documents:

            documents[document_id] = {
                "source": metadata["source"],
                "chunks": 0
            }

        documents[document_id]["chunks"] += 1

    return documents


# List documents

def list_documents():

    documents = get_documents()

    if not documents:
        print("No documents ingested.")
        return

    for i, (document_id, doc) in enumerate(
        documents.items(), start=1
    ):

        print(f"\n{i}. {doc['source']}")
        print("Chunks:", doc["chunks"])
        print("Document ID:", document_id)

    print("\nTotal documents:", len(documents))
    print("Total chunks:", collection.count())


# Delete document

def delete_document():

    documents = get_documents()

    if not documents:
        print("No documents available.")
        return

    document_ids = list(documents.keys())

    for i, document_id in enumerate(
        document_ids, start=1
    ):
        print(f"{i}. {documents[document_id]['source']}")

    try:

        choice = int(input("Select document number: "))

        if not 1 <= choice <= len(document_ids):
            print("Invalid selection.")
            return

    except ValueError:

        print("Enter a valid number.")
        return

    document_id = document_ids[choice - 1]

    confirm = input("Confirm deletion (y/n): ")

    if confirm.strip().lower() == "y":

        collection.delete(
            where={"document_id": document_id}
        )

        print("Document removed from ChromaDB.")


# Main application

def main():

    while True:

        print("\n" + "=" * 40)
        print("          SIMPLE RAG SYSTEM")
        print("=" * 40)

        print("1. Ingest a PDF document")
        print("2. Ask a question")
        print("3. View ingested documents")
        print("4. Delete a document")
        print("5. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            file_path = input(
                "Enter PDF file path: "
            ).strip().strip('"')

            ingest_pdf(file_path)

        elif choice == "2":

            ask_question()

        elif choice == "3":

            list_documents()

        elif choice == "4":

            delete_document()

        elif choice == "5":

            print("Exiting RAG system.")
            break

        else:

            print("Invalid choice. Try again.")


if __name__ == "__main__":

    main()
