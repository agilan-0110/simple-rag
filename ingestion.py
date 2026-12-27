
from pathlib import Path

from config import collection
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )

    return text_splitter.split_documents(documents)


def prepare_data(chunks, file_path):

    ids = []
    texts = []
    metadatas = []

    document_id = str(Path(file_path).resolve())

    for i, chunk in enumerate(chunks):

        page_number = chunk.metadata.get("page")

        ids.append(f"{document_id}_chunk_{i}")
        texts.append(chunk.page_content)

        metadatas.append({
            "document_id": document_id,
            "source": document_id,
            "page": page_number + 1 if page_number is not None else 1,
            "chunk": i
        })

    return ids, texts, metadatas


def store_chunks(ids, texts, metadatas):

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )


def ingest_pdf(file_path):

    if not Path(file_path).is_file():
        raise FileNotFoundError(
            f"The file {file_path} does not exist."
        )

    documents = load_pdf(file_path)

    print("Total Pages Loaded:", len(documents))

    chunks = split_documents(documents)

    if not chunks:
        raise ValueError(
            "No chunks were created from the document."
        )

    print("Total Chunks Created:", len(chunks))

    ids, texts, metadatas = prepare_data(chunks, file_path)

    document_id = str(Path(file_path).resolve())

    # Remove previous chunks of this PDF
    collection.delete(
        where={"document_id": document_id}
    )

    # Store updated chunks
    store_chunks(ids, texts, metadatas)

    # Refresh BM25 index after ingestion
    from hybrid_search import refresh_bm25_index

    refresh_bm25_index()

    print("\nIngestion completed successfully.")
    print("File:", file_path)
    print("Collection:", collection.name)
    print("Total Chunks:", collection.count())


if __name__ == "__main__":

    file_path = input(
        "Enter the path to the PDF file: "
    ).strip()

    ingest_pdf(file_path)
