# Simple RAG — Document Question Answering System

An end-to-end Retrieval-Augmented Generation (RAG) system that enables users to interact with PDF documents through natural language queries.

Built using Python, ChromaDB, Sentence Transformers, LangChain and Groq, with a modular architecture covering document ingestion, semantic retrieval and context-grounded answer generation.

## Features

- PDF document loading and text extraction
- Recursive text chunking with configurable overlap
- Local embedding generation using Sentence Transformers
- Persistent vector storage using ChromaDB
- Semantic search using cosine similarity
- Configurable Top-K retrieval
- Similarity threshold filtering
- Context construction and prompt augmentation
- LLM-powered answer generation using Groq
- Source citations with filenames and page numbers
- Document ingestion, listing and deletion
- Interactive command-line interface

## System Architecture

### Ingestion Pipeline

```mermaid
flowchart TD
    A[PDF Document] --> B[Document Loader]
    B --> C[Recursive Text Splitter]
    C --> D[Metadata Preparation]
    D --> E[Embedding Model]
    E --> F[(ChromaDB)]
```

### Retrieval and Generation Pipeline

```mermaid
flowchart TD
    A[User Query] --> B[Query Embedding]
    B --> C[Semantic Search]
    D[(ChromaDB)] --> C
    C --> E[Top-K Retrieval]
    E --> F[Similarity Filtering]
    F --> G{Chunks Available?}
    G -->|No| H[No Relevant Information]
    G -->|Yes| I[Context Construction]
    I --> J[Prompt Augmentation]
    J --> K[Groq LLM]
    K --> L[Generated Answer with Citations]
```

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Vector Database | ChromaDB |
| Embedding Model | all-MiniLM-L6-v2 |
| Document Processing | LangChain, PyPDF |
| LLM Provider | Groq |
| Language Model | GPT-OSS-20B |
| Similarity Metric | Cosine Similarity |
| Interface | Command Line |

## Project Structure

```text
simple-rag/
├── config.py
├── ingestion.py
├── retrieval.py
├── generation.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| config.py | Configuration, embedding model, ChromaDB and Groq initialization |
| ingestion.py | PDF loading, chunking, metadata preparation and vector storage |
| retrieval.py | Semantic search, Top-K retrieval and similarity filtering |
| generation.py | Context construction, prompt augmentation and LLM inference |
| main.py | Application integration and document management |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/simple-rag.git
cd simple-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=openai/gpt-oss-20b
```

Obtain an API key from the [Groq Console](https://console.groq.com/).

The embedding model is downloaded automatically when first initialized.

### 5. Run the application

```bash
python main.py
```

## Usage

The application provides the following options:

```text
========================================
           SIMPLE RAG SYSTEM
========================================

1. Ingest a PDF document
2. Ask a question
3. View ingested documents
4. Delete a document
5. Exit
```

First, ingest a text-based PDF by providing its file path. Once ingestion is completed, ask questions related to the document.

### Example

The following is an illustrative interaction:

```text
Question: What is deep learning?

Answer:
Deep learning is a subset of machine learning that uses
multilayer neural networks to learn complex patterns
and representations from data. [1]

Retrieved Sources:
[1] deep_learning.pdf - Page 5
```

Actual answers and citations depend on the ingested documents.

## Configuration

| Parameter | Default Value |
|---|---|
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Chunk Size | 800 characters |
| Chunk Overlap | 100 characters |
| Retrieval Top-K | 3 |
| Minimum Similarity | 0.4 |
| Vector Storage | ./chroma_db |
| Collection Name | rag_documents |

The similarity threshold is an experimental starting point and can be adjusted based on retrieval performance.

## Key Engineering Concepts

This project demonstrates the practical implementation of:

- Retrieval-Augmented Generation
- Dense vector embeddings
- Semantic similarity search
- HNSW approximate nearest-neighbor indexing
- Document chunking strategies
- Metadata management
- Context-grounded prompt engineering
- LLM inference through external APIs
- Modular software architecture
- Persistent vector databases

## Limitations

- Currently supports text-based PDF documents.
- Does not perform dedicated image, table or scanned-document extraction.
- Uses dense semantic retrieval without hybrid search or reranking.
- Similarity thresholds require evaluation and calibration.
- Generated answers and citations are not automatically validated.
- Does not maintain conversation history.
- Retrieved document text is sent to the external LLM provider during inference.

## Future Improvements

- Automated RAG evaluation
- Hybrid search using dense and sparse retrieval
- Cross-encoder reranking
- Advanced document parsing using Docling
- Structure-aware chunking
- Query rewriting
- Conversation history
- Streaming responses
- FastAPI integration
- Multi-user document management

## Learning Objective

This project was developed to understand the fundamental architecture of Retrieval-Augmented Generation systems by implementing the ingestion, retrieval and generation pipelines explicitly rather than relying on a high-level RAG chain.

It serves as a foundation for building more advanced and reliable AI-powered document intelligence applications.