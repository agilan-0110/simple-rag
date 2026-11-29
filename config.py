import os
import chromadb

from dotenv import load_dotenv
from groq import Groq

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")


CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


chroma_client = chromadb.PersistentClient(
    path=CHROMA_PATH,
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function,
    configuration={
        "hnsw" : {
            "space": "cosine"
        }
    }
)

groq_client = Groq(api_key=GROQ_API_KEY)