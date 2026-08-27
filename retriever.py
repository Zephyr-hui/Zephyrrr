from sentence_transformers import SentenceTransformer
from store import chromadb as chroma_store
from langchain.tools import tool
import uuid


# Local embedding model.
# It runs directly through sentence-transformers.
embed_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def embed_text(text: str) -> list[float]:
    """Convert text into a normalized embedding vector."""
    embedding = embed_model.encode(
        text,
        normalize_embeddings=True
    )
    return embedding.tolist()


@tool
def add_to_db(text: str, metadata: dict | None = None):
    """Store verified text in the local vector database for later retrieval."""
    print("Running add_to_db…")

    try:
        doc_id = str(uuid.uuid4())
        embedding = embed_text(text)

        chroma_store.collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[
                metadata if metadata else {"source": "manual_entry"}
            ]
        )

        print("✓ add_to_db completed")
        return doc_id

    except Exception as e:
        print("✗ add_to_db failed")
        return f"Error: {e}"


@tool
def query_db(query: str, top_k: int = 3):
    """Retrieve the most relevant stored information for a query."""
    print("Running query_db…")

    try:
        embedding = embed_text(query)

        results = chroma_store.collection.query(
            query_embeddings=[embedding],
            n_results=top_k
        )

        documents = results.get("documents")

        if documents:
            docs = documents[0]
        else:
            docs = []

        print("✓ query_db completed")

        return (
            "\n\n".join(docs)
            if docs
            else "No relevant context found."
        )

    except Exception as e:
        print("✗ query_db failed")
        return f"Error: {e}"
