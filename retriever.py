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


def _store_text(
    text: str,
    metadata: dict | None = None,
    *,
    document_id: str | None = None,
    upsert: bool = False,
) -> str:
    """Store one embedded document and return its stable identifier."""

    doc_id = document_id or str(uuid.uuid4())
    payload = {
        "ids": [doc_id],
        "embeddings": [embed_text(text)],
        "documents": [text],
        "metadatas": [metadata or {"source": "manual_entry"}],
    }

    if upsert:
        chroma_store.collection.upsert(**payload)
    else:
        chroma_store.collection.add(**payload)

    return doc_id


def store_conversation_summary(
    text: str,
    *,
    conversation_id: str,
    checkpoint_index: int,
    reason: str,
    message_count: int,
    token_count: int,
) -> str:
    """Persist one idempotent conversation-memory checkpoint."""

    document_id = (
        f"conversation-{conversation_id}-checkpoint-{checkpoint_index}"
    )
    return _store_text(
        text,
        metadata={
            "source": "conversation_summary",
            "conversation_id": conversation_id,
            "checkpoint_index": checkpoint_index,
            "reason": reason,
            "message_count": message_count,
            "token_count": token_count,
        },
        document_id=document_id,
        upsert=True,
    )


@tool
def add_to_db(text: str, metadata: dict | None = None):
    """Store verified text in the local vector database for later retrieval."""
    print("Running add_to_db…")

    try:
        doc_id = _store_text(text, metadata)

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
