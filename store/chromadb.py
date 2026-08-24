import os
import chromadb
from pathlib import Path

LOCALAGENT_ROOT = Path(__file__).resolve().parent.parent

PERSIST_DIR = (
    LOCALAGENT_ROOT / "chromadb_store"
).resolve()

PERSIST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

chroma_client = chromadb.PersistentClient(path=str(PERSIST_DIR))


collection = chroma_client.get_or_create_collection(name="kurama_research")
