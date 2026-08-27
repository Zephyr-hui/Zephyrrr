import os
import chromadb
from pathlib import Path

LOCALAGENT_ROOT = Path(__file__).resolve().parent.parent

PERSIST_DIR = Path(
    os.getenv(
        "LOCALAGENT_CHROMA_DIR",
        str(LOCALAGENT_ROOT / "chromadb_store"),
    )
).resolve()

PERSIST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

chroma_client = chromadb.PersistentClient(path=str(PERSIST_DIR))


collection = chroma_client.get_or_create_collection(name="kurama_research")


def close_chroma() -> None:
    """Close the active client so Windows can release its SQLite files."""

    global chroma_client, collection

    if chroma_client is not None and not getattr(
        chroma_client,
        "_closed",
        False,
    ):
        chroma_client.close()

    chroma_client = None
    collection = None


def configure_chroma(persist_dir: Path) -> None:
    """Point the shared collection at a specific persistence directory."""

    global PERSIST_DIR, chroma_client, collection

    close_chroma()
    PERSIST_DIR = persist_dir.resolve()
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection = chroma_client.get_or_create_collection(
        name="kurama_research"
    )
