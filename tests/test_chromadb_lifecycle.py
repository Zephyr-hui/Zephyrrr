import shutil

from store import chromadb as chroma_store


def test_close_chroma_releases_eval_database(tmp_path):
    original_directory = chroma_store.PERSIST_DIR
    run_directory = tmp_path / "run"
    database_directory = run_directory / "chromadb_store"

    try:
        chroma_store.configure_chroma(database_directory)
        assert (database_directory / "chroma.sqlite3").is_file()

        chroma_store.close_chroma()
        shutil.rmtree(run_directory)

        assert not run_directory.exists()
    finally:
        chroma_store.configure_chroma(original_directory)
