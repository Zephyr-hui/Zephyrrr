from tools import file_tools


def test_search_text_finds_marker_without_modifying_files(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    bulk = tmp_path / "bulk"
    bulk.mkdir()
    target = bulk / "file_0173.txt"
    target.write_text(
        "ordinary evaluation data\nSTRESS-TARGET-271828\n",
        encoding="utf-8",
    )
    before = target.read_bytes()

    result = file_tools.search_text.invoke(
        {"query": "STRESS-TARGET-271828", "path": "bulk"}
    )

    assert "bulk/file_0173.txt:2" in result
    assert target.read_bytes() == before
    assert sorted(tmp_path.rglob("*")) == [bulk, target]


def test_search_text_rejects_path_outside_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", workspace)

    try:
        file_tools.search_text.invoke({"query": "secret", "path": ".."})
    except ValueError as exc:
        assert "outside the project directory" in str(exc)
    else:
        raise AssertionError("Expected an out-of-workspace path to be rejected")
