from tools import file_tools


def test_small_file_is_returned_without_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    (tmp_path / "small.py").write_text("print('ok')\n", encoding="utf-8")

    result = file_tools.read_file.invoke({"path": "small.py"})

    assert result == "print('ok')\n"


def test_large_file_returns_bounded_content_and_next_range(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    (tmp_path / "large.txt").write_text(
        "".join(f"{index:02d}\n" for index in range(1, 21)),
        encoding="utf-8",
    )

    result = file_tools.read_file.invoke(
        {"path": "large.txt", "max_chars": 15}
    )

    assert "File: large.txt" in result
    assert "Total lines: 20" in result
    assert "Returned: lines 1-5" in result
    assert "Content truncated: yes" in result
    assert "Suggested next range: 6-10" in result
    assert result.endswith("01\n02\n03\n04\n05\n")


def test_explicit_line_range_returns_target_context(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    (tmp_path / "source.py").write_text(
        "".join(f"line {index}\n" for index in range(1, 101)),
        encoding="utf-8",
    )

    result = file_tools.read_file.invoke(
        {
            "path": "source.py",
            "start_line": 40,
            "end_line": 45,
        }
    )

    assert "Returned: lines 40-45" in result
    assert "Suggested next range: 46-51" in result
    assert "line 39\n" not in result
    assert "line 40\n" in result
    assert "line 45\n" in result
    assert "line 46\n" not in result


def test_read_file_validates_ranges_and_character_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    (tmp_path / "source.py").write_text("one\ntwo\n", encoding="utf-8")

    assert "start_line must be at least 1" in file_tools.read_file.invoke(
        {"path": "source.py", "start_line": 0}
    )
    assert "end_line must be greater" in file_tools.read_file.invoke(
        {"path": "source.py", "start_line": 2, "end_line": 1}
    )
    assert "max_chars must be between" in file_tools.read_file.invoke(
        {"path": "source.py", "max_chars": 0}
    )
