from tools import file_tools


def test_delete_file_removes_only_supported_scripts(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    script = tmp_path / "check" / "temporary_test.py"
    script.parent.mkdir()
    script.write_text("print('ok')", encoding="utf-8")

    result = file_tools.delete_file.invoke(
        {"path": "check/temporary_test.py"}
    )

    assert result.startswith("Successfully deleted script:")
    assert not script.exists()


def test_delete_file_rejects_non_script_files(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    document = tmp_path / "notes.txt"
    document.write_text("keep", encoding="utf-8")

    result = file_tools.delete_file.invoke({"path": "notes.txt"})

    assert "not a supported script file" in result
    assert document.exists()


def test_write_file_reports_new_file_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)

    created = file_tools.write_file.invoke(
        {
            "path": "check/test_case.py",
            "content": "print(1)",
            "is_test_script": True,
        }
    )
    updated = file_tools.write_file.invoke(
        {
            "path": "check/test_case.py",
            "content": "print(2)",
            "is_test_script": True,
        }
    )

    assert created.startswith("Successfully created file:")
    assert "Temporary test script: yes" in created
    assert updated.startswith("Successfully updated file:")


def test_check_script_is_detected_without_optional_model_flag(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)

    result = file_tools.write_file.invoke(
        {
            "path": "check/model_verification.m",
            "content": "disp('ok')",
        }
    )

    assert result.startswith("Successfully created file:")
    assert "Temporary test script: yes" in result
