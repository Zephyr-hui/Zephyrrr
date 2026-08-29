from tools import file_tools
from utils.script_cleanup import cleanup_generated_test_scripts


def test_end_of_turn_cleanup_removes_leftover_test_script(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    script = tmp_path / "check" / "leftover_test.py"
    script.parent.mkdir()
    script.write_text("print('ok')", encoding="utf-8")
    events = [
        {
            "thread_id": "conversation-thread",
            "turn_id": "turn-1",
            "tool": "write_file",
            "status": "completed",
            "generated_test_script": True,
            "path": "check/leftover_test.py",
        }
    ]

    cleanup_generated_test_scripts("turn-1", events)

    assert not script.exists()
    assert events[-1]["tool"] == "delete_file"
    assert events[-1]["status"] == "completed"


def test_end_of_turn_cleanup_does_not_cross_turn_boundary(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    script = tmp_path / "check" / "previous_turn.py"
    script.parent.mkdir()
    script.write_text("print('keep')", encoding="utf-8")
    events = [
        {
            "thread_id": "conversation-thread",
            "turn_id": "turn-1",
            "tool": "write_file",
            "status": "completed",
            "generated_test_script": True,
            "path": "check/previous_turn.py",
        }
    ]

    cleanup_generated_test_scripts("turn-2", events)

    assert script.exists()
    assert len(events) == 1
