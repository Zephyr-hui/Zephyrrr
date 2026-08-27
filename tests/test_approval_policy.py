from utils.approval_policy import (
    can_auto_approve_action,
    is_same_turn_generated_test_delete,
)


def test_same_turn_new_test_script_delete_is_automatic():
    action = {
        "name": "delete_file",
        "arguments": {"path": "check\\temporary_test.py"},
    }
    pending = {"thread_id": "turn-1"}
    events = [
        {
            "thread_id": "turn-1",
            "tool": "write_file",
            "status": "completed",
            "generated_test_script": True,
            "path": "check/temporary_test.py",
        }
    ]

    assert is_same_turn_generated_test_delete(action, pending, events)


def test_delete_requires_approval_outside_the_creation_turn():
    action = {
        "name": "delete_file",
        "arguments": {"path": "check/temporary_test.py"},
    }
    pending = {"thread_id": "turn-2"}
    events = [
        {
            "thread_id": "turn-1",
            "tool": "write_file",
            "status": "completed",
            "generated_test_script": True,
            "path": "check/temporary_test.py",
        }
    ]

    assert not is_same_turn_generated_test_delete(action, pending, events)


def test_unmarked_or_non_script_file_delete_requires_approval():
    pending = {"thread_id": "turn-1"}
    events = [
        {
            "thread_id": "turn-1",
            "tool": "write_file",
            "status": "completed",
            "generated_test_script": False,
            "path": "check/test_case.py",
        }
    ]

    assert not is_same_turn_generated_test_delete(
        {
            "name": "delete_file",
            "arguments": {"path": "check/test_case.py"},
        },
        pending,
        events,
    )
    assert not is_same_turn_generated_test_delete(
        {
            "name": "delete_file",
            "arguments": {"path": "check/data.txt"},
        },
        pending,
        events,
    )


def test_delete_file_is_never_released_by_the_tool_approval_cache():
    action = {
        "name": "delete_file",
        "arguments": {"path": "existing.py"},
    }

    assert not can_auto_approve_action(
        action,
        {"thread_id": "turn-1"},
        [],
        {"delete_file"},
    )
