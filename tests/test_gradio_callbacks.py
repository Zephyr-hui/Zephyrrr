from gradio_app.callbacks import (
    approve_cached_actions,
    clear_all,
    create_pending_approval,
    make_config,
    register_tool_result,
    record_approval_decision,
)


def test_config_carries_the_turn_thread_id():
    config = make_config("turn-123", tags=["test"])

    assert config["configurable"]["thread_id"] == "turn-123"


def test_pending_approval_keeps_the_visible_user_message():
    pending = create_pending_approval(
        "turn-123",
        {"action_requests": []},
        conversation_user_message="keep this question",
    )

    assert pending["conversation_user_message"] == "keep this question"


def test_clear_starts_a_new_conversation_id_when_no_tail_is_pending():
    result = clear_all(
        {
            "conversation_id": "old-conversation",
            "pending_messages": [],
        }
    )

    next_memory_state = result[8]
    assert len(result) == 10
    assert next_memory_state["conversation_id"] != "old-conversation"


def test_recorded_approval_is_reused_for_non_delete_tool():
    interrupt = {
        "action_requests": [
            {
                "name": "write_file",
                "arguments": {"path": "result.py"},
            }
        ]
    }
    events = [
        {
            "tool": "write_file",
            "status": "waiting",
        }
    ]
    pending = create_pending_approval("turn-1", interrupt)

    record_approval_decision(pending, "approve", events)

    next_pending = create_pending_approval(
        "turn-1",
        interrupt,
        pending["approved_tools"],
    )
    assert approve_cached_actions(next_pending, events)


def test_recorded_delete_approval_is_not_cached():
    interrupt = {
        "action_requests": [
            {
                "name": "delete_file",
                "arguments": {"path": "existing.py"},
            }
        ]
    }
    events = [
        {
            "tool": "delete_file",
            "status": "waiting",
        }
    ]
    pending = create_pending_approval("turn-1", interrupt)

    record_approval_decision(pending, "approve", events)

    assert "delete_file" not in pending["approved_tools"]


def test_rejected_tool_result_has_rejected_status():
    events = [{"id": "call-1", "tool": "run_python", "status": "running"}]
    message = {
        "tool_call_id": "call-1",
        "content": "User rejected this protected tool operation.",
    }

    register_tool_result(message, events)

    assert events[0]["status"] == "rejected"
