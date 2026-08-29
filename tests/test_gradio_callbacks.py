import gradio_app.callbacks as callbacks

from langchain_core.messages import AIMessage, HumanMessage

from gradio_app.callbacks import (
    approve_cached_actions,
    clear_all,
    create_pending_approval,
    make_config,
    register_tool_result,
    record_approval_decision,
)


def test_config_carries_the_conversation_thread_id():
    config = make_config("conversation-thread", tags=["test"])

    assert config["configurable"]["thread_id"] == "conversation-thread"


def test_pending_approval_keeps_the_visible_user_message():
    pending = create_pending_approval(
        "conversation-thread",
        {"action_requests": []},
        conversation_user_message="keep this question",
        turn_id="turn-123",
    )

    assert pending["conversation_user_message"] == "keep this question"
    assert pending["thread_id"] == "conversation-thread"
    assert pending["turn_id"] == "turn-123"


def test_clear_starts_a_new_conversation_id_when_no_tail_is_pending():
    result = clear_all(
        {
            "conversation_id": "old-conversation",
            "pending_messages": [],
        },
        {"conversation_thread_id": "old-thread"},
    )

    next_memory_state = result[8]
    next_thread_state = result[9]
    assert len(result) == 11
    assert next_memory_state["conversation_id"] != "old-conversation"
    assert next_thread_state["conversation_thread_id"] != "old-thread"


def test_each_turn_reuses_thread_but_sends_only_the_new_message(monkeypatch):
    calls = []

    def fake_run_agent(agent_input, thread_id, events, *, turn_id, tags=None):
        calls.append((agent_input, thread_id, turn_id))
        return [AIMessage(content=f"answer-{len(calls)}")], None, events

    monkeypatch.setattr(callbacks, "run_agent", fake_run_agent)
    monkeypatch.setattr(
        callbacks,
        "cleanup_generated_test_scripts",
        lambda turn_id, events: None,
    )
    monkeypatch.setattr(
        callbacks,
        "record_conversation_exchange",
        lambda state, user, assistant: (state, False),
    )

    first = callbacks.send_message(
        "first",
        [],
        [],
        None,
        [],
        {"conversation_id": "conversation-1"},
        None,
    )
    second = callbacks.send_message(
        "second",
        first[0],
        first[1],
        None,
        first[3],
        first[8],
        first[9],
    )

    assert calls[0][1] == calls[1][1]
    assert calls[0][2] != calls[1][2]
    assert len(calls[0][0]["messages"]) == 1
    assert len(calls[1][0]["messages"]) == 1
    assert isinstance(calls[0][0]["messages"][0], HumanMessage)
    assert calls[1][0]["messages"][0].content == "second"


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
            "turn_id": "turn-1",
            "tool": "write_file",
            "status": "waiting",
        }
    ]
    pending = create_pending_approval(
        "conversation-thread",
        interrupt,
        turn_id="turn-1",
    )

    record_approval_decision(pending, "approve", events)

    next_pending = create_pending_approval(
        "conversation-thread",
        interrupt,
        pending["approved_tools"],
        turn_id="turn-1",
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
            "turn_id": "turn-1",
            "tool": "delete_file",
            "status": "waiting",
        }
    ]
    pending = create_pending_approval(
        "conversation-thread",
        interrupt,
        turn_id="turn-1",
    )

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
