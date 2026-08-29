from utils.conversation_memory import (
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)


def _length_counter(text: str) -> int:
    return len(text)


def test_below_threshold_keeps_unsaved_exchange_in_same_conversation():
    state = new_conversation_memory_state("conversation-1")
    stored = []

    state, saved = record_conversation_exchange(
        state,
        "question",
        "answer",
        threshold=10_000,
        summarizer=lambda prompt: "summary",
        summary_store=lambda text, **metadata: stored.append(
            (text, metadata)
        ),
        token_counter=_length_counter,
    )

    assert not saved
    assert state["conversation_id"] == "conversation-1"
    assert [message["role"] for message in state["pending_messages"]] == [
        "user",
        "assistant",
    ]
    assert not stored


def test_threshold_checkpoint_covers_all_previously_unsaved_messages():
    state = new_conversation_memory_state("conversation-2")
    stored = []

    state, _ = record_conversation_exchange(
        state,
        "first question",
        "first answer",
        threshold=10_000,
        token_counter=_length_counter,
    )
    state, saved = record_conversation_exchange(
        state,
        "second question",
        "second answer",
        threshold=1,
        summarizer=lambda prompt: prompt,
        summary_store=lambda text, **metadata: stored.append(
            (text, metadata)
        ),
        token_counter=_length_counter,
    )

    assert saved
    assert "first question" in stored[0][0]
    assert "second answer" in stored[0][0]
    assert stored[0][1]["message_count"] == 4
    assert stored[0][1]["reason"] == "token_threshold"
    assert state["last_saved_message_id"] == 4
    assert state["pending_messages"] == []


def test_session_end_flush_saves_tail_below_threshold():
    state = new_conversation_memory_state("conversation-3")
    stored = []
    state, _ = record_conversation_exchange(
        state,
        "short question",
        "short answer",
        threshold=10_000,
        token_counter=_length_counter,
    )

    state, saved = flush_conversation_memory(
        state,
        reason="session_end",
        summarizer=lambda prompt: "tail summary",
        summary_store=lambda text, **metadata: stored.append(
            (text, metadata)
        ),
        token_counter=_length_counter,
    )

    assert saved
    assert stored[0][0] == "tail summary"
    assert stored[0][1]["reason"] == "session_end"
    assert state["pending_messages"] == []


def test_failed_store_keeps_pending_messages_and_watermark():
    state = new_conversation_memory_state("conversation-4")
    state, _ = record_conversation_exchange(
        state,
        "question",
        "answer",
        threshold=10_000,
        token_counter=_length_counter,
    )

    def fail_store(text: str, **metadata):
        raise RuntimeError("database unavailable")

    state, saved = flush_conversation_memory(
        state,
        summarizer=lambda prompt: "summary",
        summary_store=fail_store,
        token_counter=_length_counter,
    )

    assert not saved
    assert len(state["pending_messages"]) == 2
    assert state["last_saved_message_id"] == 0
    assert "database unavailable" in state["last_error"]
