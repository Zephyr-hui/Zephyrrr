"""Session-scoped buffering and persistent conversation-memory checkpoints."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from utils.token_counter import count_text_tokens


CONVERSATION_MEMORY_TOKEN_THRESHOLD = 50_000

Summarizer = Callable[[str], str]
SummaryStore = Callable[..., str]
TokenCounter = Callable[[str], int]

CONVERSATION_SUMMARY_PROMPT = """
Create durable long-term memory from the completed visible conversation below.

Preserve:
- user goals, preferences, and explicit constraints,
- verified findings and important synthesized conclusions,
- architectural or implementation decisions,
- relevant files, functions, errors, and confirmed outcomes,
- unresolved questions that remain useful in a later conversation.

Exclude:
- greetings, filler, and duplicated wording,
- raw tool output, streaming fragments, and internal reasoning,
- temporary calculations and obsolete plans,
- claims that the conversation identifies as unverified.

Write a compact, self-contained Markdown summary. Do not mention this prompt,
token thresholds, checkpoint mechanics, or that the text was summarized.

Completed visible conversation:
{conversation}
""".strip()


def new_conversation_memory_state(
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Create the in-process state for one chat window."""

    return {
        "conversation_id": conversation_id or str(uuid.uuid4()),
        "pending_messages": [],
        "pending_tokens": 0,
        "checkpoint_index": 0,
        "last_saved_message_id": 0,
        "next_message_id": 1,
        "last_error": None,
    }


def ensure_conversation_memory_state(
    state: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return a defensive, complete copy of a Gradio/CLI memory state."""

    if not state or not state.get("conversation_id"):
        return new_conversation_memory_state()

    normalized = new_conversation_memory_state(
        str(state["conversation_id"])
    )
    normalized.update(state)
    normalized["pending_messages"] = [
        dict(message)
        for message in state.get("pending_messages", [])
    ]
    return normalized


def _render_pending_messages(messages: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[Message {message['id']} | {message['role']}]\n"
        f"{message['content']}"
        for message in messages
    )


def _default_summarizer(prompt: str) -> str:
    # Lazy import avoids a module cycle while agent.py is being initialized.
    from agent import summary_llm

    response = summary_llm.invoke(prompt)
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)


def _default_summary_store(text: str, **metadata: Any) -> str:
    from retriever import store_conversation_summary

    return store_conversation_summary(text, **metadata)


def flush_conversation_memory(
    state: dict[str, Any] | None,
    *,
    reason: str = "session_end",
    summarizer: Summarizer | None = None,
    summary_store: SummaryStore | None = None,
    token_counter: TokenCounter = count_text_tokens,
) -> tuple[dict[str, Any], bool]:
    """Summarize and persist every currently unsaved visible message.

    The checkpoint watermark advances only after both summarization and the
    ChromaDB upsert succeed. Failures leave the pending range intact.
    """

    memory_state = ensure_conversation_memory_state(state)
    pending_messages = memory_state["pending_messages"]
    if not pending_messages:
        return memory_state, False

    rendered = _render_pending_messages(pending_messages)
    pending_tokens = token_counter(rendered)
    memory_state["pending_tokens"] = pending_tokens
    checkpoint_index = int(memory_state["checkpoint_index"]) + 1

    try:
        summary = (summarizer or _default_summarizer)(
            CONVERSATION_SUMMARY_PROMPT.format(
                conversation=rendered,
            )
        ).strip()
        if not summary:
            raise ValueError("conversation summarizer returned empty content")

        (summary_store or _default_summary_store)(
            summary,
            conversation_id=memory_state["conversation_id"],
            checkpoint_index=checkpoint_index,
            reason=reason,
            message_count=len(pending_messages),
            token_count=pending_tokens,
        )
    except Exception as exc:
        memory_state["last_error"] = f"{type(exc).__name__}: {exc}"
        return memory_state, False

    memory_state["checkpoint_index"] = checkpoint_index
    memory_state["last_saved_message_id"] = pending_messages[-1]["id"]
    memory_state["pending_messages"] = []
    memory_state["pending_tokens"] = 0
    memory_state["last_error"] = None
    return memory_state, True


def record_conversation_exchange(
    state: dict[str, Any] | None,
    user_content: str,
    assistant_content: str,
    *,
    threshold: int = CONVERSATION_MEMORY_TOKEN_THRESHOLD,
    summarizer: Summarizer | None = None,
    summary_store: SummaryStore | None = None,
    token_counter: TokenCounter = count_text_tokens,
) -> tuple[dict[str, Any], bool]:
    """Record one completed visible exchange and checkpoint at the threshold."""

    memory_state = ensure_conversation_memory_state(state)
    messages = memory_state["pending_messages"]

    for role, content in (
        ("user", user_content),
        ("assistant", assistant_content),
    ):
        messages.append(
            {
                "id": memory_state["next_message_id"],
                "role": role,
                "content": content,
            }
        )
        memory_state["next_message_id"] += 1

    rendered = _render_pending_messages(messages)
    memory_state["pending_tokens"] = token_counter(rendered)

    if memory_state["pending_tokens"] < threshold:
        return memory_state, False

    return flush_conversation_memory(
        memory_state,
        reason="token_threshold",
        summarizer=summarizer,
        summary_store=summary_store,
        token_counter=token_counter,
    )
