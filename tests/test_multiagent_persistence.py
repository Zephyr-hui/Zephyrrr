import asyncio
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from multiAgent.core.persistence import (
    get_session,
    latest_recoverable_session,
    list_sessions,
    open_persistent_checkpointer,
    save_session,
)


class PersistentState(TypedDict):
    messages: Annotated[list, add_messages]


def test_sqlite_checkpoint_survives_close_and_resumes_failed_node(tmp_path):
    database = tmp_path / "checkpoints.sqlite3"
    calls = {"tool": 0, "model": 0}
    model_available = False

    def tool_node(state):
        calls["tool"] += 1
        return {
            "messages": [
                ToolMessage(content="completed", tool_call_id="tool-1")
            ]
        }

    def model_node(state):
        calls["model"] += 1
        if not model_available:
            raise TimeoutError("model unavailable")
        return {"messages": [AIMessage(content="recovered")]}

    builder = StateGraph(PersistentState)
    builder.add_node("tool", tool_node)
    builder.add_node("model", model_node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", "model")
    builder.add_edge("model", END)
    config = {"configurable": {"thread_id": "persistent-thread"}}

    async def fail_then_restart():
        nonlocal model_available
        async with open_persistent_checkpointer(database) as first_saver:
            first_graph = builder.compile(checkpointer=first_saver)
            with pytest.raises(TimeoutError):
                await first_graph.ainvoke(
                    {"messages": [HumanMessage(content="start")]},
                    config=config,
                )
            failed = await first_graph.aget_state(config)
            assert failed.next == ("model",)
            assert sum(
                isinstance(message, ToolMessage)
                for message in failed.values["messages"]
            ) == 1

        model_available = True
        async with open_persistent_checkpointer(database) as second_saver:
            second_graph = builder.compile(checkpointer=second_saver)
            restored = await second_graph.aget_state(config)
            assert restored.next == ("model",)
            result = await second_graph.ainvoke(None, config=config)
            return result

    result = asyncio.run(fail_then_restart())

    assert calls == {"tool": 1, "model": 2}
    assert result["messages"][-1].content == "recovered"
    assert sum(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    ) == 1


def test_session_registry_finds_latest_recoverable_thread(tmp_path):
    database = tmp_path / "sessions.sqlite3"

    async def exercise_registry():
        await save_session(
            "completed-thread",
            status="closed",
            path=database,
        )
        await save_session(
            "recoverable-thread",
            status="failed_recoverable",
            current_phase="implementation",
            last_user_request="finish the implementation",
            path=database,
        )
        return (
            await get_session("recoverable-thread", path=database),
            await latest_recoverable_session(path=database),
            await list_sessions(path=database),
        )

    selected, latest, sessions = asyncio.run(exercise_registry())

    assert selected is not None
    assert selected["current_phase"] == "implementation"
    assert latest is not None
    assert latest["conversation_thread_id"] == "recoverable-thread"
    assert {item["conversation_thread_id"] for item in sessions} == {
        "completed-thread",
        "recoverable-thread",
    }
