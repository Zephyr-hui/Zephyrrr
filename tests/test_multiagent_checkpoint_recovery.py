import asyncio
from types import SimpleNamespace
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from multiAgent.core.checkpoint_recovery import (
    CheckpointRecoveryExhausted,
    ainvoke_with_checkpoint_recovery,
    astream_with_checkpoint_recovery,
    stream_with_checkpoint_recovery,
)
from multiAgent.core.model import is_transient_llm_error


class RecoveryState(TypedDict):
    messages: Annotated[list, add_messages]


def test_ainvoke_resumes_failed_node_and_preserves_completed_tool_message():
    calls = {"tool": 0, "model": 0}

    def tool_node(state):
        calls["tool"] += 1
        return {
            "messages": [
                ToolMessage(content="tool completed", tool_call_id="call-1")
            ]
        }

    def model_node(state):
        calls["model"] += 1
        if calls["model"] == 1:
            raise TimeoutError("temporary model timeout")
        return {"messages": [AIMessage(content="recovered answer")]}

    builder = StateGraph(RecoveryState)
    builder.add_node("tool", tool_node)
    builder.add_node("model", model_node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", "model")
    builder.add_edge("model", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "recovery-test"}}

    result = asyncio.run(
        ainvoke_with_checkpoint_recovery(
            graph,
            {"messages": [HumanMessage(content="start")]},
            config=config,
        )
    )

    assert calls == {"tool": 1, "model": 2}
    assert sum(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    ) == 1
    assert result["messages"][-1].content == "recovered answer"


def test_sync_stream_recovery_uses_none_instead_of_replaying_input():
    inputs = []
    tool_message = ToolMessage(content="done", tool_call_id="call-1")

    class FakeGraph:
        def stream(self, graph_input, **kwargs):
            inputs.append(graph_input)
            if len(inputs) == 1:
                raise TimeoutError("temporary timeout")
            yield {"type": "updates", "data": {}}

        def get_state(self, config):
            return SimpleNamespace(
                next=("model",),
                values={"messages": [tool_message]},
            )

    original = {"messages": [HumanMessage(content="question")]}
    chunks = list(
        stream_with_checkpoint_recovery(
            FakeGraph(),
            original,
            config={"configurable": {"thread_id": "sync"}},
        )
    )

    assert chunks
    assert inputs == [original, None]


def test_async_stream_recovery_uses_none_instead_of_replaying_input():
    inputs = []

    class FakeGraph:
        async def astream(self, graph_input, **kwargs):
            inputs.append(graph_input)
            if len(inputs) == 1:
                raise TimeoutError("temporary timeout")
            yield {"type": "updates", "data": {}}

        async def aget_state(self, config):
            return SimpleNamespace(
                next=("model",),
                values={
                    "messages": [
                        ToolMessage(content="done", tool_call_id="call-1")
                    ]
                },
            )

    async def collect():
        return [
            chunk
            async for chunk in astream_with_checkpoint_recovery(
                FakeGraph(),
                {"messages": [HumanMessage(content="question")]},
                config={"configurable": {"thread_id": "async"}},
            )
        ]

    chunks = asyncio.run(collect())

    assert chunks
    assert inputs[1] is None


def test_async_stream_detects_failure_left_by_previous_process():
    inputs = []

    class FakeGraph:
        async def astream(self, graph_input, **kwargs):
            inputs.append(graph_input)
            yield {"type": "updates", "data": {}}

        async def aget_state(self, config):
            return SimpleNamespace(
                next=("model",),
                tasks=(SimpleNamespace(error="TimeoutError('offline')"),),
                values={
                    "messages": [
                        ToolMessage(content="done", tool_call_id="call-1")
                    ]
                },
            )

    async def collect():
        return [
            chunk
            async for chunk in astream_with_checkpoint_recovery(
                FakeGraph(),
                {"messages": [HumanMessage(content="must not replay")]},
                config={"configurable": {"thread_id": "restart"}},
                resume_existing_failure=True,
            )
        ]

    assert asyncio.run(collect())
    assert inputs == [None]


def test_non_transient_error_does_not_read_or_resume_checkpoint():
    class FakeGraph:
        async def ainvoke(self, graph_input, *, config):
            raise TypeError("invalid model call")

        async def aget_state(self, config):
            raise AssertionError("checkpoint must not be read")

    with pytest.raises(TypeError):
        asyncio.run(
            ainvoke_with_checkpoint_recovery(
                FakeGraph(),
                {"messages": []},
                config={"configurable": {"thread_id": "type-error"}},
            )
        )


def test_second_recovery_failure_is_not_retried_by_parent_graph():
    inputs = []

    class FakeGraph:
        async def ainvoke(self, graph_input, *, config):
            inputs.append(graph_input)
            raise TimeoutError("still unavailable")

        async def aget_state(self, config):
            return SimpleNamespace(next=("model",), values={"messages": []})

    with pytest.raises(CheckpointRecoveryExhausted) as captured:
        asyncio.run(
            ainvoke_with_checkpoint_recovery(
                FakeGraph(),
                {"messages": []},
                config={"configurable": {"thread_id": "exhausted"}},
            )
        )

    assert inputs == [{"messages": []}, None]
    assert is_transient_llm_error(captured.value) is False
