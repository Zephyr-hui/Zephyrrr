import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from multiAgent import developer_agent


def fake_mcp_tools():
    return [
        SimpleNamespace(name="mcp_list_files"),
        SimpleNamespace(name="mcp_search_text"),
        SimpleNamespace(name="mcp_read_file"),
    ]


def test_developer_toolset_is_hybrid_and_exact():
    mcp_tools = [
        *fake_mcp_tools(),
        SimpleNamespace(name="write_file"),
        SimpleNamespace(name="future_mcp_tool"),
    ]
    tools = developer_agent.compose_developer_tools(mcp_tools)
    names = [tool.name for tool in tools]

    assert names == [
        "mcp_list_files",
        "mcp_search_text",
        "mcp_read_file",
        "write_file",
        "replace_code",
        "delete_file",
        "run_python",
        "run_matlab",
    ]


def test_mcp_and_local_tools_share_workspace(monkeypatch):
    monkeypatch.setenv("AGENT_WORKSPACE", "C:/workspace-for-test")

    workspace = developer_agent.configure_local_workspace()
    connection = developer_agent.workspace_mcp_connection()

    assert developer_agent.file_tools.WORKSPACE_ROOT == workspace
    assert developer_agent.matlab_tools.WORKSPACE_ROOT == workspace
    assert connection["env"]["AGENT_WORKSPACE"] == "C:/workspace-for-test"


def test_create_developer_agent_uses_shared_runtime_and_hitl(monkeypatch):
    captured = {}

    def fake_create_agent_runtime(**kwargs):
        captured.update(kwargs)
        return "developer-graph"

    monkeypatch.setattr(
        developer_agent,
        "create_agent_runtime",
        fake_create_agent_runtime,
    )
    monkeypatch.setattr(
        developer_agent,
        "auto_approve_local_operations",
        lambda: False,
    )

    result = asyncio.run(
        developer_agent.create_developer_agent(
            checkpointer="checkpoint",
            mcp_tools=fake_mcp_tools(),
        )
    )

    assert result == "developer-graph"
    assert [tool.name for tool in captured["tools"]] == [
        "mcp_list_files",
        "mcp_search_text",
        "mcp_read_file",
        "write_file",
        "replace_code",
        "delete_file",
        "run_python",
        "run_matlab",
    ]
    assert captured["checkpointer"] == "checkpoint"
    assert len(captured["middleware"]) == 2
    assert isinstance(
        captured["middleware"][-1],
        developer_agent.SideEffectRecoveryMiddleware,
    )


def test_run_developer_agent_reports_interrupt(monkeypatch):
    expected_messages = [AIMessage(content="waiting")]
    interrupt = {"action_requests": [{"name": "write_file"}]}
    captured = {}

    class FakeAgent:
        async def astream(self, agent_input, *, config, stream_mode, version):
            captured["input"] = agent_input
            captured["config"] = config
            yield {
                "type": "updates",
                "data": {
                    "__interrupt__": [SimpleNamespace(value=interrupt)],
                },
            }

        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": expected_messages})

    async def fake_get_agent():
        return FakeAgent()

    monkeypatch.setattr(
        developer_agent,
        "get_developer_agent",
        fake_get_agent,
    )
    user_message = HumanMessage(content="change the file")

    messages, returned_interrupt = asyncio.run(
        developer_agent.run_developer_agent(
            {"messages": [user_message]},
            "conversation-thread",
        )
    )

    assert messages == expected_messages
    assert returned_interrupt == interrupt
    assert captured["input"]["messages"] == [user_message]
    assert captured["config"]["configurable"]["thread_id"] == (
        "conversation-thread"
    )


def test_approval_cache_excludes_every_delete(monkeypatch):
    interrupts = [
        {
            "action_requests": [
                {"name": "write_file", "arguments": {"path": "a.py"}},
                {"name": "write_file", "arguments": {"path": "b.py"}},
            ]
        },
        {
            "action_requests": [
                {"name": "delete_file", "arguments": {"path": "a.py"}},
                {"name": "delete_file", "arguments": {"path": "b.py"}},
            ]
        },
        None,
    ]
    call_index = 0

    async def fake_run(agent_input, thread_id, *, tags=None, turn_id=None):
        nonlocal call_index
        assert turn_id == "turn-1"
        interrupt = interrupts[call_index]
        call_index += 1
        return [AIMessage(content="done")], interrupt

    requested = []

    def approve(action):
        requested.append(action["name"])
        return "approve"

    monkeypatch.setattr(
        developer_agent,
        "run_developer_agent",
        fake_run,
    )

    _, approved = asyncio.run(
        developer_agent.run_developer_agent_with_approvals(
            {"messages": [HumanMessage(content="implement")]},
            "conversation-thread",
            approve,
            turn_id="turn-1",
        )
    )

    assert requested == ["write_file", "delete_file", "delete_file"]
    assert approved == {"write_file"}
