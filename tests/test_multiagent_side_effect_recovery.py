import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from multiAgent.core.operation_registry import (
    OperationConflictError,
    OperationRegistry,
    make_operation_id,
)
from multiAgent.core.side_effect_recovery import SideEffectRecoveryMiddleware
from tools import file_tools


def request(name, call_id, args, *, turn_id="turn-1"):
    return SimpleNamespace(
        tool_call={"name": name, "id": call_id, "args": args},
        runtime=SimpleNamespace(
            config={
                "configurable": {
                    "thread_id": "developer-thread",
                    "turn_id": turn_id,
                }
            }
        ),
    )


def test_completed_write_is_replayed_without_second_execution(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", workspace)
    middleware = SideEffectRecoveryMiddleware(
        OperationRegistry(tmp_path / "operations.sqlite3")
    )
    calls = 0

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        args = tool_request.tool_call["args"]
        (workspace / args["path"]).write_text(args["content"], encoding="utf-8")
        return ToolMessage(
            content="written",
            name="write_file",
            tool_call_id=tool_request.tool_call["id"],
        )

    async def scenario():
        item = request(
            "write_file", "call-1", {"path": "a.py", "content": "x = 1\n"}
        )
        first = await middleware.awrap_tool_call(item, handler)
        second = await middleware.awrap_tool_call(item, handler)
        return first, second

    first, second = asyncio.run(scenario())
    assert first.content == "written"
    assert second.content == "written"
    assert calls == 1
    assert (workspace / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_file_effect_is_reconciled_after_result_is_lost(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", workspace)
    registry = OperationRegistry(tmp_path / "operations.sqlite3")
    middleware = SideEffectRecoveryMiddleware(registry)
    calls = 0

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        args = tool_request.tool_call["args"]
        (workspace / args["path"]).write_text(args["content"], encoding="utf-8")
        raise TimeoutError("connection disappeared after the write")

    async def scenario():
        item = request(
            "write_file", "call-crash", {"path": "done.py", "content": "ok\n"}
        )
        recovered = await middleware.awrap_tool_call(item, handler)
        replayed = await middleware.awrap_tool_call(item, handler)
        operation_id = make_operation_id(
            "developer-thread", "turn-1", "call-crash"
        )
        return (
            recovered,
            replayed,
            await registry.get(operation_id),
            await registry.list_events(operation_id),
        )

    recovered, replayed, record, events = asyncio.run(scenario())
    assert recovered.status == "success"
    assert "Recovered completed" in str(recovered.content)
    assert replayed.status == "success"
    assert calls == 1
    assert record is not None and record.status == "completed"
    assert [event["event_type"] for event in events] == [
        "execution_started",
        "reconciled_completed",
    ]


def test_uncertain_execution_is_never_automatically_repeated(tmp_path):
    middleware = SideEffectRecoveryMiddleware(
        OperationRegistry(tmp_path / "operations.sqlite3")
    )
    calls = 0

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        raise TimeoutError("process result was lost")

    async def scenario():
        args = {"path": "job.py", "timeout": 20}
        first = await middleware.awrap_tool_call(
            request("run_python", "run-1", args), handler
        )
        # Even a newly generated call ID in the same turn is matched to the
        # unresolved equivalent operation and must not execute again.
        second = await middleware.awrap_tool_call(
            request("run_python", "run-2", args), handler
        )
        return first, second

    first, second = asyncio.run(scenario())
    assert first.status == "error"
    assert second.status == "error"
    assert "outcome is uncertain" in str(second.content)
    assert calls == 1


@pytest.mark.parametrize("tool_name", ["replace_code", "delete_file"])
def test_other_file_effects_are_reconciled_after_result_loss(
    tmp_path, monkeypatch, tool_name
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.py"
    target.write_text("old = 1\n", encoding="utf-8")
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", workspace)
    middleware = SideEffectRecoveryMiddleware(
        OperationRegistry(tmp_path / "operations.sqlite3")
    )
    calls = 0
    args = {"path": "target.py"}
    if tool_name == "replace_code":
        args.update({"old_code": "old = 1", "new_code": "new = 2"})

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        if tool_name == "replace_code":
            target.write_text("new = 2\n", encoding="utf-8")
        else:
            target.unlink()
        raise TimeoutError("result lost")

    async def scenario():
        item = request(tool_name, f"{tool_name}-call", args)
        first = await middleware.awrap_tool_call(item, handler)
        second = await middleware.awrap_tool_call(item, handler)
        return first, second

    first, second = asyncio.run(scenario())
    assert first.status == "success"
    assert second.status == "success"
    assert calls == 1


def test_concurrent_duplicate_tool_call_executes_once(tmp_path):
    middleware = SideEffectRecoveryMiddleware(
        OperationRegistry(tmp_path / "operations.sqlite3")
    )
    calls = 0

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return ToolMessage(
            content="launched",
            name="run_python",
            tool_call_id=tool_request.tool_call["id"],
        )

    async def scenario():
        item = request("run_python", "concurrent-call", {"path": "job.py"})
        return await asyncio.gather(
            middleware.awrap_tool_call(item, handler),
            middleware.awrap_tool_call(item, handler),
        )

    results = asyncio.run(scenario())
    assert calls == 1
    assert [result.content for result in results] == ["launched", "launched"]


def test_reused_tool_call_id_with_changed_arguments_is_blocked(tmp_path):
    middleware = SideEffectRecoveryMiddleware(
        OperationRegistry(tmp_path / "operations.sqlite3")
    )

    async def handler(tool_request):
        return ToolMessage(
            content="done",
            tool_call_id=tool_request.tool_call["id"],
        )

    async def scenario():
        await middleware.awrap_tool_call(
            request("run_python", "same-id", {"path": "a.py"}), handler
        )
        await middleware.awrap_tool_call(
            request("run_python", "same-id", {"path": "b.py"}), handler
        )

    with pytest.raises(OperationConflictError):
        asyncio.run(scenario())


def test_read_only_tools_bypass_the_registry(tmp_path):
    registry = OperationRegistry(tmp_path / "operations.sqlite3")
    middleware = SideEffectRecoveryMiddleware(registry)
    calls = 0

    async def handler(tool_request):
        nonlocal calls
        calls += 1
        return ToolMessage(
            content="data",
            tool_call_id=tool_request.tool_call["id"],
        )

    async def scenario():
        item = request("mcp_read_file", "read-1", {"path": "a.py"})
        await middleware.awrap_tool_call(item, handler)
        await middleware.awrap_tool_call(item, handler)

    asyncio.run(scenario())
    assert calls == 2
    assert not (tmp_path / "operations.sqlite3").exists()
