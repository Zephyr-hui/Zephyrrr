"""Idempotent execution and crash recovery for side-effecting tools."""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from multiAgent.core.operation_registry import (
    arguments_digest,
    OperationConflictError,
    OperationRecord,
    OperationRegistry,
    TERMINAL_STATUSES,
)
from tools import file_tools


FILE_TOOLS = {"write_file", "replace_code", "delete_file"}
EXECUTION_TOOLS = {"run_python", "run_matlab"}
SIDE_EFFECT_TOOLS = FILE_TOOLS | EXECUTION_TOOLS
_PROCESS_OWNER_ID = f"{os.getpid()}-{uuid.uuid4()}"
_LOCKS: dict[str, asyncio.Lock] = {}


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    if not path.is_file():
        return {"exists": True, "is_file": False}
    return {
        "exists": True,
        "is_file": True,
        "sha256": _file_hash(path),
        "size": path.stat().st_size,
    }


def _target_path(arguments: dict[str, Any]) -> Path | None:
    path = arguments.get("path")
    if not isinstance(path, str):
        return None
    try:
        return file_tools._safe_path(path)
    except (OSError, ValueError):
        return None


def _expected_snapshot(
    tool_name: str,
    arguments: dict[str, Any],
    before: dict[str, Any],
) -> dict[str, Any]:
    if tool_name == "delete_file":
        return {"exists": False}
    if tool_name == "write_file":
        content = arguments.get("content")
        if isinstance(content, str):
            encoded = content.replace("\n", os.linesep).encode("utf-8")
            return {
                "exists": True,
                "is_file": True,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "size": len(encoded),
            }
    if tool_name == "replace_code" and before.get("is_file"):
        path = _target_path(arguments)
        old = arguments.get("old_code")
        new = arguments.get("new_code")
        if path is not None and isinstance(old, str) and isinstance(new, str):
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                return {}
            if content.count(old) == 1:
                updated = content.replace(old, new, 1)
                encoded = updated.replace("\n", os.linesep).encode("utf-8")
                return {
                    "exists": True,
                    "is_file": True,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "size": len(encoded),
                }
    return {}


def _same_snapshot(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("exists") != right.get("exists"):
        return False
    if not left.get("exists"):
        return True
    return (
        left.get("is_file") == right.get("is_file")
        and left.get("sha256") == right.get("sha256")
    )


def _serialize_message(message: ToolMessage) -> dict[str, Any]:
    return {
        "content": message.content,
        "name": message.name,
        "status": message.status,
        "artifact": message.artifact,
    }


def _cached_message(record: OperationRecord, tool_call_id: str) -> ToolMessage:
    result = record.result
    content = result.get("content") or (
        f"Recovered completed {record.tool_name} operation; "
        "the side effect was not executed again."
    )
    return ToolMessage(
        content=content,
        name=result.get("name") or record.tool_name,
        status=result.get("status", "success"),
        artifact=result.get("artifact"),
        tool_call_id=tool_call_id,
    )


class SideEffectRecoveryMiddleware(AgentMiddleware[Any, Any, Any]):
    """Persist and reconcile protected tool calls before replaying them."""

    def __init__(self, registry: OperationRegistry | None = None) -> None:
        self.registry = registry or OperationRegistry()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[
            [ToolCallRequest], Awaitable[ToolMessage | Command[Any]]
        ],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        tool_name = str(call.get("name", ""))
        if tool_name not in SIDE_EFFECT_TOOLS:
            return await handler(request)

        tool_call_id = str(call.get("id") or "")
        if not tool_call_id:
            raise OperationConflictError(
                f"Side-effecting tool {tool_name} has no tool_call_id."
            )
        arguments = dict(call.get("args") or {})
        configurable = dict(getattr(request.runtime, "config", {}).get(
            "configurable", {}
        ))
        thread_id = str(configurable.get("thread_id") or "unknown-thread")
        turn_id = str(configurable.get("turn_id") or "unknown-turn")
        resource_key = str(arguments.get("path") or "")
        path = _target_path(arguments) if tool_name in FILE_TOOLS else None
        before = _snapshot(path) if path is not None else {}
        expected = _expected_snapshot(tool_name, arguments, before)

        digest = arguments_digest(arguments)
        operation_key = (
            f"{thread_id}:{turn_id}:{tool_name}:{resource_key}:"
            f"{digest}"
        )
        lock = _LOCKS.setdefault(operation_key, asyncio.Lock())
        async with lock:
            record, created = await self.registry.claim(
                conversation_thread_id=thread_id,
                turn_id=turn_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                resource_key=resource_key,
                arguments=arguments,
                owner_id=_PROCESS_OWNER_ID,
                precondition={"before": before, "expected": expected},
            )

            if not created:
                if (
                    record.tool_call_id != tool_call_id
                    and record.arguments_hash != digest
                ):
                    return ToolMessage(
                        content=(
                            f"A prior side effect on '{resource_key}' is still "
                            "unresolved; this different operation was blocked."
                        ),
                        name=tool_name,
                        status="error",
                        tool_call_id=tool_call_id,
                    )
                if record.status in TERMINAL_STATUSES:
                    return _cached_message(record, tool_call_id)
                if (
                    record.status == "executing"
                    and record.owner_id != _PROCESS_OWNER_ID
                    and self._owner_process_alive(record.owner_id)
                ):
                    return ToolMessage(
                        content=(
                            f"The equivalent {tool_name} operation is still "
                            "executing in another process; it was not repeated."
                        ),
                        name=tool_name,
                        status="error",
                        tool_call_id=tool_call_id,
                    )
                recovered = await self._reconcile(
                    record, path, tool_call_id
                )
                if recovered is not None:
                    return recovered
                if tool_name in EXECUTION_TOOLS or record.status == "uncertain":
                    return self._uncertain_message(record, tool_call_id)

            try:
                result = await handler(request)
            except Exception as error:
                recovered = await self._reconcile(
                    record, path, tool_call_id, error=error
                )
                if recovered is not None:
                    return recovered
                await self.registry.transition(
                    record.operation_id,
                    "uncertain",
                    error=f"{type(error).__name__}: {error}",
                    event_type="execution_outcome_uncertain",
                )
                return self._uncertain_message(record, tool_call_id)

            if not isinstance(result, ToolMessage):
                await self.registry.transition(
                    record.operation_id,
                    "uncertain",
                    error="Tool returned a Command that cannot be replayed safely.",
                    event_type="execution_outcome_uncertain",
                )
                return result

            content_text = (
                result.content if isinstance(result.content, str) else ""
            )
            result_is_error = (
                result.status == "error"
                or content_text.lstrip().casefold().startswith("error")
            )
            after = _snapshot(path) if path is not None else {}
            if tool_name in FILE_TOOLS and expected:
                if _same_snapshot(after, expected):
                    status = "completed"
                elif result_is_error and _same_snapshot(after, before):
                    status = "failed_safe"
                else:
                    status = "uncertain"
            elif tool_name in EXECUTION_TOOLS:
                # A returned result proves the process was launched. Cache even
                # non-zero exits/timeouts so checkpoint replay cannot launch it
                # for a second time.
                status = "completed"
            else:
                status = "failed_safe" if result_is_error else "completed"
            await self.registry.transition(
                record.operation_id,
                status,
                result=_serialize_message(result),
                postcondition=after,
                event_type=(
                    "execution_completed" if status == "completed" else status
                ),
            )
            return result

    async def _reconcile(
        self,
        record: OperationRecord,
        path: Path | None,
        tool_call_id: str,
        *,
        error: Exception | None = None,
    ) -> ToolMessage | None:
        if record.tool_name not in FILE_TOOLS or path is None:
            return None
        current = _snapshot(path)
        expected = record.precondition.get("expected", {})
        before = record.precondition.get("before", {})
        if expected and _same_snapshot(current, expected):
            message = ToolMessage(
                content=(
                    f"Recovered completed {record.tool_name} operation; "
                    "the file already has the expected state."
                ),
                name=record.tool_name,
                tool_call_id=tool_call_id,
            )
            await self.registry.transition(
                record.operation_id,
                "completed",
                result=_serialize_message(message),
                postcondition=current,
                error=(f"{type(error).__name__}: {error}" if error else ""),
                event_type="reconciled_completed",
            )
            return message
        if before and _same_snapshot(current, before):
            return None
        await self.registry.transition(
            record.operation_id,
            "uncertain",
            postcondition=current,
            error=(f"{type(error).__name__}: {error}" if error else ""),
            event_type="reconciliation_uncertain",
        )
        return self._uncertain_message(record, tool_call_id)

    @staticmethod
    def _owner_process_alive(owner_id: str) -> bool:
        try:
            pid = int(owner_id.split("-", 1)[0])
            os.kill(pid, 0)
        except (ValueError, OSError):
            return False
        return True

    @staticmethod
    def _uncertain_message(
        record: OperationRecord,
        tool_call_id: str,
    ) -> ToolMessage:
        return ToolMessage(
            content=(
                f"Side-effect recovery blocked {record.tool_name}: the prior "
                f"operation outcome is uncertain (operation_id="
                f"{record.operation_id}). Inspect the target and resolve the "
                "registry entry manually; the operation was not repeated."
            ),
            name=record.tool_name,
            status="error",
            tool_call_id=tool_call_id,
        )
