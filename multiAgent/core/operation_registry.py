"""Persistent idempotency registry for side-effecting tool calls."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPERATION_DB = (
    PROJECT_ROOT / "LocalStore" / "multiagent" / "operations.sqlite3"
)
TERMINAL_STATUSES = {"completed", "failed_safe", "rejected"}
UNRESOLVED_STATUSES = {"prepared", "executing", "uncertain"}


class OperationConflictError(RuntimeError):
    """Raised when one tool_call_id is reused with different arguments."""


@dataclass(frozen=True)
class OperationRecord:
    operation_id: str
    conversation_thread_id: str
    turn_id: str
    tool_call_id: str
    tool_name: str
    resource_key: str
    arguments_hash: str
    status: str
    owner_id: str
    precondition: dict[str, Any]
    postcondition: dict[str, Any]
    result: dict[str, Any]
    error: str


def operation_db_path() -> Path:
    configured = os.getenv("MULTIAGENT_OPERATION_DB", "").strip()
    path = Path(configured).expanduser() if configured else DEFAULT_OPERATION_DB
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def arguments_digest(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(arguments).encode("utf-8")).hexdigest()


def make_operation_id(
    conversation_thread_id: str,
    turn_id: str,
    tool_call_id: str,
) -> str:
    raw = f"{conversation_thread_id}\0{turn_id}\0{tool_call_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _loads(value: str) -> dict[str, Any]:
    loaded = json.loads(value or "{}")
    return loaded if isinstance(loaded, dict) else {}


def _record(row: aiosqlite.Row) -> OperationRecord:
    return OperationRecord(
        operation_id=str(row["operation_id"]),
        conversation_thread_id=str(row["conversation_thread_id"]),
        turn_id=str(row["turn_id"]),
        tool_call_id=str(row["tool_call_id"]),
        tool_name=str(row["tool_name"]),
        resource_key=str(row["resource_key"]),
        arguments_hash=str(row["arguments_hash"]),
        status=str(row["status"]),
        owner_id=str(row["owner_id"]),
        precondition=_loads(str(row["precondition_json"])),
        postcondition=_loads(str(row["postcondition_json"])),
        result=_loads(str(row["result_json"])),
        error=str(row["error"]),
    )


class OperationRegistry:
    """SQLite event log and completed-operation registry."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = (path or operation_db_path()).resolve()
        self._initialized = False
        self._initialize_lock = None

    async def initialize(self) -> None:
        if self._initialized:
            return
        if self._initialize_lock is None:
            import asyncio

            self._initialize_lock = asyncio.Lock()
        async with self._initialize_lock:
            if self._initialized:
                return
            await self._initialize_schema()
            self._initialized = True

    async def _initialize_schema(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.path) as connection:
            await connection.execute("PRAGMA journal_mode=WAL")
            await connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS side_effect_operations (
                    operation_id TEXT PRIMARY KEY,
                    conversation_thread_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    resource_key TEXT NOT NULL DEFAULT '',
                    arguments_hash TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    approval_status TEXT NOT NULL DEFAULT 'approved',
                    precondition_json TEXT NOT NULL DEFAULT '{}',
                    postcondition_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_side_effect_equivalent
                ON side_effect_operations (
                    conversation_thread_id, turn_id, tool_name,
                    resource_key, arguments_hash, status
                );
                CREATE TABLE IF NOT EXISTS side_effect_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            await connection.commit()

    async def claim(
        self,
        *,
        conversation_thread_id: str,
        turn_id: str,
        tool_call_id: str,
        tool_name: str,
        resource_key: str,
        arguments: dict[str, Any],
        owner_id: str,
        precondition: dict[str, Any],
    ) -> tuple[OperationRecord, bool]:
        """Atomically create an executing record or return the existing one."""

        await self.initialize()
        operation_id = make_operation_id(
            conversation_thread_id, turn_id, tool_call_id
        )
        digest = arguments_digest(arguments)
        now = _now()
        async with aiosqlite.connect(self.path) as connection:
            connection.row_factory = aiosqlite.Row
            await connection.execute("BEGIN IMMEDIATE")
            cursor = await connection.execute(
                "SELECT * FROM side_effect_operations WHERE operation_id = ?",
                (operation_id,),
            )
            row = await cursor.fetchone()
            if row is not None:
                existing = _record(row)
                if (
                    existing.tool_name != tool_name
                    or existing.arguments_hash != digest
                ):
                    await connection.rollback()
                    raise OperationConflictError(
                        "The same tool_call_id was reused with different tool "
                        "arguments; execution was blocked."
                    )
                await connection.commit()
                return existing, False

            cursor = await connection.execute(
                """
                SELECT * FROM side_effect_operations
                WHERE conversation_thread_id = ? AND turn_id = ?
                  AND resource_key = ?
                  AND status IN ('prepared', 'executing', 'uncertain')
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    conversation_thread_id,
                    turn_id,
                    resource_key,
                ),
            )
            unresolved = await cursor.fetchone()
            if unresolved is not None:
                await connection.commit()
                return _record(unresolved), False

            await connection.execute(
                """
                INSERT INTO side_effect_operations (
                    operation_id, conversation_thread_id, turn_id,
                    tool_call_id, tool_name, resource_key, arguments_hash,
                    arguments_json, status, owner_id, precondition_json,
                    attempt_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'executing', ?, ?, 1, ?, ?)
                """,
                (
                    operation_id,
                    conversation_thread_id,
                    turn_id,
                    tool_call_id,
                    tool_name,
                    resource_key,
                    digest,
                    canonical_json(arguments),
                    owner_id,
                    canonical_json(precondition),
                    now,
                    now,
                ),
            )
            await connection.execute(
                """
                INSERT INTO side_effect_events (
                    operation_id, event_type, details_json, created_at
                ) VALUES (?, 'execution_started', ?, ?)
                """,
                (operation_id, canonical_json({"owner_id": owner_id}), now),
            )
            await connection.commit()
            cursor = await connection.execute(
                "SELECT * FROM side_effect_operations WHERE operation_id = ?",
                (operation_id,),
            )
            return _record(await cursor.fetchone()), True

    async def transition(
        self,
        operation_id: str,
        status: str,
        *,
        result: dict[str, Any] | None = None,
        postcondition: dict[str, Any] | None = None,
        error: str = "",
        event_type: str | None = None,
    ) -> OperationRecord:
        await self.initialize()
        now = _now()
        async with aiosqlite.connect(self.path) as connection:
            connection.row_factory = aiosqlite.Row
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                """
                UPDATE side_effect_operations SET
                    status = ?, result_json = ?, postcondition_json = ?,
                    error = ?, updated_at = ?
                WHERE operation_id = ?
                """,
                (
                    status,
                    canonical_json(result or {}),
                    canonical_json(postcondition or {}),
                    error,
                    now,
                    operation_id,
                ),
            )
            await connection.execute(
                """
                INSERT INTO side_effect_events (
                    operation_id, event_type, details_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    operation_id,
                    event_type or status,
                    canonical_json({"error": error} if error else {}),
                    now,
                ),
            )
            await connection.commit()
            cursor = await connection.execute(
                "SELECT * FROM side_effect_operations WHERE operation_id = ?",
                (operation_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            raise KeyError(f"Unknown operation: {operation_id}")
        return _record(row)

    async def get(self, operation_id: str) -> OperationRecord | None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as connection:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                "SELECT * FROM side_effect_operations WHERE operation_id = ?",
                (operation_id,),
            )
            row = await cursor.fetchone()
        return _record(row) if row is not None else None

    async def list_events(
        self,
        operation_id: str,
    ) -> list[dict[str, Any]]:
        """Return the durable chronological execution log for one operation."""

        await self.initialize()
        async with aiosqlite.connect(self.path) as connection:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                """
                SELECT event_id, event_type, details_json, created_at
                FROM side_effect_events
                WHERE operation_id = ? ORDER BY event_id
                """,
                (operation_id,),
            )
            rows = await cursor.fetchall()
        return [
            {
                "event_id": int(row["event_id"]),
                "event_type": str(row["event_type"]),
                "details": _loads(str(row["details_json"])),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]
