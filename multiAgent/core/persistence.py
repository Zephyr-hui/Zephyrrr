"""Persistent checkpoint and conversation-session storage for multiAgent."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "LocalStore" / "multiagent"
DEFAULT_CHECKPOINT_DB = DEFAULT_STORAGE_DIR / "checkpoints.sqlite3"
DEFAULT_SESSION_DB = DEFAULT_STORAGE_DIR / "sessions.sqlite3"

RECOVERABLE_SESSION_STATUSES = (
    "running",
    "awaiting_approval",
    "failed_recoverable",
)

# Reject unsafe fallback deserialization if a checkpoint database is replaced
# or tampered with.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


class SessionRecord(TypedDict):
    conversation_thread_id: str
    created_at: str
    updated_at: str
    status: str
    current_phase: str
    last_user_request: str
    last_error: str


def _configured_path(environment_name: str, default: Path) -> Path:
    configured = os.getenv(environment_name, "").strip()
    path = Path(configured).expanduser() if configured else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def checkpoint_db_path() -> Path:
    return _configured_path("MULTIAGENT_CHECKPOINT_DB", DEFAULT_CHECKPOINT_DB)


def session_db_path() -> Path:
    return _configured_path("MULTIAGENT_SESSION_DB", DEFAULT_SESSION_DB)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@asynccontextmanager
async def open_persistent_checkpointer(
    path: Path | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open the process-lifetime async SQLite checkpointer."""

    database = (path or checkpoint_db_path()).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        await saver.setup()
        yield saver


async def initialize_session_registry(path: Path | None = None) -> Path:
    database = (path or session_db_path()).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(database) as connection:
        await connection.execute(
            """
            CREATE TABLE IF NOT EXISTS multiagent_sessions (
                conversation_thread_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                current_phase TEXT NOT NULL DEFAULT '',
                last_user_request TEXT NOT NULL DEFAULT '',
                last_error TEXT NOT NULL DEFAULT ''
            )
            """
        )
        await connection.commit()
    return database


async def save_session(
    conversation_thread_id: str,
    *,
    status: str,
    current_phase: str = "",
    last_user_request: str = "",
    last_error: str = "",
    path: Path | None = None,
) -> None:
    """Create or update the recoverable session index."""

    database = await initialize_session_registry(path)
    now = _utc_now()
    async with aiosqlite.connect(database) as connection:
        await connection.execute(
            """
            INSERT INTO multiagent_sessions (
                conversation_thread_id,
                created_at,
                updated_at,
                status,
                current_phase,
                last_user_request,
                last_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_thread_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                status = excluded.status,
                current_phase = excluded.current_phase,
                last_user_request = excluded.last_user_request,
                last_error = excluded.last_error
            """,
            (
                conversation_thread_id,
                now,
                now,
                status,
                current_phase,
                last_user_request,
                last_error,
            ),
        )
        await connection.commit()


def _row_to_session(row: aiosqlite.Row) -> SessionRecord:
    return SessionRecord(
        conversation_thread_id=str(row["conversation_thread_id"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        status=str(row["status"]),
        current_phase=str(row["current_phase"]),
        last_user_request=str(row["last_user_request"]),
        last_error=str(row["last_error"]),
    )


async def get_session(
    conversation_thread_id: str,
    *,
    path: Path | None = None,
) -> SessionRecord | None:
    database = await initialize_session_registry(path)
    async with aiosqlite.connect(database) as connection:
        connection.row_factory = aiosqlite.Row
        cursor = await connection.execute(
            """
            SELECT * FROM multiagent_sessions
            WHERE conversation_thread_id = ?
            """,
            (conversation_thread_id,),
        )
        row = await cursor.fetchone()
    return _row_to_session(row) if row is not None else None


async def list_sessions(
    *,
    recoverable_only: bool = False,
    limit: int = 20,
    path: Path | None = None,
) -> list[SessionRecord]:
    database = await initialize_session_registry(path)
    query = "SELECT * FROM multiagent_sessions"
    parameters: list[Any] = []
    if recoverable_only:
        placeholders = ", ".join("?" for _ in RECOVERABLE_SESSION_STATUSES)
        query += f" WHERE status IN ({placeholders})"
        parameters.extend(RECOVERABLE_SESSION_STATUSES)
    query += " ORDER BY updated_at DESC LIMIT ?"
    parameters.append(max(1, limit))

    async with aiosqlite.connect(database) as connection:
        connection.row_factory = aiosqlite.Row
        cursor = await connection.execute(query, parameters)
        rows = await cursor.fetchall()
    return [_row_to_session(row) for row in rows]


async def latest_recoverable_session(
    *,
    path: Path | None = None,
) -> SessionRecord | None:
    sessions = await list_sessions(
        recoverable_only=True,
        limit=1,
        path=path,
    )
    return sessions[0] if sessions else None
