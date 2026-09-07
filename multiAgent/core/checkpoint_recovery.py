"""Resume failed multi-Agent graph steps from their latest checkpoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import ToolMessage

from multiAgent.core.model import is_transient_llm_error


CHECKPOINT_RECOVERY_ATTEMPTS = 1

logger = logging.getLogger(__name__)


class CheckpointRecoveryExhausted(RuntimeError):
    """A resumed checkpoint failed again and remains available for later."""

    checkpoint_recovery_exhausted = True


def _snapshot_can_resume(snapshot: Any) -> bool:
    return bool(getattr(snapshot, "next", ()))


def _snapshot_has_failed_task(snapshot: Any) -> bool:
    return any(
        bool(getattr(task, "error", None))
        for task in getattr(snapshot, "tasks", ())
    )


def _checkpoint_message_counts(snapshot: Any) -> tuple[int, int]:
    values = getattr(snapshot, "values", {}) or {}
    messages = list(values.get("messages", []))
    tool_messages = sum(isinstance(message, ToolMessage) for message in messages)
    return len(messages), tool_messages


def _log_recovery(snapshot: Any, recovery_number: int) -> None:
    message_count, tool_count = _checkpoint_message_counts(snapshot)
    logger.warning(
        "Resuming transient LLM failure from checkpoint (%d/%d): "
        "%d messages retained, including %d completed ToolMessages; next=%s",
        recovery_number,
        CHECKPOINT_RECOVERY_ATTEMPTS,
        message_count,
        tool_count,
        getattr(snapshot, "next", ()),
    )


def _raise_exhausted(error: Exception) -> None:
    raise CheckpointRecoveryExhausted(
        "LLM checkpoint recovery failed again; the latest checkpoint was "
        "retained and the completed tools must not be replayed."
    ) from error


def stream_with_checkpoint_recovery(
    graph: Any,
    graph_input: Any,
    *,
    config: dict[str, Any],
    resume_existing_failure: bool = False,
    **stream_kwargs: Any,
) -> Iterator[Any]:
    """Stream synchronously, resuming a transient failure with input=None."""

    current_input = graph_input
    recoveries = 0
    if resume_existing_failure and current_input is not None:
        snapshot = graph.get_state(config)
        if (
            _snapshot_can_resume(snapshot)
            and _snapshot_has_failed_task(snapshot)
        ):
            _log_recovery(snapshot, 1)
            current_input = None
            recoveries = 1
    while True:
        try:
            yield from graph.stream(
                current_input,
                config=config,
                **stream_kwargs,
            )
            return
        except Exception as error:
            if not is_transient_llm_error(error):
                raise
            if recoveries >= CHECKPOINT_RECOVERY_ATTEMPTS:
                _raise_exhausted(error)

            snapshot = graph.get_state(config)
            if not _snapshot_can_resume(snapshot):
                raise

            recoveries += 1
            _log_recovery(snapshot, recoveries)
            current_input = None


async def _aget_state(graph: Any, config: dict[str, Any]) -> Any:
    aget_state = getattr(graph, "aget_state", None)
    if aget_state is not None:
        return await aget_state(config)
    return graph.get_state(config)


async def astream_with_checkpoint_recovery(
    graph: Any,
    graph_input: Any,
    *,
    config: dict[str, Any],
    resume_existing_failure: bool = False,
    **stream_kwargs: Any,
) -> AsyncIterator[Any]:
    """Stream asynchronously, resuming a transient failure with input=None."""

    current_input = graph_input
    recoveries = 0
    if resume_existing_failure and current_input is not None:
        snapshot = await _aget_state(graph, config)
        if (
            _snapshot_can_resume(snapshot)
            and _snapshot_has_failed_task(snapshot)
        ):
            _log_recovery(snapshot, 1)
            current_input = None
            recoveries = 1
    while True:
        try:
            async for chunk in graph.astream(
                current_input,
                config=config,
                **stream_kwargs,
            ):
                yield chunk
            return
        except Exception as error:
            if not is_transient_llm_error(error):
                raise
            if recoveries >= CHECKPOINT_RECOVERY_ATTEMPTS:
                _raise_exhausted(error)

            snapshot = await _aget_state(graph, config)
            if not _snapshot_can_resume(snapshot):
                raise

            recoveries += 1
            _log_recovery(snapshot, recoveries)
            current_input = None


async def ainvoke_with_checkpoint_recovery(
    graph: Any,
    graph_input: Any,
    *,
    config: dict[str, Any],
) -> Any:
    """Invoke asynchronously and resume only the failed checkpointed step."""

    current_input = graph_input
    recoveries = 0
    while True:
        try:
            return await graph.ainvoke(current_input, config=config)
        except Exception as error:
            if not is_transient_llm_error(error):
                raise
            if recoveries >= CHECKPOINT_RECOVERY_ATTEMPTS:
                _raise_exhausted(error)

            snapshot = await _aget_state(graph, config)
            if not _snapshot_can_resume(snapshot):
                raise

            recoveries += 1
            _log_recovery(snapshot, recoveries)
            current_input = None
