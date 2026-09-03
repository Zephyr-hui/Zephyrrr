"""Shared model and Agent construction for the multi-Agent system."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from collections.abc import Sequence
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, Literal, TypeVar

# Avoid a non-actionable Hugging Face cache warning on Windows hosts without
# symlink support. Specialized Agents may lazily load embedding/tokenizer data.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
import httpx
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langchain_deepseek import ChatDeepSeek
import openai
from pydantic import ValidationError

from utils.memory_middleware import TokenSafeSummarizationMiddleware
from utils.token_counter import DeepSeekTokenCounter


load_dotenv()

DEFAULT_TEMPERATURE = 0.3
SUMMARY_TEMPERATURE = 0.1
SUMMARY_MAX_TOKENS = 16_000

HISTORY_TOKEN_LIMIT = 800_000
HISTORY_TOKENS_TO_KEEP = 100_000
SUMMARY_INPUT_TOKEN_LIMIT = 750_000

LLM_MAX_RETRIES = 4
LLM_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0)
TRANSIENT_HTTP_STATUS_CODES = {
    408,
    409,
    425,
    429,
    500,
    502,
    503,
    504,
}

_T = TypeVar("_T")
logger = logging.getLogger(__name__)

MEMORY_SUMMARY_PROMPT = """
The current task state below is maintained separately and is authoritative.
Do not rewrite, reinterpret, or replace it in the conversation memory.

Current task state:
{task_state}

If completed_tool_calls is non-empty, treat those calls as successful and do
not recommend or imply that the same call should run again. When their results
contain the facts needed for the current goal, make the conversation memory
explicit enough that the main model can answer immediately.

Convert the older conversation below into compact durable conversation memory.
Preserve relevant findings, decisions, implementation details, tool results,
errors, verification results, and background needed to complete the current
goal. Remove filler and avoid duplicating the task state. Respond only with
the compressed earlier context.

Older conversation and tool-result samples:
{messages}
"""


def _exception_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield one exception and its explicit causes without looping forever."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_tool_schema_error(error: BaseException) -> bool:
    """Recognize local tool/structured schema failures as non-retryable."""

    for item in _exception_chain(error):
        if isinstance(item, ValidationError):
            return True
        name = type(item).__name__.casefold()
        message = str(item).casefold()
        if "schemaerror" in name:
            return True
        if "schema" in message and any(
            marker in message
            for marker in (
                "tool",
                "function",
                "invalid",
                "validation",
            )
        ):
            return True
    return False


def is_transient_llm_error(error: BaseException) -> bool:
    """Return whether an LLM failure is safe to retry after backoff."""

    if getattr(error, "checkpoint_recovery_exhausted", False):
        return False
    chain = list(_exception_chain(error))
    if any(isinstance(item, (TypeError, KeyError)) for item in chain):
        return False
    if _is_tool_schema_error(error):
        return False

    transient_types = (
        TimeoutError,
        ConnectionError,
        socket.gaierror,
        httpx.TransportError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.RateLimitError,
        openai.InternalServerError,
    )
    for item in chain:
        if isinstance(item, transient_types):
            return True

        status_code = getattr(item, "status_code", None)
        if status_code is None:
            response = getattr(item, "response", None)
            status_code = getattr(response, "status_code", None)
        if status_code in TRANSIENT_HTTP_STATUS_CODES:
            return True

    return False


def _retry_delay(retry_number: int) -> float:
    index = min(retry_number - 1, len(LLM_BACKOFF_SECONDS) - 1)
    return LLM_BACKOFF_SECONDS[index]


def run_with_llm_retry(
    operation: Callable[[], _T],
    *,
    max_retries: int = LLM_MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> _T:
    """Run one synchronous LLM request with bounded transient retries."""

    retries = 0
    while True:
        try:
            return operation()
        except Exception as error:
            if retries >= max_retries or not is_transient_llm_error(error):
                raise
            retries += 1
            delay = _retry_delay(retries)
            logger.warning(
                "Transient LLM error (%s); retry %d/%d in %.1fs",
                type(error).__name__,
                retries,
                max_retries,
                delay,
            )
            sleep(delay)


async def run_with_llm_retry_async(
    operation: Callable[[], Awaitable[_T]],
    *,
    max_retries: int = LLM_MAX_RETRIES,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> _T:
    """Run one asynchronous LLM request with bounded transient retries."""

    retries = 0
    while True:
        try:
            return await operation()
        except Exception as error:
            if retries >= max_retries or not is_transient_llm_error(error):
                raise
            retries += 1
            delay = _retry_delay(retries)
            logger.warning(
                "Transient LLM error (%s); retry %d/%d in %.1fs",
                type(error).__name__,
                retries,
                max_retries,
                delay,
            )
            await sleep(delay)


class RetryingChatDeepSeek(ChatDeepSeek):
    """DeepSeek model with retries limited to transient request failures."""

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        if self.streaming:
            return parent._generate(*args, **kwargs)
        return run_with_llm_retry(
            lambda: parent._generate(*args, **kwargs)
        )

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        if self.streaming:
            return await parent._agenerate(*args, **kwargs)

        async def call() -> Any:
            return await parent._agenerate(*args, **kwargs)

        return await run_with_llm_retry_async(call)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        retries = 0
        while True:
            yielded = False
            try:
                for chunk in super()._stream(*args, **kwargs):
                    yielded = True
                    yield chunk
                return
            except Exception as error:
                if (
                    yielded
                    or retries >= LLM_MAX_RETRIES
                    or not is_transient_llm_error(error)
                ):
                    raise
                retries += 1
                delay = _retry_delay(retries)
                logger.warning(
                    "Transient streaming LLM error (%s); retry %d/%d in %.1fs",
                    type(error).__name__,
                    retries,
                    LLM_MAX_RETRIES,
                    delay,
                )
                time.sleep(delay)

    async def _astream(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        retries = 0
        while True:
            yielded = False
            try:
                async for chunk in super()._astream(*args, **kwargs):
                    yielded = True
                    yield chunk
                return
            except Exception as error:
                if (
                    yielded
                    or retries >= LLM_MAX_RETRIES
                    or not is_transient_llm_error(error)
                ):
                    raise
                retries += 1
                delay = _retry_delay(retries)
                logger.warning(
                    "Transient streaming LLM error (%s); retry %d/%d in %.1fs",
                    type(error).__name__,
                    retries,
                    LLM_MAX_RETRIES,
                    delay,
                )
                await asyncio.sleep(delay)


def get_model_name() -> str:
    """Return the configured DeepSeek model name or fail with a clear error."""

    model_name = os.getenv("DEEPSEEK_MODEL")
    if not model_name:
        raise ValueError("DEEPSEEK_MODEL is not set in .env")
    return model_name


def create_llm(
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int | None = None,
    thinking: Literal["enabled", "disabled"] | None = None,
) -> RetryingChatDeepSeek:
    """Create one DeepSeek chat model shared by specialized Agents."""

    kwargs: dict[str, Any] = {
        "model": get_model_name(),
        "temperature": temperature,
        # Disable SDK-level retries so this module owns the exact 1/2/4/8s
        # schedule and exception filtering.
        "max_retries": 0,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if thinking is not None:
        kwargs["extra_body"] = {
            "thinking": {"type": thinking},
        }
    return RetryingChatDeepSeek(**kwargs)


def create_summarization_middleware(
    tools: Sequence[Any],
    system_prompt: str,
    *,
    trigger_tokens: int = HISTORY_TOKEN_LIMIT,
    keep_tokens: int = HISTORY_TOKENS_TO_KEEP,
    summary_input_tokens: int = SUMMARY_INPUT_TOKEN_LIMIT,
) -> AgentMiddleware[Any, Any, Any]:
    """Build the shared layered-context compression middleware."""

    summary_llm = create_llm(
        temperature=SUMMARY_TEMPERATURE,
        max_tokens=SUMMARY_MAX_TOKENS,
    )
    exact_counter = DeepSeekTokenCounter(
        list(tools),
        system_prompt=system_prompt,
    )
    return TokenSafeSummarizationMiddleware(
        model=summary_llm,
        trigger=("tokens", trigger_tokens),
        keep=("tokens", keep_tokens),
        exact_counter=exact_counter,
        summary_prompt=MEMORY_SUMMARY_PROMPT,
        trim_tokens_to_summarize=summary_input_tokens,
    )


def create_agent_runtime(
    *,
    tools: Sequence[Any],
    system_prompt: str,
    checkpointer: Any | None = None,
    middleware: Sequence[AgentMiddleware[Any, Any, Any]] | None = None,
    enable_summarization: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Any:
    """Create a specialized Agent while sharing model/context configuration."""

    tool_list = list(tools)
    agent_middleware = list(middleware or [])
    if enable_summarization:
        agent_middleware.insert(
            0,
            create_summarization_middleware(
                tool_list,
                system_prompt,
            ),
        )

    return create_agent(
        model=create_llm(temperature=temperature),
        tools=tool_list,
        system_prompt=system_prompt,
        middleware=agent_middleware,
        checkpointer=checkpointer,
    )
