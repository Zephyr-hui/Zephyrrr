"""Shared model and Agent construction for the multi-Agent system."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Literal

# Avoid a non-actionable Hugging Face cache warning on Windows hosts without
# symlink support. Specialized Agents may lazily load embedding/tokenizer data.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langchain_deepseek import ChatDeepSeek

from utils.memory_middleware import TokenSafeSummarizationMiddleware
from utils.token_counter import DeepSeekTokenCounter


load_dotenv()

DEFAULT_TEMPERATURE = 0.3
SUMMARY_TEMPERATURE = 0.1
SUMMARY_MAX_TOKENS = 16_000

HISTORY_TOKEN_LIMIT = 800_000
HISTORY_TOKENS_TO_KEEP = 100_000
SUMMARY_INPUT_TOKEN_LIMIT = 750_000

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
) -> ChatDeepSeek:
    """Create one DeepSeek chat model shared by specialized Agents."""

    kwargs: dict[str, Any] = {
        "model": get_model_name(),
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if thinking is not None:
        kwargs["extra_body"] = {
            "thinking": {"type": thinking},
        }
    return ChatDeepSeek(**kwargs)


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
