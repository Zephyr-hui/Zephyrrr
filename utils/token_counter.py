"""Exact DeepSeek V4 token counting for Agent messages.

The counter renders the complete OpenAI-compatible conversation (including
tool definitions and tool calls) with DeepSeek V4's chat template before
counting token IDs.  This is intentionally different from counting characters
or encoding each message's text independently, both of which miss protocol
tokens and tool-call markup.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.messages.utils import convert_to_openai_messages
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool


DEFAULT_TOKENIZER_REPOSITORY = "deepseek-ai/DeepSeek-V4-Flash"
# DeepSeek's HF discussion PR bundles a Jinja template equivalent to its
# reference V4 encoder. This can be overridden when the template lands on main.
DEFAULT_TOKENIZER_REVISION = "refs/pr/16"


@lru_cache(maxsize=1)
def load_deepseek_tokenizer():
    """Load and cache the tokenizer without loading any model weights."""

    # On Windows without Developer Mode, Hugging Face falls back to ordinary
    # cache copies. This is safe for the small tokenizer files; suppress only
    # the repeated symlink capability warning it emits in that situation.
    os.environ.setdefault(
        "HF_HUB_DISABLE_SYMLINKS_WARNING",
        "1",
    )

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Accurate token counting requires transformers. "
            "Run: pip install -r requirements.txt"
        ) from exc

    repository = os.getenv(
        "DEEPSEEK_TOKENIZER_REPOSITORY",
        DEFAULT_TOKENIZER_REPOSITORY,
    )
    revision = os.getenv(
        "DEEPSEEK_TOKENIZER_REVISION",
        DEFAULT_TOKENIZER_REVISION,
    ).strip()

    kwargs: dict[str, Any] = {}
    if revision:
        kwargs["revision"] = revision

    try:
        return AutoTokenizer.from_pretrained(repository, **kwargs)
    except Exception as exc:  # pragma: no cover - network/cache dependent
        raise RuntimeError(
            "Unable to load the DeepSeek V4 tokenizer. The first run needs "
            "network access so its small tokenizer files can be cached. "
            "You may also set DEEPSEEK_TOKENIZER_REPOSITORY and "
            "DEEPSEEK_TOKENIZER_REVISION to a local tokenizer directory."
        ) from exc


def _token_length(token_ids: Any) -> int:
    """Return the sequence length for list, tensor, or array token output."""

    # transformers 5 returns BatchEncoding from apply_chat_template, whereas
    # older versions return a plain list of IDs.
    if isinstance(token_ids, Mapping):
        if "input_ids" not in token_ids:
            raise TypeError("Tokenizer output does not contain input_ids")
        return _token_length(token_ids["input_ids"])

    shape = getattr(token_ids, "shape", None)
    if shape is not None and len(shape):
        return int(shape[-1])

    if isinstance(token_ids, Sequence):
        if token_ids and isinstance(token_ids[0], Sequence):
            return len(token_ids[0])
        return len(token_ids)

    token_ids = list(token_ids)
    return len(token_ids)


class DeepSeekTokenCounter:
    """Callable exact counter accepted by LangChain's summary middleware."""

    def __init__(
        self,
        tools: Sequence[BaseTool] = (),
        *,
        system_prompt: str | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._tools = [convert_to_openai_tool(tool) for tool in tools]
        self._system_prompt = system_prompt

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_deepseek_tokenizer()
        return self._tokenizer

    def __call__(self, messages: Iterable[BaseMessage | Any]) -> int:
        message_list = list(messages)
        # create_agent keeps its fixed system prompt on ModelRequest rather
        # than in state["messages"], so add it here to count the actual input.
        if self._system_prompt:
            message_list.insert(
                0,
                SystemMessage(content=self._system_prompt),
            )
        openai_messages = convert_to_openai_messages(
            message_list,
            text_format="string",
        )

        template_options: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "thinking_mode": os.getenv(
                "DEEPSEEK_THINKING_MODE",
                "thinking",
            ),
        }
        if self._tools:
            template_options["tools"] = self._tools

        try:
            token_ids = self.tokenizer.apply_chat_template(
                openai_messages,
                **template_options,
            )
        except Exception as exc:
            raise RuntimeError(
                "DeepSeek V4 chat-template token counting failed; refusing "
                "to fall back to an inaccurate character estimate."
            ) from exc

        return _token_length(token_ids)

    def count_text(self, text: str) -> int:
        """Count already-rendered plain text without chat protocol markup."""

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )
        return _token_length(token_ids)

    def keep_last_text_tokens(self, text: str, max_tokens: int) -> str:
        """Keep the newest exact-token slice of a very large rendered history."""

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )
        input_ids = (
            token_ids["input_ids"]
            if isinstance(token_ids, Mapping)
            else token_ids
        )
        if len(input_ids) <= max_tokens:
            return text
        return self.tokenizer.decode(
            input_ids[-max_tokens:],
            skip_special_tokens=False,
        )

    def sample_text_tokens(self, text: str, max_tokens: int) -> str:
        """Keep representative beginning, middle, and ending token slices."""

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )
        input_ids = (
            token_ids["input_ids"]
            if isinstance(token_ids, Mapping)
            else token_ids
        )
        if len(input_ids) <= max_tokens:
            return text

        slice_size = max(1, (max_tokens - 100) // 3)
        middle_start = max(0, (len(input_ids) - slice_size) // 2)
        slices = (
            input_ids[:slice_size],
            input_ids[middle_start:middle_start + slice_size],
            input_ids[-slice_size:],
        )
        labels = (
            "[BEGINNING SLICE]",
            "[MIDDLE SLICE]",
            "[ENDING SLICE]",
        )
        return "\n\n".join(
            f"{label}\n"
            + self.tokenizer.decode(ids, skip_special_tokens=False)
            for label, ids in zip(labels, slices, strict=True)
        )


def count_text_tokens(text: str) -> int:
    """Count plain text with the same DeepSeek V4 tokenizer."""

    token_ids = load_deepseek_tokenizer().encode(
        text,
        add_special_tokens=False,
    )
    return _token_length(token_ids)
