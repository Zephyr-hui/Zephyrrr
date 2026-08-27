"""Token-safe, within-turn conversation summarization middleware."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AnyMessage, get_buffer_string

from utils.token_counter import DeepSeekTokenCounter


class TokenSafeSummarizationMiddleware(SummarizationMiddleware):
    """Extend LangChain summarization for a single oversized latest message.

    LangChain normally preserves the newest message (and connected AI/tool
    pair). If that pair alone is larger than the retention budget, preserving
    it can still overflow the next model call. In that exceptional case this
    middleware summarizes the complete state and exact-token-trims the rendered
    summary source instead.
    """

    def __init__(
        self,
        *args: Any,
        exact_counter: DeepSeekTokenCounter,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, token_counter=exact_counter, **kwargs)
        self.exact_counter = exact_counter

    def _determine_cutoff_index(self, messages: list[AnyMessage]) -> int:
        cutoff = super()._determine_cutoff_index(messages)
        keep_kind, keep_value = self.keep

        if cutoff == 0:
            # This method is called only after the trigger fired. A zero cutoff
            # therefore means one indivisible recent message/pair is too large.
            return len(messages)

        if keep_kind == "tokens":
            preserved_tokens = self.token_counter(messages[cutoff:])
            if preserved_tokens > int(keep_value):
                return len(messages)

        return cutoff

    def _render_summary_source(self, messages: list[AnyMessage]) -> str:
        rendered = get_buffer_string(messages, format="xml")
        if self.trim_tokens_to_summarize is None:
            return rendered
        return self.exact_counter.keep_last_text_tokens(
            rendered,
            self.trim_tokens_to_summarize,
        )

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        if not messages_to_summarize:
            return "No previous conversation history."

        rendered = self._render_summary_source(messages_to_summarize)
        response = self._summary_model.invoke(
            self.summary_prompt.format(messages=rendered).rstrip(),
            config={"metadata": {"lc_source": "summarization"}},
        )
        return response.text.strip()

    async def _acreate_summary(
        self,
        messages_to_summarize: list[AnyMessage],
    ) -> str:
        if not messages_to_summarize:
            return "No previous conversation history."

        rendered = self._render_summary_source(messages_to_summarize)
        response = await self._summary_model.ainvoke(
            self.summary_prompt.format(messages=rendered).rstrip(),
            config={"metadata": {"lc_source": "summarization"}},
        )
        return response.text.strip()
