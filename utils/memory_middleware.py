"""Token-safe, within-turn conversation summarization middleware."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    get_buffer_string,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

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
        return self.exact_counter.sample_text_tokens(
            rendered,
            self.trim_tokens_to_summarize,
        )

    @staticmethod
    def _message_text(message: AnyMessage) -> str:
        content = message.content
        return content if isinstance(content, str) else str(content)

    @staticmethod
    def _unique(items: list[str]) -> list[str]:
        return list(dict.fromkeys(item for item in items if item))

    @staticmethod
    def _empty_usage() -> dict[str, int]:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def _collect_message_usage(
        self,
        messages: list[AnyMessage],
    ) -> dict[str, int]:
        totals = self._empty_usage()
        for message in messages:
            usage = getattr(message, "usage_metadata", None)
            if not isinstance(usage, dict):
                continue
            for key in totals:
                value = usage.get(key)
                if isinstance(value, int):
                    totals[key] += value
        if totals["total_tokens"] == 0:
            totals["total_tokens"] = (
                totals["input_tokens"] + totals["output_tokens"]
            )
        return totals

    def _summary_usage(self, response: Any, prompt: str) -> dict[str, int]:
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            totals = {
                key: int(usage.get(key, 0) or 0)
                for key in self._empty_usage()
            }
            if totals["total_tokens"] == 0:
                totals["total_tokens"] = (
                    totals["input_tokens"] + totals["output_tokens"]
                )
            return totals
        input_tokens = self.exact_counter.count_text(prompt)
        output_tokens = self.exact_counter.count_text(response.text)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    @staticmethod
    def _add_usage(
        first: dict[str, int],
        second: dict[str, int],
    ) -> dict[str, int]:
        return {
            key: int(first.get(key, 0)) + int(second.get(key, 0))
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }

    def _previous_context_metrics(
        self,
        messages: list[AnyMessage],
    ) -> dict[str, Any]:
        for message in reversed(messages):
            metrics = getattr(message, "additional_kwargs", {}).get(
                "context_metrics"
            )
            if isinstance(metrics, dict):
                return dict(metrics)
        return {}

    def _extract_constraints(self, goal: str) -> list[str]:
        keywords = (
            "do not",
            "must",
            "only",
            "without",
            "不要",
            "必须",
            "只能",
            "不允许",
            "不得",
            "禁止",
            "保留",
        )
        clauses = re.split(r"(?<=[.!?。！？;；])\s*|\n+", goal)
        return self._unique(
            clause.strip()
            for clause in clauses
            if any(keyword in clause.casefold() for keyword in keywords)
        )

    def _extract_task_state(self, messages: list[AnyMessage]) -> dict[str, Any]:
        task_state: dict[str, Any] = {
            "current_goal": "",
            "constraints": [],
            "pending_actions": [],
            "files_modified": [],
            "rejected_operations": [],
            "status": [],
            "completed_tool_calls": [],
        }
        previous_summary_index = -1

        for index, message in enumerate(messages):
            stored_state = getattr(message, "additional_kwargs", {}).get(
                "task_state"
            )
            if isinstance(stored_state, dict):
                task_state.update(stored_state)
                previous_summary_index = index

        latest_user_index = -1
        for index, message in enumerate(messages):
            if not isinstance(message, HumanMessage):
                continue
            if getattr(message, "additional_kwargs", {}).get("lc_source") == (
                "summarization"
            ):
                continue
            latest_user_index = index

        if latest_user_index >= 0:
            goal = self._message_text(messages[latest_user_index]).strip()
            task_state = {
                "current_goal": goal,
                "constraints": self._extract_constraints(goal),
                "pending_actions": [
                    "Complete the current user goal and provide the requested result."
                ],
                "files_modified": [],
                "rejected_operations": [],
                "status": [],
                "completed_tool_calls": [],
            }

        scan_start = max(previous_summary_index, latest_user_index) + 1
        tool_calls: dict[str, dict[str, Any]] = {}
        for message in messages[scan_start:]:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    call_id = call.get("id")
                    if call_id:
                        tool_calls[call_id] = call
                continue
            if not isinstance(message, ToolMessage):
                continue

            call = tool_calls.get(message.tool_call_id or "", {})
            name = str(call.get("name") or message.name or "unknown")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            target = str(args.get("path") or args.get("query") or "").strip()
            operation = f"{name}: {target}" if target else name
            fingerprint = json.dumps(
                {"tool": name, "args": args},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            result = self._message_text(message).casefold()
            rejected = "user rejected this protected tool operation" in result
            failed = (
                result.startswith("error")
                or "traceback" in result
                or "exit code: 1" in result
                or "timed out" in result
            )

            if rejected:
                task_state["rejected_operations"].append(operation)
                task_state["pending_actions"] = [
                    "Respect the rejected operation and complete the goal without retrying it."
                ]
                continue
            if failed:
                task_state["status"].append(f"Failed: {operation}")
                task_state["pending_actions"] = [
                    "Resolve the recorded failure without repeating an unchanged call."
                ]
                continue

            task_state["completed_tool_calls"].append(fingerprint)
            if name in {"write_file", "replace_code", "delete_file"} and target:
                task_state["files_modified"].append(target)
            if name in {"read_file", "read_pdf"}:
                task_state["status"].append(f"Inspected: {target}")
            elif name in {"search_text", "search_pdf"}:
                task_state["status"].append(f"Searched: {target or '.'}")
            elif name in {"run_python", "run_matlab"}:
                task_state["status"].append(f"Executed: {target}")
            elif name in {"write_file", "replace_code", "delete_file"}:
                task_state["status"].append(f"Changed: {operation}")
            task_state["pending_actions"] = [
                "Use the existing tool results and compressed context to answer. "
                "Do not repeat any entry in completed_tool_calls."
            ]

        for key in (
            "constraints",
            "pending_actions",
            "files_modified",
            "rejected_operations",
            "status",
            "completed_tool_calls",
        ):
            task_state[key] = self._unique(list(task_state.get(key, [])))[-50:]
        return task_state

    def _summary_input(
        self,
        messages: list[AnyMessage],
        task_state: dict[str, Any],
    ) -> str:
        return self.summary_prompt.format(
            task_state=json.dumps(task_state, ensure_ascii=False, indent=2),
            messages=self._render_summary_source(messages),
        ).rstrip()

    def _build_layered_message(
        self,
        task_state: dict[str, Any],
        conversation_memory: str,
        context_metrics: dict[str, Any],
    ) -> HumanMessage:
        task_state_json = json.dumps(
            task_state,
            ensure_ascii=False,
            indent=2,
        )
        return HumanMessage(
            content=(
                "Current Task State (authoritative):\n"
                f"{task_state_json}\n\n"
                "Execution Rule:\n"
                "Entries in completed_tool_calls have already succeeded. Never repeat "
                "an identical tool call; use its result from compressed context.\n\n"
                "Compressed Earlier Context:\n"
                f"{conversation_memory}\n\n"
                "Recent Messages:\n"
                "Any messages following this block are the uncompressed recent history."
            ),
            additional_kwargs={
                "lc_source": "summarization",
                "task_state": task_state,
                "conversation_memory": conversation_memory,
                "context_metrics": context_metrics,
            },
        )

    def _build_context_metrics(
        self,
        messages: list[AnyMessage],
        to_summarize: list[AnyMessage],
        response: Any,
        summary_prompt: str,
        total_tokens: int,
        elapsed_seconds: float,
    ) -> dict[str, Any]:
        previous = self._previous_context_metrics(messages)
        previous_main = previous.get("main_model_compacted_usage", {})
        previous_summary = previous.get("summarizer_usage", {})
        metrics = {
            "compression_count": int(previous.get("compression_count", 0)) + 1,
            "tokens_before_compression": total_tokens,
            "max_tokens_before_compression": max(
                total_tokens,
                int(previous.get("max_tokens_before_compression", 0)),
            ),
            "main_model_compacted_usage": self._add_usage(
                previous_main,
                self._collect_message_usage(to_summarize),
            ),
            "summarizer_usage": self._add_usage(
                previous_summary,
                self._summary_usage(response, summary_prompt),
            ),
            "compression_latency_seconds": round(
                float(previous.get("compression_latency_seconds", 0.0))
                + elapsed_seconds,
                3,
            ),
        }
        return metrics

    def before_model(self, state: dict[str, Any], runtime: Any) -> dict | None:
        messages = state["messages"]
        self._ensure_message_ids(messages)
        compression_started = time.perf_counter()
        total_tokens = self.token_counter(messages)
        if not self._should_summarize(messages, total_tokens):
            return None

        cutoff_index = self._determine_cutoff_index(messages)
        if cutoff_index <= 0:
            return None

        to_summarize, recent_messages = self._partition_messages(
            messages,
            cutoff_index,
        )
        task_state = self._extract_task_state(messages)
        summary_prompt = self._summary_input(to_summarize, task_state)
        response = self._summary_model.invoke(
            summary_prompt,
            config={"metadata": {"lc_source": "summarization"}},
        )
        elapsed_seconds = time.perf_counter() - compression_started
        context_metrics = self._build_context_metrics(
            messages,
            to_summarize,
            response,
            summary_prompt,
            total_tokens,
            elapsed_seconds,
        )
        layered_message = self._build_layered_message(
            task_state,
            response.text.strip(),
            context_metrics,
        )
        context_metrics["tokens_after_compression"] = self.token_counter(
            [layered_message, *recent_messages]
        )
        layered_message = self._build_layered_message(
            task_state,
            response.text.strip(),
            context_metrics,
        )
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                layered_message,
                *recent_messages,
            ]
        }

    async def abefore_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict | None:
        messages = state["messages"]
        self._ensure_message_ids(messages)
        compression_started = time.perf_counter()
        total_tokens = self.token_counter(messages)
        if not self._should_summarize(messages, total_tokens):
            return None

        cutoff_index = self._determine_cutoff_index(messages)
        if cutoff_index <= 0:
            return None

        to_summarize, recent_messages = self._partition_messages(
            messages,
            cutoff_index,
        )
        task_state = self._extract_task_state(messages)
        summary_prompt = self._summary_input(to_summarize, task_state)
        response = await self._summary_model.ainvoke(
            summary_prompt,
            config={"metadata": {"lc_source": "summarization"}},
        )
        elapsed_seconds = time.perf_counter() - compression_started
        context_metrics = self._build_context_metrics(
            messages,
            to_summarize,
            response,
            summary_prompt,
            total_tokens,
            elapsed_seconds,
        )
        layered_message = self._build_layered_message(
            task_state,
            response.text.strip(),
            context_metrics,
        )
        context_metrics["tokens_after_compression"] = self.token_counter(
            [layered_message, *recent_messages]
        )
        layered_message = self._build_layered_message(
            task_state,
            response.text.strip(),
            context_metrics,
        )
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                layered_message,
                *recent_messages,
            ]
        }

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        if not messages_to_summarize:
            return "No previous conversation history."

        task_state = self._extract_task_state(messages_to_summarize)
        response = self._summary_model.invoke(
            self._summary_input(messages_to_summarize, task_state),
            config={"metadata": {"lc_source": "summarization"}},
        )
        return response.text.strip()

    async def _acreate_summary(
        self,
        messages_to_summarize: list[AnyMessage],
    ) -> str:
        if not messages_to_summarize:
            return "No previous conversation history."

        task_state = self._extract_task_state(messages_to_summarize)
        response = await self._summary_model.ainvoke(
            self._summary_input(messages_to_summarize, task_state),
            config={"metadata": {"lc_source": "summarization"}},
        )
        return response.text.strip()
