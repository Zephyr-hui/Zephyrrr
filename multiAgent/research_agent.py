"""Research and durable-memory Agent with checkpointed conversation."""

from __future__ import annotations

import time
import uuid
import hashlib
from typing import Any

from langchain.agents.middleware.types import InputAgentState
from langchain.tools import tool
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from pyfiglet import Figlet

from multiAgent.core.checkpoint_recovery import (
    astream_with_checkpoint_recovery,
)
from multiAgent.core.model import create_agent_runtime
from multiAgent.core.persistence import open_persistent_checkpointer
from multiAgent.prompts.research import RESEARCH_AGENT_PROMPT
from tools.arxiv_tool import arxiv_search
from tools.crossref import crossref_search
from tools.duckduckgo import duck_duck_go_search
from tools.file_tools import read_pdf, search_pdf
from tools.ieee_xplore import ieee_xplore_search
from utils.conversation_memory import (
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)
from utils.markdown_render import render_markdown


@tool("query_db")
def query_research_memory(query: str, top_k: int = 3) -> str:
    """Retrieve relevant long-term memory, loading embeddings only on demand."""

    from retriever import query_db

    return str(
        query_db.invoke(
            {
                "query": query,
                "top_k": top_k,
            }
        )
    )


@tool("add_to_db")
def add_research_memory(
    text: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Persist explicitly requested, verified content in long-term memory.

    The content hash is used as a stable document ID, so checkpoint replay or
    an equivalent repeated request updates the same record instead of creating
    duplicate ChromaDB documents.
    """

    if not text.strip():
        return "Error: memory text must not be empty."

    # Lazy import avoids loading the embedding model until memory is actually
    # read or written.
    from retriever import _store_text

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    memory_metadata = {
        str(key): (
            value
            if isinstance(value, (str, int, float, bool))
            else str(value)
        )
        for key, value in (metadata or {}).items()
        if value is not None
    }
    memory_metadata.setdefault("source", "explicit_research_memory")
    memory_metadata["content_sha256"] = digest
    return _store_text(
        text,
        memory_metadata,
        document_id=f"research-memory-{digest}",
        upsert=True,
    )


RESEARCH_TOOLS = [
    arxiv_search,
    crossref_search,
    ieee_xplore_search,
    duck_duck_go_search,
    search_pdf,
    read_pdf,
    query_research_memory,
    add_research_memory,
]

RECURSION_LIMIT = 1000

_research_checkpointer: Any | None = None
_research_agent: Any | None = None


def create_research_agent(
    *,
    checkpointer: Any | None = None,
) -> Any:
    """Create a Research Agent using the shared multi-Agent model stack."""

    if checkpointer is None:
        raise RuntimeError("Research Agent checkpointer is not configured.")
    return create_agent_runtime(
        tools=RESEARCH_TOOLS,
        system_prompt=RESEARCH_AGENT_PROMPT,
        checkpointer=checkpointer,
    )


def configure_research_checkpointer(checkpointer: Any | None) -> None:
    """Set the process-lifetime saver and invalidate the compiled graph."""

    global _research_agent, _research_checkpointer
    _research_agent = None
    _research_checkpointer = checkpointer


def get_research_agent() -> Any:
    """Lazily create the process-wide Research Agent graph."""

    global _research_agent
    if _research_agent is None:
        if _research_checkpointer is None:
            raise RuntimeError(
                "Research Agent requires a persistent checkpointer."
            )
        _research_agent = create_research_agent(
            checkpointer=_research_checkpointer,
        )
    return _research_agent


def make_config(
    thread_id: str,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Build one LangGraph config for a complete research conversation."""

    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
        "tags": tags or ["multi-agent", "research"],
    }


async def get_checkpoint_messages(
    config: dict[str, Any],
) -> list[AnyMessage]:
    """Read messages currently stored in the research checkpoint."""

    snapshot = await get_research_agent().aget_state(config)
    return list(snapshot.values.get("messages", []))


async def run_research_agent(
    agent_input: InputAgentState,
    thread_id: str,
    *,
    tags: list[str] | None = None,
) -> list[AnyMessage]:
    """Run one research turn and return the checkpointed message history."""

    config = make_config(thread_id, tags)
    agent = get_research_agent()
    async for _ in astream_with_checkpoint_recovery(
        agent,
        agent_input,
        config=config,
        resume_existing_failure=True,
        stream_mode="updates",
        version="v2",
    ):
        pass
    return await get_checkpoint_messages(config)


def render_answer(content: Any) -> None:
    """Render a research answer with a plain-text fallback."""

    text = content if isinstance(content, str) else str(content)
    try:
        print()
        render_markdown(text, title="Zephyrrr Research Agent")
    except Exception:
        print("\nZephyrrr Research Agent | Answer:\n")
        print(text)


async def _run_cli() -> None:
    """Run the Research Agent as a continuous CLI conversation."""

    print(Figlet(font="standard").renderText("Research"))

    conversation_memory_state = new_conversation_memory_state()
    conversation_thread_id = str(uuid.uuid4())

    def flush_memory_tail() -> None:
        nonlocal conversation_memory_state

        conversation_memory_state, saved = flush_conversation_memory(
            conversation_memory_state,
            reason="session_end",
        )
        if saved:
            print("Research conversation memory saved to ChromaDB.")
        elif conversation_memory_state.get("pending_messages"):
            print(
                "Research conversation memory could not be saved: "
                f"{conversation_memory_state.get('last_error')}"
            )

    print(
        "\nResearch Agent is ready."
        "\nType 'exit' or 'quit' to end the conversation.\n"
    )

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            flush_memory_tail()
            print("Conversation ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            flush_memory_tail()
            print("Conversation ended.")
            break

        turn_messages = [HumanMessage(content=user_input)]

        while True:
            started_at = time.perf_counter()
            print("\nResearch Agent | Gathering and synthesizing...\n")

            try:
                messages = await run_research_agent(
                    {"messages": turn_messages},
                    conversation_thread_id,
                    tags=["multi-agent", "research", "cli"],
                )
                elapsed = time.perf_counter() - started_at
                print(f"\nResearch Agent | Completed ({elapsed:.1f}s).")

                final = messages[-1].content if messages else ""
                render_answer(final)
                conversation_memory_state, saved = record_conversation_exchange(
                    conversation_memory_state,
                    user_input,
                    final if isinstance(final, str) else str(final),
                )
                if saved:
                    print("Research memory checkpoint saved to ChromaDB.")
                break

            except GraphRecursionError:
                elapsed = time.perf_counter() - started_at
                print(
                    "\nResearch Agent | Recursion limit reached "
                    f"({elapsed:.1f}s)."
                )
                choice = input(
                    "Continue this research task? [y/N]: "
                ).strip().lower()
                if choice != "y":
                    print("Current research task stopped; checkpoint retained.")
                    break

                turn_messages = [
                    HumanMessage(
                        content=(
                            "Continue the unfinished research from the existing "
                            "conversation checkpoint. Do not restart or repeat "
                            "completed searches."
                        )
                    )
                ]

            except KeyboardInterrupt:
                print("\nCurrent research task interrupted; checkpoint retained.")
                break

            except Exception:
                flush_memory_tail()
                raise


async def main() -> None:
    """Run the standalone Research CLI with persistent checkpoints."""

    async with open_persistent_checkpointer() as checkpointer:
        configure_research_checkpointer(checkpointer)
        try:
            await _run_cli()
        finally:
            configure_research_checkpointer(None)


if __name__ == "__main__":
    asyncio.run(main())
