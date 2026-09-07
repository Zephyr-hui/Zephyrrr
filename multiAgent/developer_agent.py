"""Hybrid Developer Agent using MCP reads and protected local mutations."""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.types import InputAgentState
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pyfiglet import Figlet

from multiAgent.core.checkpoint_recovery import (
    astream_with_checkpoint_recovery,
)
from multiAgent.core.model import create_agent_runtime
from multiAgent.core.side_effect_recovery import SideEffectRecoveryMiddleware
from multiAgent.core.persistence import open_persistent_checkpointer
from multiAgent.prompts.developer import DEVELOPER_AGENT_PROMPT
from tools import file_tools, matlab_tools
from tools.file_tools import (
    delete_file,
    replace_code,
    run_python,
    write_file,
)
from tools.matlab_tools import run_matlab
from utils.approval_policy import action_arguments, protected_action_name
from utils.conversation_memory import (
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)
from utils.markdown_render import render_markdown


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER_PATH = PROJECT_ROOT / "MCP" / "workspace_mcp_server.py"

REQUIRED_MCP_TOOLS = {
    "mcp_list_files",
    "mcp_search_text",
    "mcp_read_file",
}

LOCAL_DEVELOPER_TOOLS = [
    write_file,
    replace_code,
    delete_file,
    run_python,
    run_matlab,
]

PROTECTED_LOCAL_TOOLS = {
    tool.name: {
        "allowed_decisions": ["approve", "reject"],
    }
    for tool in LOCAL_DEVELOPER_TOOLS
}

RECURSION_LIMIT = 1000

ApprovalDecision = Literal["approve", "reject"]
ApprovalDecisionProvider = Callable[[dict[str, Any]], ApprovalDecision]

_developer_checkpointer: Any | None = None
_developer_agent: Any | None = None
_workspace_mcp_client: MultiServerMCPClient | None = None
_workspace_mcp_tools: list[Any] | None = None


def auto_approve_local_operations() -> bool:
    """Return whether protected local tools should bypass HITL entirely."""

    return os.getenv(
        "AUTO_APPROVE_FILE_CHANGES",
        "false",
    ).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


def workspace_mcp_connection() -> dict[str, Any]:
    """Build the stdio connection and explicitly forward the workspace."""

    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(MCP_SERVER_PATH)],
        "env": {
            "AGENT_WORKSPACE": os.getenv(
                "AGENT_WORKSPACE",
                str(PROJECT_ROOT),
            ),
        },
    }


def configure_local_workspace() -> Path:
    """Point local mutation tools at the same workspace used by MCP."""

    workspace = Path(
        os.getenv(
            "AGENT_WORKSPACE",
            str(PROJECT_ROOT),
        )
    ).expanduser().resolve()
    file_tools.WORKSPACE_ROOT = workspace
    matlab_tools.WORKSPACE_ROOT = workspace
    return workspace


def get_workspace_mcp_client() -> MultiServerMCPClient:
    """Return the reusable workspace MCP client configuration."""

    global _workspace_mcp_client
    if _workspace_mcp_client is None:
        _workspace_mcp_client = MultiServerMCPClient(
            {"workspace": workspace_mcp_connection()}
        )
    return _workspace_mcp_client


async def load_workspace_mcp_tools() -> list[Any]:
    """Load and validate the Developer Agent's read-only MCP tools."""

    global _workspace_mcp_tools
    if _workspace_mcp_tools is not None:
        return list(_workspace_mcp_tools)

    tools = select_workspace_mcp_tools(
        list(await get_workspace_mcp_client().get_tools())
    )
    _workspace_mcp_tools = tools
    return list(tools)


def select_workspace_mcp_tools(
    tools: Sequence[Any],
) -> list[Any]:
    """Keep only the approved MCP read surface and reject missing tools."""

    selected = [
        tool
        for tool in tools
        if tool.name in REQUIRED_MCP_TOOLS
    ]
    names = {tool.name for tool in selected}
    missing = sorted(REQUIRED_MCP_TOOLS - names)
    if missing:
        raise RuntimeError(
            "Workspace MCP server is missing required tools: "
            + ", ".join(missing)
        )
    return selected


def compose_developer_tools(
    mcp_tools: Sequence[Any],
) -> list[Any]:
    """Combine MCP inspection tools with the five protected local tools."""

    return [
        *select_workspace_mcp_tools(mcp_tools),
        *LOCAL_DEVELOPER_TOOLS,
    ]


async def create_developer_agent(
    *,
    checkpointer: Any | None = None,
    mcp_tools: Sequence[Any] | None = None,
) -> Any:
    """Create the hybrid Developer Agent with shared model configuration."""

    if checkpointer is None:
        raise RuntimeError("Developer Agent checkpointer is not configured.")
    configure_local_workspace()
    remote_tools = (
        list(mcp_tools)
        if mcp_tools is not None
        else await load_workspace_mcp_tools()
    )
    remote_tools = select_workspace_mcp_tools(remote_tools)

    middleware = []
    if not auto_approve_local_operations():
        middleware.append(
            HumanInTheLoopMiddleware(
                interrupt_on=PROTECTED_LOCAL_TOOLS,
                description_prefix=(
                    "Workspace modification or code execution requires approval"
                ),
            )
        )
    # Keep this inside HumanInTheLoopMiddleware so registry entries are made
    # only after approval. Completed entries short-circuit the real tool call.
    middleware.append(SideEffectRecoveryMiddleware())

    return create_agent_runtime(
        tools=compose_developer_tools(remote_tools),
        system_prompt=DEVELOPER_AGENT_PROMPT,
        checkpointer=checkpointer,
        middleware=middleware,
    )


def configure_developer_checkpointer(checkpointer: Any | None) -> None:
    """Set the process-lifetime saver and invalidate the compiled graph."""

    global _developer_agent, _developer_checkpointer
    _developer_agent = None
    _developer_checkpointer = checkpointer


async def get_developer_agent() -> Any:
    """Lazily create the process-wide Developer Agent graph."""

    global _developer_agent
    if _developer_agent is None:
        if _developer_checkpointer is None:
            raise RuntimeError(
                "Developer Agent requires a persistent checkpointer."
            )
        _developer_agent = await create_developer_agent(
            checkpointer=_developer_checkpointer,
        )
    return _developer_agent


def make_config(
    thread_id: str,
    tags: list[str] | None = None,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Build a LangGraph config for one developer conversation."""

    return {
        "configurable": {
            "thread_id": thread_id,
            "turn_id": turn_id or "standalone-turn",
        },
        "recursion_limit": RECURSION_LIMIT,
        "tags": tags or ["multi-agent", "developer"],
    }


async def get_checkpoint_messages(
    config: dict[str, Any],
) -> list[AnyMessage]:
    """Read messages currently stored in the Developer checkpoint."""

    snapshot = await (await get_developer_agent()).aget_state(config)
    return list(snapshot.values.get("messages", []))


async def run_developer_agent(
    agent_input: InputAgentState | Command,
    thread_id: str,
    *,
    tags: list[str] | None = None,
    turn_id: str | None = None,
) -> tuple[list[AnyMessage], dict[str, Any] | None]:
    """Run until completion or HITL interruption for Supervisor integration."""

    config = make_config(thread_id, tags, turn_id)
    interrupt_value: dict[str, Any] | None = None
    agent = await get_developer_agent()

    async for chunk in astream_with_checkpoint_recovery(
        agent,
        agent_input,
        config=config,
        resume_existing_failure=True,
        stream_mode="updates",
        version="v2",
    ):
        if chunk.get("type") != "updates":
            continue
        data = chunk.get("data", {})
        interrupts = data.get("__interrupt__")
        if interrupts:
            interrupt_value = interrupts[0].value

    return await get_checkpoint_messages(config), interrupt_value


async def run_developer_agent_with_approvals(
    agent_input: InputAgentState,
    thread_id: str,
    decision_provider: ApprovalDecisionProvider,
    *,
    turn_id: str | None = None,
    approved_tools: set[str] | None = None,
    tags: list[str] | None = None,
) -> tuple[list[AnyMessage], set[str]]:
    """Resolve local-tool approvals, caching non-delete tools for one turn."""

    approved = set(approved_tools or set())
    messages, interrupt = await run_developer_agent(
        agent_input,
        thread_id,
        tags=tags,
        turn_id=turn_id,
    )

    while interrupt:
        decisions: list[dict[str, str]] = []
        for action in interrupt.get("action_requests", []):
            tool_name = protected_action_name(action)

            if tool_name in approved and tool_name != "delete_file":
                decision: ApprovalDecision = "approve"
            else:
                decision = decision_provider(action)

            if decision == "approve":
                decisions.append({"type": "approve"})
                if tool_name != "delete_file":
                    approved.add(tool_name)
            else:
                decisions.append(
                    {
                        "type": "reject",
                        "message": (
                            "User rejected this protected tool operation. "
                            "Do not retry it unless explicitly requested."
                        ),
                    }
                )

        messages, interrupt = await run_developer_agent(
            Command(resume={"decisions": decisions}),
            thread_id,
            tags=tags,
            turn_id=turn_id,
        )

    return messages, approved


def render_answer(content: Any) -> None:
    """Render a developer answer with a plain-text fallback."""

    text = content if isinstance(content, str) else str(content)
    try:
        print()
        render_markdown(text, title="Zephyrrr Developer Agent")
    except Exception:
        print("\nZephyrrr Developer Agent | Answer:\n")
        print(text)


async def _run_cli() -> None:
    """Run the hybrid Developer Agent as a continuous CLI conversation."""

    print(Figlet(font="standard").renderText("Developer"))

    conversation_memory_state = new_conversation_memory_state()
    conversation_thread_id = str(uuid.uuid4())

    def flush_memory_tail() -> None:
        nonlocal conversation_memory_state

        conversation_memory_state, saved = flush_conversation_memory(
            conversation_memory_state,
            reason="session_end",
        )
        if saved:
            print("Developer conversation memory saved to ChromaDB.")
        elif conversation_memory_state.get("pending_messages"):
            print(
                "Developer conversation memory could not be saved: "
                f"{conversation_memory_state.get('last_error')}"
            )

    def prompt_for_decision(action: dict[str, Any]) -> ApprovalDecision:
        tool_name = protected_action_name(action)
        target = action_arguments(action).get("path") or "Not specified"
        print(
            "\nTool operation requires approval"
            f"\nTool: {tool_name}"
            f"\nTarget: {target}"
        )
        choice = input("Approve this operation? [y/N]: ").strip().lower()
        return "approve" if choice == "y" else "reject"

    mcp_tool_names = [tool.name for tool in await load_workspace_mcp_tools()]
    print("Loaded MCP tools: " + ", ".join(sorted(mcp_tool_names)))
    print(
        "\nDeveloper Agent is ready."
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
        turn_id = str(uuid.uuid4())
        approved_tools: set[str] = set()

        while True:
            started_at = time.perf_counter()
            print("\nDeveloper Agent | Inspecting and implementing...\n")

            try:
                messages, approved_tools = (
                    await run_developer_agent_with_approvals(
                        {"messages": turn_messages},
                        conversation_thread_id,
                        prompt_for_decision,
                        turn_id=turn_id,
                        approved_tools=approved_tools,
                        tags=["multi-agent", "developer", "cli"],
                    )
                )
                elapsed = time.perf_counter() - started_at
                print(f"\nDeveloper Agent | Completed ({elapsed:.1f}s).")

                final = messages[-1].content if messages else ""
                render_answer(final)
                conversation_memory_state, saved = record_conversation_exchange(
                    conversation_memory_state,
                    user_input,
                    final if isinstance(final, str) else str(final),
                )
                if saved:
                    print("Developer memory checkpoint saved to ChromaDB.")
                break

            except GraphRecursionError:
                elapsed = time.perf_counter() - started_at
                print(
                    "\nDeveloper Agent | Recursion limit reached "
                    f"({elapsed:.1f}s)."
                )
                choice = input(
                    "Continue this development task? [y/N]: "
                ).strip().lower()
                if choice != "y":
                    print("Current development task stopped; checkpoint retained.")
                    break

                turn_messages = [
                    HumanMessage(
                        content=(
                            "Continue the unfinished implementation from the "
                            "existing checkpoint. Do not repeat completed reads, "
                            "changes, or verification."
                        )
                    )
                ]

            except KeyboardInterrupt:
                print("\nCurrent development task interrupted; checkpoint retained.")
                break

            except Exception:
                flush_memory_tail()
                raise


async def main() -> None:
    """Run the standalone Developer CLI with persistent checkpoints."""

    async with open_persistent_checkpointer() as checkpointer:
        configure_developer_checkpointer(checkpointer)
        try:
            await _run_cli()
        finally:
            configure_developer_checkpointer(None)


if __name__ == "__main__":
    asyncio.run(main())
