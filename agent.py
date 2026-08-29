import os
import uuid
from collections.abc import Callable
from typing import Any, Literal

# Hugging Face safely falls back to regular cache copies on Windows systems
# without symlink support. Hide only that non-actionable cache warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.types import AgentMiddleware, InputAgentState
from langchain_core.messages import AnyMessage, HumanMessage
from tools.wiki import wiki_search
from tools.math import smart_math
from tools.arxiv_tool import arxiv_search
from tools.duckduckgo import duck_duck_go_search, duck_duck_go_search_results
from tools.getDate import get_current_date
from tools.save_md import save_md_locally
from tools.summarize_text import summarize_text
from tools.crossref import crossref_search
from tools.file_tools import (
    delete_file,
    list_files,
    make_directory,
    read_file,
    read_pdf,
    replace_code,
    run_python,
    search_pdf,
    search_text,
    write_file,
)
from tools.matlab_tools import run_matlab
from tools.ieee_xplore import ieee_xplore_search
from retriever import add_to_db,query_db
from prompts.research_prompt import ZEPHYRRR_RESEARCH_PROMPT_GENERIC
from dotenv import load_dotenv
import time
from utils.markdown_render import render_markdown
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pyfiglet import Figlet
from langgraph.checkpoint.memory import InMemorySaver
from utils.memory_middleware import TokenSafeSummarizationMiddleware
from utils.token_counter import DeepSeekTokenCounter
from utils.conversation_memory import (
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)

load_dotenv()


def auto_approve_file_changes() -> bool:
    value = os.getenv(
        "AUTO_APPROVE_FILE_CHANGES",
        "false"
    )

    return value.strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


model_name = os.getenv("DEEPSEEK_MODEL")

if not model_name:
    raise ValueError("DEEPSEEK_MODEL is not set in .env")

llm = ChatDeepSeek(
    model=model_name,
    temperature=0.3
)

summary_llm = ChatDeepSeek(
    model=model_name,
    temperature=0.1,
    max_tokens=16_000,
)

AGENT_TOOLS = [
    list_files,
    search_text,
    read_file,
    search_pdf,
    read_pdf,
    write_file,
    delete_file,
    replace_code,
    make_directory,
    run_python,
    run_matlab,
    wiki_search,
    smart_math,
    duck_duck_go_search,
    duck_duck_go_search_results,
    arxiv_search,
    crossref_search,
    ieee_xplore_search,
    add_to_db,
    query_db,
    get_current_date,
    save_md_locally,
    summarize_text,
]

# DeepSeek V4 supports a 1M-token context. Compress before each model call at
# 800k, retain the newest 100k, and cap the summarizer's own input at 750k so
# one exceptionally large tool result cannot overflow the compression request.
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

exact_token_counter = DeepSeekTokenCounter(
    AGENT_TOOLS,
    system_prompt=ZEPHYRRR_RESEARCH_PROMPT_GENERIC,
)

middleware: list[AgentMiddleware[Any, Any, Any]] = [
    TokenSafeSummarizationMiddleware(
        model=summary_llm,
        trigger=("tokens", HISTORY_TOKEN_LIMIT),
        keep=("tokens", HISTORY_TOKENS_TO_KEEP),
        exact_counter=exact_token_counter,
        summary_prompt=MEMORY_SUMMARY_PROMPT,
        trim_tokens_to_summarize=SUMMARY_INPUT_TOKEN_LIMIT,
    )
]

if not auto_approve_file_changes():

    middleware.append(
        HumanInTheLoopMiddleware(
            interrupt_on={
                "make_directory": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },

                "write_file": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },

                "delete_file": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },

                "replace_code": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },

                "run_python": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },

                "run_matlab": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ]
                },
            },

            description_prefix=(
                "Workspace modification or code execution "
                "requires approval"
            ),
        )
    )

checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=AGENT_TOOLS,
    system_prompt=ZEPHYRRR_RESEARCH_PROMPT_GENERIC,
    middleware=middleware,
    checkpointer=checkpointer,
)

# ============================================================
# Conversation memory settings
# ============================================================

RECURSION_LIMIT = 1000

def render_answer(final):
    """
    Render one assistant answer in the terminal.
    """

    try:
        print()
        render_markdown(
            final,
            title="Zephyrrr Research Report"
        )

    except Exception:
        print("\nZephyrrr | Answer:\n")
        print(final)


ApprovalDecision = Literal["approve", "reject"]
ApprovalDecisionProvider = Callable[[dict], ApprovalDecision]


def run_agent_with_approvals(
    agent_input: InputAgentState,
    thread_id: str,
    activity_events: list[dict],
    approved_tools: list[str],
    decision_provider: ApprovalDecisionProvider,
    *,
    turn_id: str | None = None,
    tags: list[str] | None = None,
) -> tuple[list[AnyMessage], list[dict], list[str]]:
    """Run one headless graph segment and resolve approval interrupts."""

    turn_id = turn_id or thread_id

    from gradio_app.callbacks import (
        approve_cached_actions,
        create_pending_approval,
        mark_approved_as_running,
        record_approval_decision,
        run_agent,
    )

    latest_messages, interrupt, activity_events = run_agent(
        agent_input,
        thread_id,
        activity_events,
        turn_id=turn_id,
        tags=tags or ["agent", "local"],
    )

    while interrupt:
        pending = create_pending_approval(
            thread_id,
            interrupt,
            approved_tools,
            turn_id=turn_id,
        )

        while not approve_cached_actions(
            pending,
            activity_events,
        ):
            action = pending["actions"][pending["index"]]
            decision_type = decision_provider(action)
            record_approval_decision(
                pending,
                decision_type,
                activity_events,
            )

        approved_tools = list(
            pending.get("approved_tools", [])
        )
        mark_approved_as_running(activity_events, turn_id)
        latest_messages, interrupt, activity_events = run_agent(
            Command(
                resume={
                    "decisions": pending["decisions"],
                }
            ),
            thread_id,
            activity_events,
            turn_id=turn_id,
            tags=tags or ["agent", "local"],
        )

    return latest_messages, activity_events, approved_tools


def run_cli_agent_with_approvals(
    agent_input: InputAgentState,
    thread_id: str,
    activity_events: list[dict],
    approved_tools: list[str],
    turn_id: str,
) -> tuple[list[AnyMessage], list[dict], list[str]]:
    """Run one CLI graph segment using interactive approval decisions."""

    from gradio_app.callbacks import (
        action_arguments,
        protected_action_name,
    )

    def prompt_for_decision(action: dict) -> ApprovalDecision:
        tool_name = protected_action_name(action)
        target = (
            action_arguments(action).get("path")
            or "Not specified"
        )
        print(
            "\nTool operation requires approval"
            f"\nTool: {tool_name}"
            f"\nTarget: {target}"
        )
        choice = input("Approve this operation? [y/N]: ").strip().lower()
        return "approve" if choice == "y" else "reject"

    return run_agent_with_approvals(
        agent_input,
        thread_id,
        activity_events,
        approved_tools,
        prompt_for_decision,
        turn_id=turn_id,
        tags=["cli", "local"],
    )

def main():

    f = Figlet(font='standard')
    print(f.renderText('Zephyrrr'))

    # ============================================================
    # Continuous conversation
    # ============================================================

    conversation_history: list[AnyMessage] = []
    conversation_memory_state = new_conversation_memory_state()
    conversation_thread_id = str(uuid.uuid4())

    def flush_cli_memory_tail() -> None:
        nonlocal conversation_memory_state

        conversation_memory_state, saved = flush_conversation_memory(
            conversation_memory_state,
            reason="session_end",
        )
        if saved:
            print("Conversation memory tail saved to ChromaDB.")
        elif conversation_memory_state.get("pending_messages"):
            print(
                "Conversation memory tail could not be saved: "
                f"{conversation_memory_state.get('last_error')}"
            )

    print(
        "\nZephyrrr is ready."
        "\nType 'exit' or 'quit' to end the conversation.\n"
    )

    while True:

        # --------------------------------------------------------
        # Get the next user instruction
        # --------------------------------------------------------

        try:
            x = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            flush_cli_memory_tail()
            print("Conversation ended.")
            break

        if not x:
            continue

        if x.lower() in {"exit", "quit"}:
            flush_cli_memory_tail()
            print("Conversation ended.")
            break

        # The fixed LangGraph thread already contains earlier turns, so append
        # only this user message. turn_id isolates all per-turn side state.
        turn_messages = [HumanMessage(content=x)]
        turn_id = str(uuid.uuid4())
        activity_events: list[dict] = []
        approved_tools: list[str] = []

        # A task may need several graph runs if one run reaches
        # the recursion limit.
        while True:

            latest_messages: list[AnyMessage] = list(turn_messages)

            print("\nZephyrrr | Reasoning | Choosing tools | Gathering info...\n")

            start_time = time.perf_counter()

            try:

                # ------------------------------------------------
                # Use stream instead of invoke.
                #
                # Every graph step returns the latest state.
                # This allows us to preserve ToolMessages and
                # intermediate AI messages even if the graph later
                # hits GraphRecursionError.
                # ------------------------------------------------
                agent_input: InputAgentState = {
                    "messages": turn_messages
                }

                (
                    latest_messages,
                    activity_events,
                    approved_tools,
                ) = run_cli_agent_with_approvals(
                    agent_input,
                    conversation_thread_id,
                    activity_events,
                    approved_tools,
                    turn_id,
                )

                elapse = time.perf_counter() - start_time

                print(
                    f"\nZephyrrr | Completed ✅️ "
                    f"{elapse:.1f}s."
                )

                # The whole successful graph state now becomes
                # conversation memory.
                conversation_history = latest_messages

                final = conversation_history[-1].content

                render_answer(final)

                conversation_memory_state, saved = (
                    record_conversation_exchange(
                        conversation_memory_state,
                        x,
                        final if isinstance(final, str) else str(final),
                    )
                )
                if saved:
                    print(
                        "Conversation memory checkpoint saved "
                        "to ChromaDB."
                    )

                from gradio_app.callbacks import (
                    cleanup_generated_test_scripts,
                )

                cleanup_generated_test_scripts(
                    turn_id,
                    activity_events,
                )

                # This turn is complete.
                # Return to the outer loop and wait for the next
                # user instruction.
                break

            # ====================================================
            # Recursion limit reached
            # ====================================================

            except GraphRecursionError:

                elapsed = time.perf_counter() - start_time

                print(
                    f"\nZephyrrr | Recursion limit reached "
                    f"({elapsed:.1f})"
                )

                from gradio_app.callbacks import (
                    cleanup_generated_test_scripts,
                    get_checkpoint_messages,
                    make_config,
                )

                # Recover everything checkpointed before the recursion error.
                conversation_history = get_checkpoint_messages(
                    make_config(
                        conversation_thread_id,
                        tags=["cli", "local"],
                    )
                )
                latest_messages = conversation_history

                print(
                    f"\nRecursion limit of "
                    f"{RECURSION_LIMIT} reached."
                )

                print(
                    "The conversation and completed tool results "
                    "have been preserved."
                )

                choice = input(
                    "Continue this task with a new agent run? [y/N]: "
                ).strip().lower()

                if choice != "y":
                    print(
                        "Current task stopped. "
                        "Conversation memory has been kept."
                    )

                    cleanup_generated_test_scripts(
                        turn_id,
                        activity_events,
                    )

                    # Return to normal conversation instead of
                    # terminating agent.py.
                    break

                # Start another graph execution while explicitly
                # telling the model that this is a continuation.
                turn_messages = [
                    HumanMessage(
                        content=(
                            "Continue the unfinished task from the "
                            "conversation memory above. "
                            "Do not restart the work from scratch. "
                            "Use the previous tool results and continue "
                            "from the point where execution stopped."
                        )
                    )
                ]

                print(
                    "\nRestarting the agent while preserving memory...\n"
                )

            except KeyboardInterrupt:

                elapsed = time.perf_counter() - start_time

                print(
                    f"\nZephyrrr | Interrupted "
                    f"({elapsed:.1f}s)"
                )

                # Keep whatever was completed before Ctrl+C.
                conversation_history = latest_messages
                from gradio_app.callbacks import (
                    cleanup_generated_test_scripts,
                )
                cleanup_generated_test_scripts(
                    turn_id,
                    activity_events,
                )
                break

            except Exception:

                elapsed = time.perf_counter() - start_time

                print(
                    f"\nZephyrrr | Failed ✗ "
                    f"({elapsed:.1f}s)"
                )
                # Also preserve completed messages before an unexpected
                # exception.
                conversation_history = latest_messages

                from gradio_app.callbacks import (
                    cleanup_generated_test_scripts,
                )
                cleanup_generated_test_scripts(
                    turn_id,
                    activity_events,
                )

                flush_cli_memory_tail()

                raise



if __name__ == "__main__":
    main()
