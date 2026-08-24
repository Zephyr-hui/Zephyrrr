from typing import Any, cast as type_cast
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from sqlalchemy import cast
from tools.wiki import wiki_search
from tools.math import smart_math
from tools.arxiv_tool import arxiv_search
from tools.duckduckgo import duck_duck_go_search, duck_duck_go_search_results
from tools.getDate import get_current_date
from tools.save_md import save_md_locally
from tools.summarize_text import summarize_text
from tools.save_md_plus import save_md_plus
from tools.crossref import crossref_search
from tools.file_tools import list_files, read_file, write_file, replace_code, make_directory , run_python
from tools.matlab_tools import run_matlab
from tools.ieee_xplore import ieee_xplore_search
from retriever import add_to_db,query_db
from prompts.research_prompt import KURAMA_RESEARCH_PROMPT_GENERIC
from dotenv import load_dotenv
import os
import time
from utils.markdown_render import render_markdown
from langgraph.errors import GraphRecursionError
from pyfiglet import Figlet

def main():
    load_dotenv()

    f = Figlet(font='standard')
    print(f.renderText('Kurama v 1.3'))
    
    model_name = os.getenv("DEEPSEEK_MODEL")
    
    if not model_name:
        raise ValueError("DEEPSEEK_MODEL is not set in .env")
    
    llm = ChatDeepSeek(
        model=model_name,
        temperature=0.3
    )

    recursion_limit = 100

    config = RunnableConfig(tags=["debug", "local"], recursion_limit=recursion_limit)

    agent = create_agent(
        model=llm,
        tools=[
            list_files,
            read_file,
            write_file,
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
        ],
        system_prompt=KURAMA_RESEARCH_PROMPT_GENERIC
    )


    # ============================================================
    # Conversation memory settings
    # ============================================================

    RECURSION_LIMIT = 1000

    # Rough character limit for conversation history.
    # If exceeded, summarize_text will compress the history.
    HISTORY_CHAR_LIMIT = 50_000


    def message_to_text(message) -> str:
        """
        Convert a LangChain message into readable text.

        Tool calls and tool results are also included so that they
        can be preserved when conversation history is summarized.
        """

        # Support both dict messages and LangChain message objects.
        if isinstance(message, dict):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            tool_calls = message.get("tool_calls", None)
            name = message.get("name", None)

        else:
            role = getattr(message, "type", message.__class__.__name__)
            content = getattr(message, "content", "")
            tool_calls = getattr(message, "tool_calls", None)
            name = getattr(message, "name", None)

        parts = [f"[{role}]"]

        if name:
            parts.append(f"Tool name: {name}")

        if content:
            parts.append(str(content))

        if tool_calls:
            parts.append(f"Tool calls: {tool_calls}")

        return "\n".join(parts)


    def history_to_text(messages) -> str:
        """
        Convert the complete conversation history into text that can
        be passed to summarize_text.
        """

        return "\n\n".join(
            message_to_text(message)
            for message in messages
        )


    def compress_history(messages, force: bool = False):
        """
        Compress conversation history when it becomes too long.

        The summary preserves:
        - user goals and constraints
        - previous assistant conclusions
        - files that were inspected or modified
        - tool calls and important tool results
        - errors and verification results
        - unfinished tasks

        Returns a new compact message history.
        """

        history_text = history_to_text(messages)

        if not force and len(history_text) <= HISTORY_CHAR_LIMIT:
            return messages

        print(
            f"\nConversation history is large "
            f"({len(history_text)} characters). Compressing memory..."
        )

        summary_prompt = f"""
    Summarize the following Agent conversation into durable working memory.

    This summary will replace the original conversation history, so preserve
    all information needed to continue the work correctly.

    You must preserve:

    1. The user's goals, requirements, preferences, and constraints.
    2. Important conclusions already reached.
    3. Files that were read, created, or modified.
    4. Important code modifications.
    5. Every important tool call and its result.
    6. Execution results, exit codes, errors, and debugging conclusions.
    7. Important search/research results.
    8. The current unfinished task and what should happen next.
    9. Any decisions that should not be repeated or reversed.

    Do not include unnecessary conversational filler.

    Conversation history:

    {history_text}
    """

        try:
            summary = summarize_text.invoke(
                {
                    "text": summary_prompt
                }
            )

        except Exception as e:
            print(f"History compression failed: {e}")
            return messages

        memory_message = SystemMessage(
            content=(
                "The following is compressed memory from the previous "
                "conversation and tool execution history. Use it as factual "
                "working context and continue from it rather than restarting "
                "the task from scratch.\n\n"
                f"{summary}"
            )
        )

        return [memory_message]


    def render_answer(final):
        """
        Render one assistant answer in the terminal.
        """

        try:
            print()
            render_markdown(
                final,
                title="🦊 Kurama Research Report"
            )

        except Exception:
            print("\n🦊 Kurama | Answer:\n")
            print(final)


    # ============================================================
    # Continuous conversation
    # ============================================================

    conversation_history = []

    print(
        "\n🦊 Kurama is ready."
        "\nType 'exit' or 'quit' to end the conversation.\n"
    )

    while True:

        # --------------------------------------------------------
        # Get the next user instruction
        # --------------------------------------------------------

        x = input("You > ").strip()

        if not x:
            continue

        if x.lower() in {"exit", "quit"}:
            print("Conversation ended.")
            break

        # Add the new user message to the existing conversation.
        turn_messages = conversation_history + [
            HumanMessage(content=x)
        ]

        # A task may need several graph runs if one run reaches
        # the recursion limit.
        while True:

            latest_messages: list[AnyMessage] = list(turn_messages)

            print("\n🦊 Kurama | Reasoning | Choosing tools | Gathering info...\n")

            start_time = time.perf_counter()

            try:

                config = RunnableConfig(
                    tags=["debug", "local"],
                    recursion_limit=RECURSION_LIMIT,
                )

                # ------------------------------------------------
                # Use stream instead of invoke.
                #
                # Every graph step returns the latest state.
                # This allows us to preserve ToolMessages and
                # intermediate AI messages even if the graph later
                # hits GraphRecursionError.
                # ------------------------------------------------
                agent_input: InputAgentState = { # type: ignore
                    "messages": turn_messages
                }

                for state in agent.stream(
                    agent_input,
                    config=config,
                    stream_mode="values",
                ):

                    messages = state.get("messages")

                    if messages:
                        latest_messages = type_cast(
                            list[AnyMessage],
                            messages
                        )

                elapse = time.perf_counter() - start_time

                print(
                    f"\n🦊 Kurama | Completed ✅️ "
                    f"{elapse:.1f}s."
                )

                # The whole successful graph state now becomes
                # conversation memory.
                conversation_history = latest_messages

                final = conversation_history[-1].content

                render_answer(final)

                # Compress only when the accumulated conversation
                # becomes large.
                conversation_history = compress_history(
                    conversation_history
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
                    f"\n🦊 Kurama | Recursion limit reached "
                    f"({elapsed:.1f})"
                )

                # latest_messages contains everything emitted before
                # the recursion error, including tool calls/results.
                conversation_history = latest_messages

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

                    # Return to normal conversation instead of
                    # terminating agent.py.
                    break

                # ------------------------------------------------
                # Before restarting, compress the context if it is
                # too large.
                # ------------------------------------------------

                conversation_history = compress_history(
                    conversation_history
                )

                # Start another graph execution while explicitly
                # telling the model that this is a continuation.
                turn_messages = conversation_history + [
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
                    f"\n🦊 Kurama | Interrupted "
                    f"({elapsed:.1f}s)"
                )

                # Keep whatever was completed before Ctrl+C.
                conversation_history = latest_messages
                break

            except Exception:

                elapsed = time.perf_counter() - start_time

                print(
                    f"\n🦊 Kurama | Failed ✗ "
                    f"({elapsed:.1f}s)"
                )
                # Also preserve completed messages before an unexpected
                # exception.
                conversation_history = latest_messages

                raise



if __name__ == "__main__":
    main()
